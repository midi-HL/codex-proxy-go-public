// Codex/OpenCode 反向代理（Go 版）
//
// 使用 Go 标准库在 Responses、Chat 和 Messages 之间转换生成请求。
// 专用压缩请求走相同的模型路由、密钥池与窗口头，直接转发到上游 compact 接口。
//
// 主通道默认每 80 次请求轮换窗口。提前合并以 assistant 连续段和项数为准，
// 早期记录转为历史文本块，近期调用和结果按 call_id 配对保留。
// 仅清理显式加密字段和块，普通字符串的长度只用于诊断。
//
// 生成请求只在收到成功终态后报告完成。会话已满、轮数上限或明确解密失败
// 可在模型开始输出前恢复一次。密钥失败切换由各自通道的候选池处理。
package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// ---------- 日志 ----------

func logf(format string, args ...interface{}) {
	// v4.2 审查修复：外部可控字段（会话 ID 等）里的控制字符一律转义，
	// 防伪造日志行。
	msg := strings.Map(func(r rune) rune {
		if r < 0x20 || r == 0x7f {
			return ' '
		}
		return r
	}, fmt.Sprintf(format, args...))
	fmt.Fprintf(os.Stderr, "[%s] %s\n", time.Now().Format("15:04:05"), msg)
}

// ---------- 配置 ----------

type modelEntry struct {
	ID              string
	Name            string
	OwnedBy         string
	Group           string
	ReasoningEffort string
	UpstreamModel   string
	Disabled        bool
}

type apiKeyGroup struct {
	Name              string
	HeaderReplacement bool
	keyHashes         [][sha256.Size]byte
}

type providerConfig struct {
	Name                   string
	Upstream               string
	APIStyle               string
	KeyJSONFile            string
	Models                 []string
	UpstreamModel          string
	TurnLimit              bool
	Disabled               bool
	Priority               int
	MaxConcurrent          int
	MaxConcurrentTotal     int
	HeaderTimeoutSeconds   int
	SiteCooldownSeconds    int
	SiteCooldownConfigured bool
	RetryStatuses          []int
	Headers                map[string]string
}

type config struct {
	Upstream                  string
	KeyFile                   string   // 回退：key.txt（默认 /home/user/codex-proxy/key.txt）
	KeyJSONFile               string   // 优先：JSON 密钥文件（默认执行目录下 config/key.json）
	Key                       string   // 最后手段：直接写在配置里的 key（不推荐）
	ClaudeKeyJSONFile         string   // v4：第二密钥（Claude 模型专用）JSON 文件（默认执行目录下 config/key-claude.json）；文件不存在 = Claude 通道关闭
	ClaudeModels              []string // v4：走第二密钥的模型 ID 列表（另加规则：任何 claude- 前缀的模型名也走第二密钥）
	KeyCooldownSeconds        int      // v4.3：密钥失败冷却秒数（默认 60，0 = 不冷却）
	ListenHost                string
	ListenPort                int
	ForcedModel               string // 主通道未指定模型或模型名未知时的回落值
	FallbackEnabled           bool
	fallbackExplicit          bool
	BalanceBySite             bool
	MaxConcurrentTotal        int
	configDigest              [sha256.Size]byte
	Models                    []modelEntry
	Providers                 []providerConfig
	APIKeyGroups              []apiKeyGroup
	HeaderReplacement         bool // 默认透传客户端身份头，开启时使用旧指纹头
	FingerprintHeaders        map[string]string
	ClaudeHeaders             map[string]string
	UpstreamTimeoutSeconds    int
	ServerReadTimeoutSeconds  int
	ServerWriteTimeoutSeconds int
	WindowRequests            int  // 每 N 次请求换一个窗口 ID（默认 80）
	WindowLimit               int  // 上游单会话上限（默认 100，仅用于启动警告与注释）
	ProactiveMergeRuns        int  // 调上游前 input 的 assistant 段数超过这个就先合并（默认 90，0 = 关掉段数触发；100 轮上限数的是段，见 100.txt 事实二）
	ProactiveMergeItems       int  // 调上游前 input 项数超过这个就先合并（默认 600，token 窗口兜底；0 = 关掉项数触发）
	PreserveClientPck         bool // 身份测试专用（默认 false）：true 时 prompt_cache_key 保留客户端原值、不改写成窗口 ID，X-Session-Id 照常轮换；测试时还须 strip_encrypted_outputs=false，测完立刻改回
	StripEncryptedOutputs     bool // 默认开启，仅清理显式加密字段和块，保留同项明文。
	EncryptedContentRetry     bool // 默认开启，仅 /v1/responses 明确解密失败且有可清理内容时重试一次。
	HeartbeatSeconds          int  // 流式静默多久向客户端发一次 ": ping"（默认 30）
}

func defaultConfig() *config {
	return &config{
		Upstream:           "https://api.xingchiapi.com",
		KeyFile:            "/home/user/codex-proxy/key.txt",
		KeyJSONFile:        "config/key.json",
		ClaudeKeyJSONFile:  "config/key-claude.json",
		ClaudeModels:       []string{"claude-opus-4-8", "claude-opus-5", "claude-opus-5-5"},
		KeyCooldownSeconds: 60,
		ListenHost:         "0.0.0.0",
		ListenPort:         8080,
		FallbackEnabled:    true,
		MaxConcurrentTotal: 10,
		ForcedModel:        "gpt-6.3-astra",
		Models: []modelEntry{
			{ID: "gpt-5.6-sol", Name: "GPT-5.6 Sol", OwnedBy: "openai"},
			{ID: "gpt-6", Name: "GPT-6 (Astra)", OwnedBy: "openai"},
			{ID: "gpt-5.6", Name: "GPT-5.6 (Sol)", OwnedBy: "openai"},
			{ID: "gpt-5.6-terra", Name: "GPT-5.6 Terra", OwnedBy: "openai"},
			{ID: "gpt-5.6-luna", Name: "GPT-5.6 Luna", OwnedBy: "openai"},
			{ID: "gpt-6.3-astra", Name: "GPT-6.3 Astra", OwnedBy: "openai"},
			{ID: "gpt-6.2-sol", Name: "GPT-6.2 Sol", OwnedBy: "openai"},
			{ID: "gpt-6.2-astra", Name: "GPT-6.2 Astra", OwnedBy: "openai"},
			{ID: "gpt-6.1-terra", Name: "GPT-6.1 Terra", OwnedBy: "openai"},
			{ID: "gpt-6.1-sol", Name: "GPT-6.1 Sol", OwnedBy: "openai"},
			{ID: "gpt-6-sol", Name: "GPT-6 Sol", OwnedBy: "openai"},
			{ID: "gpt-6-luna", Name: "GPT-6 Luna", OwnedBy: "openai"},
			{ID: "gpt-6-astra", Name: "GPT-6 Astra", OwnedBy: "openai"},
			{ID: "gpt-5.5", Name: "GPT-5.5", OwnedBy: "openai"},
			{ID: "gpt-5.4", Name: "GPT-5.4", OwnedBy: "openai"},
			{ID: "gpt-5.4-mini", Name: "GPT-5.4 Mini", OwnedBy: "openai"},
			{ID: "gpt-5.3-codex-spark", Name: "GPT-5.3 Codex Spark", OwnedBy: "openai"},
			{ID: "codex-auto-review", Name: "Codex Auto Review", OwnedBy: "openai"},
			{ID: "gpt-5.2", Name: "GPT-5.2", OwnedBy: "openai"},
			{ID: "gpt-image-1", Name: "GPT Image 1", OwnedBy: "openai"},
			{ID: "gpt-image-1.5", Name: "GPT Image 1.5", OwnedBy: "openai"},
			{ID: "gpt-image-2", Name: "GPT Image 2", OwnedBy: "openai"},
			{ID: "gpt-image-2.5-flare", Name: "GPT Image 2.5 Flare", OwnedBy: "openai"},
			{ID: "gpt-image-2.5-sunburst", Name: "GPT Image 2.5 Sunburst", OwnedBy: "openai"},
			{ID: "gpt-image-2.6-flare", Name: "GPT Image 2.6 Flare", OwnedBy: "openai"},
			{ID: "gpt-image-2.6-sunburst", Name: "GPT Image 2.6 Sunburst", OwnedBy: "openai"},
		},
		HeaderReplacement: false,
		FingerprintHeaders: map[string]string{
			"User-Agent":  "codex_cli_rs/0.1.0 (Ubuntu 22.04.3; x86_64) WindowsTerminal",
			"OpenAI-Beta": "responses=experimental",
			"originator":  "codex_cli_rs",
			"version":     "0.1.0",
		},
		ClaudeHeaders: map[string]string{
			"User-Agent":        "claude-cli/1.0.0 (external, cli)",
			"x-app":             "cli",
			"anthropic-version": "2023-06-01",
			"anthropic-beta":    "claude-code-20250219,interleaved-thinking-2025-05-14",
		},
		UpstreamTimeoutSeconds:    300,
		ServerReadTimeoutSeconds:  0,
		ServerWriteTimeoutSeconds: 0,
		WindowRequests:            80,
		WindowLimit:               100,
		ProactiveMergeRuns:        90,
		ProactiveMergeItems:       600,
		PreserveClientPck:         false,
		StripEncryptedOutputs:     true,
		EncryptedContentRetry:     true,
		HeartbeatSeconds:          30,
	}
}

// ---------- 迷你 YAML 解析器 ----------
//
// 只支持本项目 config.yaml 用到的子集：
//   - "key: value"（顶层与一层嵌套）
//   - 双引号/单引号/无引号标量、整数
//   - "- key: value" 开头的映射列表（models）
//   - "#" 注释（行内注释只在引号外生效）
//
// 不支持多行、锚点、流式写法；遇到不支持的写法直接报错，
// 而不是静默按错误的值跑。
func stripYAMLComment(line string) string {
	var inSingle, inDouble bool
	for i := 0; i < len(line); i++ {
		c := line[i]
		switch {
		case c == '\'' && !inDouble:
			// 单引号内 '' 是转义的引号
			if inSingle && i+1 < len(line) && line[i+1] == '\'' {
				i++
				continue
			}
			inSingle = !inSingle
		case c == '"' && !inSingle:
			if i == 0 || line[i-1] != '\\' {
				inDouble = !inDouble
			}
		case c == '#' && !inSingle && !inDouble:
			if i == 0 || line[i-1] == ' ' || line[i-1] == '\t' {
				return line[:i]
			}
		}
	}
	return line
}

func parseYAMLScalar(s string) (interface{}, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil, nil
	}
	if len(s) >= 2 && s[0] == '"' && s[len(s)-1] == '"' {
		if u, err := strconv.Unquote(s); err == nil {
			return u, nil
		}
		return s[1 : len(s)-1], nil
	}
	if len(s) >= 2 && s[0] == '\'' && s[len(s)-1] == '\'' {
		return strings.ReplaceAll(s[1:len(s)-1], "''", "'"), nil
	}
	if n, err := strconv.Atoi(s); err == nil {
		return n, nil
	}
	if s == "true" {
		return true, nil
	}
	if s == "false" {
		return false, nil
	}
	return s, nil
}

func indentOf(line string) int {
	n := 0
	for n < len(line) && line[n] == ' ' {
		n++
	}
	return n
}

type yamlLine struct {
	indent int
	text   string
	no     int
}

func modelNames(s string) []string {
	return normalizeKeys(strings.Split(s, ","))
}

func parseAPIKeyGroups(block []yamlLine) ([]apiKeyGroup, error) {
	var groups []apiKeyGroup
	var group *apiKeyGroup
	var fields map[string]bool
	names := make(map[string]bool)
	keys := make(map[[sha256.Size]byte]bool)
	listIndent := block[0].indent
	fieldIndent := listIndent + 2
	for index := 0; index < len(block); index++ {
		line := block[index]
		text := line.text
		if line.indent == listIndent && strings.HasPrefix(text, "- ") {
			groups = append(groups, apiKeyGroup{})
			group = &groups[len(groups)-1]
			fields = make(map[string]bool)
			text = strings.TrimSpace(text[2:])
		} else if group == nil || line.indent != fieldIndent {
			return nil, fmt.Errorf("config.yaml 第 %d 行: api_key_groups 列表格式或缩进不对", line.no)
		}
		field, rest, ok := strings.Cut(text, ":")
		field, rest = strings.TrimSpace(field), strings.TrimSpace(rest)
		if !ok || fields[field] {
			return nil, fmt.Errorf("config.yaml 第 %d 行: api_key_groups 字段缺少冒号或重复", line.no)
		}
		fields[field] = true
		switch field {
		case "name":
			value, _ := parseYAMLScalar(rest)
			name, _ := value.(string)
			name = strings.TrimSpace(name)
			if name == "" || names[name] {
				return nil, fmt.Errorf("config.yaml 第 %d 行: api_key_groups 组名为空或重复", line.no)
			}
			names[name] = true
			group.Name = name
		case "header_replacement":
			value, _ := parseYAMLScalar(rest)
			replace, ok := value.(bool)
			if !ok {
				return nil, fmt.Errorf("config.yaml 第 %d 行: header_replacement 必须是 true/false", line.no)
			}
			group.HeaderReplacement = replace
		case "keys":
			if rest != "" || index+1 == len(block) || block[index+1].indent <= fieldIndent {
				return nil, fmt.Errorf("config.yaml 第 %d 行: keys 必须是非空子列表", line.no)
			}
			keyIndent := block[index+1].indent
			for index+1 < len(block) && block[index+1].indent > fieldIndent {
				index++
				child := block[index]
				if child.indent != keyIndent || !strings.HasPrefix(child.text, "- ") {
					return nil, fmt.Errorf("config.yaml 第 %d 行: keys 列表格式或缩进不对", child.no)
				}
				key := strings.TrimSpace(child.text[2:])
				value, _ := parseYAMLScalar(key)
				if text, ok := value.(string); ok {
					key = strings.TrimSpace(text)
				}
				hash := sha256.Sum256([]byte(key))
				if key == "" || keys[hash] {
					return nil, fmt.Errorf("config.yaml 第 %d 行: 入站密钥为空或重复", child.no)
				}
				keys[hash] = true
				group.keyHashes = append(group.keyHashes, hash)
			}
		default:
			return nil, fmt.Errorf("config.yaml 第 %d 行: api_key_groups 存在未知字段", line.no)
		}
	}
	for _, group := range groups {
		if group.Name == "" || len(group.keyHashes) == 0 {
			return nil, fmt.Errorf("api_key_groups 每组必须有 name 和非空 keys")
		}
	}
	return groups, nil
}

func parseProviders(block []yamlLine) ([]providerConfig, error) {
	var providers []providerConfig
	var cur *providerConfig
	var fields map[string]bool
	listIndent, fieldIndent := block[0].indent, -1
	for i := 0; i < len(block); i++ {
		l := block[i]
		text := l.text
		if l.indent == listIndent && strings.HasPrefix(text, "- ") {
			providers = append(providers, providerConfig{
				APIStyle: "responses", MaxConcurrent: 5, MaxConcurrentTotal: 10,
			})
			fields = map[string]bool{}
			cur = &providers[len(providers)-1]
			fieldIndent = listIndent + 2
			text = strings.TrimSpace(text[2:])
		} else if cur == nil || l.indent != fieldIndent || strings.HasPrefix(text, "-") {
			return nil, fmt.Errorf("config.yaml 第 %d 行: providers 缩进或列表格式不对", l.no)
		}
		colon := strings.IndexByte(text, ':')
		if colon < 0 {
			return nil, fmt.Errorf("config.yaml 第 %d 行: provider 字段缺少冒号", l.no)
		}
		key, rest := strings.TrimSpace(text[:colon]), strings.TrimSpace(text[colon+1:])
		if fields[key] {
			return nil, fmt.Errorf("config.yaml 第 %d 行: provider 字段重复", l.no)
		}
		fields[key] = true
		if rest == "" && (key == "models" || key == "headers") {
			count, childIndent := 0, -1
			for i+1 < len(block) && block[i+1].indent > fieldIndent {
				i++
				child := block[i]
				if childIndent < 0 {
					childIndent = child.indent
				}
				if child.indent != childIndent {
					return nil, fmt.Errorf("config.yaml 第 %d 行: provider 嵌套缩进不对", child.no)
				}
				count++
				if key == "models" {
					if !strings.HasPrefix(child.text, "- ") {
						return nil, fmt.Errorf("config.yaml 第 %d 行: provider models 应为模型列表", child.no)
					}
					v, _ := parseYAMLScalar(strings.TrimSpace(child.text[2:]))
					s, ok := v.(string)
					if !ok || s == "" {
						return nil, fmt.Errorf("config.yaml 第 %d 行: provider 模型必须是非空字符串", child.no)
					}
					cur.Models = append(cur.Models, s)
				} else {
					c := strings.IndexByte(child.text, ':')
					if c < 1 {
						return nil, fmt.Errorf("config.yaml 第 %d 行: provider headers 格式不对", child.no)
					}
					v, _ := parseYAMLScalar(strings.TrimSpace(child.text[c+1:]))
					s, ok := v.(string)
					if !ok {
						return nil, fmt.Errorf("config.yaml 第 %d 行: provider header 值必须是字符串", child.no)
					}
					if cur.Headers == nil {
						cur.Headers = map[string]string{}
					}
					cur.Headers[strings.TrimSpace(child.text[:c])] = s
				}
			}
			if count == 0 {
				return nil, fmt.Errorf("config.yaml 第 %d 行: provider 嵌套块为空", l.no)
			}
			continue
		}
		v, _ := parseYAMLScalar(rest)
		if key == "turn_limit" {
			b, ok := v.(bool)
			if !ok {
				return nil, fmt.Errorf("config.yaml 第 %d 行: turn_limit 必须是 true/false", l.no)
			}
			cur.TurnLimit = b
			continue
		}
		if key == "enabled" {
			b, ok := v.(bool)
			if !ok {
				return nil, fmt.Errorf("config.yaml 第 %d 行: enabled 必须是 true/false", l.no)
			}
			cur.Disabled = !b
			continue
		}
		if key == "priority" || key == "max_concurrent" || key == "max_concurrent_total" || key == "site_cooldown_seconds" || key == "header_timeout_seconds" {
			n, ok := v.(int)
			if !ok || n < 0 {
				return nil, fmt.Errorf("config.yaml 第 %d 行: %s 必须是 >= 0 的整数", l.no, key)
			}
			switch key {
			case "priority":
				cur.Priority = n
			case "max_concurrent":
				cur.MaxConcurrent = n
			case "max_concurrent_total":
				cur.MaxConcurrentTotal = n
			case "header_timeout_seconds":
				cur.HeaderTimeoutSeconds = n
			case "site_cooldown_seconds":
				cur.SiteCooldownSeconds = n
				cur.SiteCooldownConfigured = true
			}
			continue
		}
		if key == "retry_statuses" {
			s, ok := v.(string)
			if code, numeric := v.(int); numeric {
				s, ok = strconv.Itoa(code), true
			}
			if !ok {
				return nil, fmt.Errorf("config.yaml 第 %d 行: retry_statuses 必须为逗号分隔 HTTP 状态码", l.no)
			}
			for _, item := range strings.Split(s, ",") {
				status, err := strconv.Atoi(strings.TrimSpace(item))
				if err != nil || status < 400 || status > 599 {
					return nil, fmt.Errorf("config.yaml 第 %d 行: retry_statuses 包含无效状态码", l.no)
				}
				cur.RetryStatuses = append(cur.RetryStatuses, status)
			}
			continue
		}
		s, ok := v.(string)
		if key == "upstream_model" && (rest == "" || ok && s == "") {
			cur.UpstreamModel = ""
			continue
		}
		if !ok || s == "" || strings.HasPrefix(s, "[") || strings.HasPrefix(s, "{") {
			return nil, fmt.Errorf("config.yaml 第 %d 行: provider 字段必须是非空标量字符串", l.no)
		}
		switch key {
		case "name":
			cur.Name = s
		case "upstream":
			cur.Upstream = s
		case "api_style":
			cur.APIStyle = s
		case "key_json_file":
			cur.KeyJSONFile = s
		case "models":
			cur.Models = modelNames(s)
		case "upstream_model":
			cur.UpstreamModel = s
		default:
			return nil, fmt.Errorf("config.yaml 第 %d 行: provider 字段不受支持", l.no)
		}
	}
	seen := map[string]bool{}
	for i := range providers {
		p := &providers[i]
		p.Models = normalizeKeys(p.Models)
		if p.Name == "" || seen[p.Name] || p.Upstream == "" || p.KeyJSONFile == "" || !p.Disabled && len(p.Models) == 0 {
			return nil, fmt.Errorf("provider 需要唯一 name、upstream、key_json_file；启用时需要非空 models")
		}
		seen[p.Name] = true
		if p.APIStyle != "responses" && p.APIStyle != "chat" {
			return nil, fmt.Errorf("provider api_style 必须是 responses 或 chat")
		}
		u, err := url.Parse(p.Upstream)
		if err != nil || u.Host == "" || (u.Scheme != "https" && u.Scheme != "http") || u.User != nil || u.RawQuery != "" || u.Fragment != "" {
			return nil, fmt.Errorf("provider upstream 必须是无凭据、query、fragment 的 HTTP(S) base URL")
		}
		for k, v := range p.Headers {
			if strings.ContainsAny(k+v, "\r\n") || strings.EqualFold(k, "Authorization") {
				return nil, fmt.Errorf("provider headers 不允许换行或覆盖 Authorization（请使用密钥文件）")
			}
		}
	}
	return providers, nil
}

// parseYAMLConfig 把 config.yaml 解析进 cfg（只覆盖文件里出现的字段）。
func parseYAMLConfig(data []byte, cfg *config) error {
	type kv struct {
		key string
		val interface{}
	}
	lines := strings.Split(string(data), "\n")
	// 先收集逻辑行：去注释、去空行，保留缩进。
	var ls []yamlLine
	for i, raw := range lines {
		if strings.ContainsRune(raw, '\t') {
			return fmt.Errorf("config.yaml 第 %d 行含有制表符，请用空格缩进", i+1)
		}
		clean := strings.TrimRight(stripYAMLComment(raw), " \t\r")
		if strings.TrimSpace(clean) == "" {
			continue
		}
		ls = append(ls, yamlLine{indent: indentOf(clean), text: strings.TrimSpace(clean), no: i + 1})
	}

	setScalar := func(key string, val interface{}) error {
		s, _ := val.(string)
		n, isInt := val.(int)
		b, isBool := val.(bool)
		switch key {
		case "upstream":
			cfg.Upstream = s
		case "key_file":
			cfg.KeyFile = s
		case "key_json_file":
			cfg.KeyJSONFile = s
		case "claude_key_json_file":
			cfg.ClaudeKeyJSONFile = s
		case "key_cooldown_seconds":
			if !isInt || n < 0 {
				return fmt.Errorf("key_cooldown_seconds 必须是 >= 0 的整数")
			}
			cfg.KeyCooldownSeconds = n
		case "claude_models":
			// 逗号分隔写法：claude_models: "claude-opus-4-8, claude-opus-5"
			var ms []string
			for _, p := range strings.Split(s, ",") {
				if p = strings.TrimSpace(p); p != "" {
					ms = append(ms, p)
				}
			}
			if len(ms) > 0 {
				cfg.ClaudeModels = ms
			}
		case "key":
			cfg.Key = s
		case "listen_host":
			cfg.ListenHost = s
		case "listen_port":
			if !isInt {
				return fmt.Errorf("listen_port 必须是整数")
			}
			cfg.ListenPort = n
		case "forced_model":
			cfg.ForcedModel = s
		case "fallback_enabled":
			if !isBool {
				return fmt.Errorf("fallback_enabled 必须是 true/false")
			}
			cfg.FallbackEnabled = b
			cfg.fallbackExplicit = true
		case "balance_by_site":
			if !isBool {
				return fmt.Errorf("balance_by_site 必须是 true/false")
			}
			cfg.BalanceBySite = b
		case "max_concurrent_total":
			if !isInt || n < 0 {
				return fmt.Errorf("max_concurrent_total 必须是非负整数")
			}
			cfg.MaxConcurrentTotal = n
		case "upstream_timeout_seconds":
			if !isInt {
				return fmt.Errorf("upstream_timeout_seconds 必须是整数")
			}
			cfg.UpstreamTimeoutSeconds = n
		case "server_read_timeout_seconds":
			if !isInt {
				return fmt.Errorf("server_read_timeout_seconds 必须是整数")
			}
			cfg.ServerReadTimeoutSeconds = n
		case "server_write_timeout_seconds":
			if !isInt {
				return fmt.Errorf("server_write_timeout_seconds 必须是整数")
			}
			cfg.ServerWriteTimeoutSeconds = n
		case "window_requests":
			if !isInt {
				return fmt.Errorf("window_requests 必须是整数")
			}
			cfg.WindowRequests = n
		case "window_limit":
			if !isInt {
				return fmt.Errorf("window_limit 必须是整数")
			}
			cfg.WindowLimit = n
		case "proactive_merge_runs":
			if !isInt {
				return fmt.Errorf("proactive_merge_runs 必须是整数")
			}
			cfg.ProactiveMergeRuns = n
		case "proactive_merge_items":
			if !isInt {
				return fmt.Errorf("proactive_merge_items 必须是整数")
			}
			cfg.ProactiveMergeItems = n
		case "header_replacement":
			if !isBool {
				return fmt.Errorf("header_replacement 必须是 true/false")
			}
			cfg.HeaderReplacement = b
		case "preserve_client_pck":
			if !isBool {
				return fmt.Errorf("preserve_client_pck 必须是 true/false")
			}
			cfg.PreserveClientPck = b
		case "strip_encrypted_outputs":
			if !isBool {
				return fmt.Errorf("strip_encrypted_outputs 必须是 true/false")
			}
			cfg.StripEncryptedOutputs = b
		case "encrypted_content_retry":
			if !isBool {
				return fmt.Errorf("encrypted_content_retry 必须是 true/false")
			}
			cfg.EncryptedContentRetry = b
		case "heartbeat_seconds":
			if !isInt {
				return fmt.Errorf("heartbeat_seconds 必须是整数")
			}
			cfg.HeartbeatSeconds = n
		default:
			return fmt.Errorf("config.yaml 有不支持的顶层字段 %q", key)
		}
		return nil
	}

	// 解析顶层：key: value / key:（嵌套块）/ models 列表。
	seenTop := map[string]bool{}
	for i := 0; i < len(ls); i++ {
		l := ls[i]
		if l.indent != 0 {
			return fmt.Errorf("config.yaml 第 %d 行缩进不对（顶层字段不应缩进）", l.no)
		}
		colon := strings.Index(l.text, ":")
		if colon < 0 {
			return fmt.Errorf("config.yaml 第 %d 行缺少冒号", l.no)
		}
		key := strings.TrimSpace(l.text[:colon])
		if seenTop[key] {
			return fmt.Errorf("config.yaml 第 %d 行: 顶层字段重复", l.no)
		}
		seenTop[key] = true
		rest := strings.TrimSpace(l.text[colon+1:])
		if rest != "" {
			v, err := parseYAMLScalar(rest)
			if err != nil {
				return fmt.Errorf("config.yaml 第 %d 行: %v", l.no, err)
			}
			if err := setScalar(key, v); err != nil {
				return fmt.Errorf("config.yaml 第 %d 行: %v", l.no, err)
			}
			continue
		}
		// 嵌套块：收集后续缩进更深的行。
		var block []yamlLine
		j := i + 1
		for j < len(ls) && ls[j].indent > 0 {
			block = append(block, ls[j])
			j++
		}
		i = j - 1
		if len(block) == 0 {
			return fmt.Errorf("config.yaml %q 后面没有内容", key)
		}
		switch key {
		case "api_key_groups":
			groups, err := parseAPIKeyGroups(block)
			if err != nil {
				return err
			}
			cfg.APIKeyGroups = groups

		case "providers":
			providers, err := parseProviders(block)
			if err != nil {
				return err
			}
			cfg.Providers = providers
		case "models":
			var models []modelEntry
			var cur *modelEntry
			var fields map[string]bool
			for _, b := range block {
				t := b.text
				if strings.HasPrefix(t, "- ") {
					if cur != nil {
						models = append(models, *cur)
					}
					cur = &modelEntry{}
					fields = map[string]bool{}
					t = strings.TrimSpace(t[2:])
					if t == "" {
						continue
					}
				}
				if cur == nil {
					return fmt.Errorf("config.yaml 第 %d 行: models 列表格式不对", b.no)
				}
				c := strings.Index(t, ":")
				if c < 0 {
					return fmt.Errorf("config.yaml 第 %d 行缺少冒号", b.no)
				}
				fk := strings.TrimSpace(t[:c])
				fv, err := parseYAMLScalar(strings.TrimSpace(t[c+1:]))
				if err != nil {
					return fmt.Errorf("config.yaml 第 %d 行: %v", b.no, err)
				}
				fs, isString := fv.(string)
				if fields[fk] || (fk != "enabled" && !isString) {
					return fmt.Errorf("config.yaml 第 %d 行: 模型字段重复或类型错误", b.no)
				}
				fields[fk] = true
				switch fk {
				case "id":
					cur.ID = fs
				case "name":
					cur.Name = fs
				case "owned_by":
					cur.OwnedBy = fs
				case "group":
					cur.Group = fs
				case "reasoning_effort":
					cur.ReasoningEffort = fs
				case "upstream_model":
					cur.UpstreamModel = fs
				case "enabled":
					enabled, ok := fv.(bool)
					if !ok {
						return fmt.Errorf("config.yaml 第 %d 行: model enabled 必须是 true/false", b.no)
					}
					cur.Disabled = !enabled
				default:
					return fmt.Errorf("config.yaml 第 %d 行: models 不支持字段 %q", b.no, fk)
				}
			}
			if cur != nil {
				models = append(models, *cur)
			}
			seenIDs := map[string]bool{}
			for _, m := range models {
				if strings.TrimSpace(m.ID) == "" || seenIDs[m.ID] {
					return fmt.Errorf("models 的 id 为空或重复")
				}
				seenIDs[m.ID] = true
			}
			if len(models) > 0 {
				cfg.Models = models
			}
		case "claude_models":
			var ms []string
			for _, b := range block {
				t := b.text
				if !strings.HasPrefix(t, "- ") {
					return fmt.Errorf("config.yaml 第 %d 行: claude_models 列表格式不对（应为 - 模型名）", b.no)
				}
				fv, err := parseYAMLScalar(strings.TrimSpace(t[2:]))
				if err != nil {
					return fmt.Errorf("config.yaml 第 %d 行: %v", b.no, err)
				}
				if fs, _ := fv.(string); fs != "" {
					ms = append(ms, fs)
				}
			}
			if len(ms) > 0 {
				cfg.ClaudeModels = ms
			}
		case "fingerprint_headers", "claude_headers":
			m := map[string]string{}
			for _, b := range block {
				c := strings.Index(b.text, ":")
				if c < 0 {
					return fmt.Errorf("config.yaml 第 %d 行缺少冒号", b.no)
				}
				fk := strings.TrimSpace(b.text[:c])
				fv, err := parseYAMLScalar(strings.TrimSpace(b.text[c+1:]))
				if err != nil {
					return fmt.Errorf("config.yaml 第 %d 行: %v", b.no, err)
				}
				fs, _ := fv.(string)
				m[fk] = fs
			}
			if key == "fingerprint_headers" {
				cfg.FingerprintHeaders = m
			} else {
				cfg.ClaudeHeaders = m
			}
		default:
			return fmt.Errorf("config.yaml 有不支持的嵌套字段 %q", key)
		}
	}
	return nil
}

func loadConfig(path string) (*config, error) {
	cfg := defaultConfig()
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("读配置文件失败 %s: %v", path, err)
	}
	cfg.configDigest = sha256.Sum256(data)
	if err := parseYAMLConfig(data, cfg); err != nil {
		return nil, err
	}
	return cfg, nil
}

// ---------- 密钥加载 ----------
//
// 优先级（从高到低）：
//  1. --key 命令行参数
//  2. key_json_file（默认执行目录下 config/key.json），支持 key / keys，合并去重
//  3. key_file（默认 /home/user/codex-proxy/key.txt，与 Python 版共用）
//  4. 写在 config.yaml 里的 key（不推荐，配置会被传来传去）
//
// 返回值为密钥列表与来源说明（来源只写路径/方式，绝不含 key 值本身）。
func execDir() string {
	exe, err := os.Executable()
	if err != nil {
		return "."
	}
	return filepath.Dir(exe)
}

func resolveRelative(base, p string) string {
	if p == "" {
		return ""
	}
	if filepath.IsAbs(p) {
		return p
	}
	return filepath.Join(base, p)
}

func normalizeKeys(values []string) []string {
	var keys []string
	seen := make(map[string]bool)
	for _, value := range values {
		if key := strings.TrimSpace(value); key != "" && !seen[key] {
			seen[key] = true
			keys = append(keys, key)
		}
	}
	return keys
}

func parseKeyJSON(data []byte) ([]string, error) {
	var obj struct {
		Key  string   `json:"key"`
		Keys []string `json:"keys"`
	}
	if err := json.Unmarshal(data, &obj); err != nil {
		return nil, err
	}
	return normalizeKeys(append([]string{obj.Key}, obj.Keys...)), nil
}

type providerKeyConfig struct {
	Key           string
	Enabled       bool
	MaxConcurrent int
}

func parseProviderKeyJSON(data []byte, defaultLimit int) ([]providerKeyConfig, error) {
	var raw struct {
		Key  json.RawMessage   `json:"key"`
		Keys []json.RawMessage `json:"keys"`
	}
	if err := json.Unmarshal(data, &raw); err != nil || (raw.Key == nil && raw.Keys == nil) {
		return nil, fmt.Errorf("invalid provider key file")
	}
	items := append([]json.RawMessage(nil), raw.Keys...)
	if len(raw.Key) > 0 {
		items = append([]json.RawMessage{raw.Key}, items...)
	}
	seen := map[string]bool{}
	var out []providerKeyConfig
	for _, item := range items {
		var value string
		entry := providerKeyConfig{Enabled: true, MaxConcurrent: defaultLimit}
		if err := json.Unmarshal(item, &value); err == nil {
			entry.Key = strings.TrimSpace(value)
		} else {
			var obj struct {
				Key           string `json:"key"`
				Enabled       *bool  `json:"enabled"`
				MaxConcurrent *int   `json:"max_concurrent"`
			}
			decoder := json.NewDecoder(bytes.NewReader(item))
			decoder.DisallowUnknownFields()
			if err := decoder.Decode(&obj); err != nil || strings.TrimSpace(obj.Key) == "" {
				return nil, fmt.Errorf("invalid key entry")
			}
			entry.Key = strings.TrimSpace(obj.Key)
			if obj.Enabled != nil {
				entry.Enabled = *obj.Enabled
			}
			if obj.MaxConcurrent != nil {
				if *obj.MaxConcurrent < 0 {
					return nil, fmt.Errorf("invalid per-key concurrency")
				}
				entry.MaxConcurrent = *obj.MaxConcurrent
			}
		}
		if strings.ContainsAny(entry.Key, "\r\n") {
			return nil, fmt.Errorf("invalid provider key")
		}
		if entry.Key == "" || seen[entry.Key] {
			continue
		}
		seen[entry.Key] = true
		if entry.Enabled {
			out = append(out, entry)
		}
	}
	return out, nil
}

func loadKeys(cfg *config, flagKey string) (keys []string, source string, err error) {
	if k := strings.TrimSpace(flagKey); k != "" {
		return []string{k}, "--key 参数", nil
	}
	// 2. JSON 文件
	jsonPath := resolveRelative(execDir(), cfg.KeyJSONFile)
	if jsonPath != "" {
		if data, rerr := os.ReadFile(jsonPath); rerr == nil {
			if keys, jerr := parseKeyJSON(data); jerr != nil {
				// 不输出 JSON 解析错误中的用户内容，避免坏文件泄露密钥片段。
				logf("警告：%s 解析失败，改读 key.txt", jsonPath)
			} else if len(keys) > 0 {
				return keys, "JSON 文件 " + jsonPath, nil
			} else {
				logf("警告：%s 里没有有效 key/keys，改读 key.txt", jsonPath)
			}
		}
	}
	// 3. key.txt
	if cfg.KeyFile != "" {
		if data, rerr := os.ReadFile(cfg.KeyFile); rerr == nil {
			if k := strings.TrimSpace(string(data)); k != "" {
				return []string{k}, "key.txt " + cfg.KeyFile, nil
			}
		}
	}
	// 4. 配置内联
	if strings.TrimSpace(cfg.Key) != "" {
		return []string{strings.TrimSpace(cfg.Key)}, "config.yaml 里的 key 字段", nil
	}
	return nil, "", fmt.Errorf("找不到上游 key：%s 不存在或无有效 key/keys，%s 也读不到，"+
		"请在 %s 里填入 {\"key\": \"...\"}，或在 key.txt 里放 key",
		jsonPath, cfg.KeyFile, jsonPath)
}

// ---------- 第二密钥（Claude 模型专用，v4，2026-12-01） ----------
//
// 与主密钥分开存放：默认读执行目录下 config/key-claude.json，
// 格式同主密钥，支持 key / keys。文件不存在或无有效密钥时返回空池，
// 表示 Claude 通道关闭（不是启动错误）：请求 Claude 模型时 handler
// 会明确返回 503 提示未配置第二密钥，不静默改走 GPT。
func loadClaudeKeys(cfg *config) (keys []string, source string) {
	jsonPath := resolveRelative(execDir(), cfg.ClaudeKeyJSONFile)
	if jsonPath == "" {
		return nil, ""
	}
	data, err := os.ReadFile(jsonPath)
	if err != nil {
		return nil, ""
	}
	keys, jerr := parseKeyJSON(data)
	if jerr != nil {
		logf("警告：%s 解析失败，Claude 通道关闭", jsonPath)
		return nil, ""
	}
	if len(keys) > 0 {
		return keys, "JSON 文件 " + jsonPath
	}
	return nil, ""
}

// ---------- 多密钥池（v4.3） ----------

// keys 在启动后不再改变；轮换游标用原子计数，冷却状态由独立锁保护。
type keyPool struct {
	keys          []string
	nextIndex     atomic.Uint64
	cooldown      time.Duration
	mu            sync.Mutex
	cooldownUntil []time.Time
}

func newKeyPool(keys []string, cooldown time.Duration) *keyPool {
	keys = normalizeKeys(keys)
	return &keyPool{keys: keys, cooldown: cooldown, cooldownUntil: make([]time.Time, len(keys))}
}

func (p *keyPool) size() int {
	if p == nil {
		return 0
	}
	return len(p.keys)
}

// next 跳过本次调用已试过的密钥以及冷却中的密钥。
// 剩余密钥全在冷却时仍返回一把探测；全都试过才返回 -1。
func (p *keyPool) next(tried []bool) int {
	if p.size() == 0 {
		return -1
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	start := int((p.nextIndex.Add(1) - 1) % uint64(len(p.keys)))
	now := time.Now()
	fallback, fallbackOffset := -1, 0
	for offset := 0; offset < len(p.keys); offset++ {
		i := (start + offset) % len(p.keys)
		if tried != nil && tried[i] {
			continue
		}
		if fallback == -1 {
			fallback, fallbackOffset = i, offset
		}
		if !now.Before(p.cooldownUntil[i]) {
			// 游标推进到实际选中项之后，避免冷却项前的空位让下一把扎堆。
			p.nextIndex.Add(uint64(offset))
			return i
		}
	}
	if fallback >= 0 {
		p.nextIndex.Add(uint64(fallbackOffset))
	}
	return fallback
}

func (p *keyPool) failed(i int) {
	if p.cooldown <= 0 {
		return
	}
	p.mu.Lock()
	p.cooldownUntil[i] = time.Now().Add(p.cooldown)
	p.mu.Unlock()
}

func (p *keyPool) succeeded(i int) {
	p.mu.Lock()
	p.cooldownUntil[i] = time.Time{}
	p.mu.Unlock()
}

// 密钥失败只看非 200 HTTP 错误；HTTP 200 的 SSE 仍交给既有事件处理。
// 429 明确按密钥限流处理，即使文案含会话限制；其他状态优先排除既有恢复错误。
func httpStatusLooksKeyFailure(status int, body string) bool {
	if status == http.StatusTooManyRequests {
		return true
	}
	if status < 400 || textLooksSessionFull(body) || textLooksTurnLimit(body) || textLooksEncryptedContent(body) {
		return false
	}
	switch status {
	case http.StatusUnauthorized, http.StatusForbidden, http.StatusPaymentRequired:
		return true
	}
	low := strings.ToLower(body)
	// 不单独匹配 exhausted / insufficient / limit，避免把上下文、工具或会话上限当额度。
	for _, keyword := range []string{
		"insufficient_quota", "quota_exceeded", "quota exhausted", "quota exceeded",
		"exhausted quota", "exceeded your current quota", "quota has been exhausted",
		"rate limit", "rate_limit", "too many requests",
		"insufficient balance", "insufficient_balance", "insufficient credit", "insufficient funds",
		"account exhausted", "account_exhausted", "account has been exhausted", "credits exhausted", "balance exhausted",
		"余额不足", "余额耗尽", "余额用尽", "额度不足", "额度耗尽", "额度用尽", "额度已用完",
		"配额不足", "配额耗尽", "超出配额", "请求频率过高", "请求过于频繁", "触发限流",
	} {
		if strings.Contains(low, keyword) {
			return true
		}
	}
	return false
}

// ccIdentitySentence 是上游对 Claude 模型的客户端校验句（2026-12-01 实测）：
// 上游不看请求头（无头、Codex 头、Claude Code 头都试过），只看请求的
// system / instructions 文本里有没有这句话；没有就回 403
// client_not_allowed（“本站 Claude 模型仅支持 Claude Code 客户端使用”）。
// 真 Claude Code 客户端的 system 开头就是这句，原样透传即可；其他
// 客户端（Codex、chat 调用方）没有这句，代理在 Claude 通道自动补上。
const ccIdentitySentence = "You are Claude Code, Anthropic's official CLI for Claude."

// ensureCCIdentity 保证 instructions 里含有上游校验的那句话：
// 已有就原样返回；没有就把那句话加在最前面（原文保留在后）。
func ensureCCIdentity(instructions string) string {
	if strings.Contains(instructions, ccIdentitySentence) {
		return instructions
	}
	if strings.TrimSpace(instructions) == "" {
		return ccIdentitySentence
	}
	return ccIdentitySentence + "\n\n" + instructions
}

const (
	apiResponses = "/v1/responses"
	apiCompact   = "/v1/responses/compact"
	apiChat      = "/v1/chat/completions"
	apiMessages  = "/v1/messages"
)

// upstreamRoute 保留 GPT / Claude 原通道，并为精确模型匹配携带 provider 候选状态。
type upstreamRoute struct {
	claude          bool
	model           string // 客户端可见模型名；provider 的 upstream_model 仅在发送时替换。
	reasoningEffort string
	upstreamModel   string
	disabled        bool
	group           *apiKeyGroup
	clientHeaders   http.Header
	keys            *keySelection
	providers       *providerSelection
	api             string // 客户端入口，独立于 provider 的上游协议。
}

type provider struct {
	cfg               providerConfig
	keys              *keyPool
	source            string
	keyLimits         []int
	keyIDs            [][sha256.Size]byte
	siteCooldownUntil *atomic.Int64
}

type providerCandidate struct {
	provider *provider
	key      int
}

// 每个客户端模型独立轮换，冷却仍属于 provider 的密钥池，别名共享冷却。
type providerModelPool struct {
	candidates []providerCandidate
	nextIndex  int
	nextKey    map[*provider]int
	gate       *providerGate
	retired    bool
}

type providerSnapshot struct {
	auth            *config
	providers       []*provider
	models          map[string]*providerModelPool
	entries         []modelEntry
	fallbackEnabled bool
	forcedModel     string
	disabled        map[string]bool
}

type releaseOnCloseReadCloser struct {
	io.ReadCloser
	release func()
	once    sync.Once
}

func (r *releaseOnCloseReadCloser) Close() error {
	var err error
	r.once.Do(func() { err = r.ReadCloser.Close(); r.release() })
	return err
}

type providerSelection struct {
	pool           *providerModelPool
	index          int
	failed         []bool
	payloads       map[*provider]map[string]interface{}
	windowProvider *provider
	windowID       string
	windowCalls    int
	windows        map[*provider]string
	sessionKey     string
	source         string
	omitUsage      map[*provider]bool
}

func (r upstreamRoute) provider() *provider {
	if r.providers == nil || r.providers.index < 0 {
		return nil
	}
	return r.providers.pool.candidates[r.providers.index].provider
}

func (r upstreamRoute) turnLimited() bool {
	if r.providers == nil {
		return true // 既有 Claude 轮数合并策略保留。
	}
	p := r.provider()
	return p != nil && p.cfg.TurnLimit
}

func (r upstreamRoute) windowed() bool { return !r.claude && r.turnLimited() }

func (s *server) initProviders() {
	if err := s.initProvidersChecked(); err != nil {
		logf("Provider 初始化失败")
	}
}

func (s *server) watchProviderConfig(ctx context.Context) {
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			s.reloadProvidersIfChanged()
		}
	}
}

// 每个客户端请求独享选择状态；既有换窗/合并/剥离重试继续用当前密钥，
// 只有明确的 HTTP 密钥失败才切换。耗尽后缓存最后错误，避免外层重试重复试钥匙。
type keySelection struct {
	index        int
	failed       []bool
	failureCount int
	lastStatus   int
	lastBody     string
}

// isClaudeModel 判断模型名是否走 Claude 通道：配置列表精确匹配，
// 或任何 claude- 前缀（上游以后上新 Claude 模型时不用改配置）。
func (s *server) isClaudeModel(model string) bool {
	if model == "" {
		return false
	}
	for _, m := range s.cfg.ClaudeModels {
		if model == m {
			return true
		}
	}
	return strings.HasPrefix(model, "claude-")
}

func (s *server) currentProviderSnapshot() *providerSnapshot {
	if snapshot := s.providerRuntime.Load(); snapshot != nil {
		return snapshot
	}
	return &providerSnapshot{providers: s.providers, models: s.providerModels, entries: s.cfg.Models, fallbackEnabled: s.cfg.FallbackEnabled, forcedModel: s.cfg.ForcedModel}
}

// routeFor 按客户端请求的模型名选通道。请求的是 Claude 模型但第二
// 密钥未配置时仍返回 claude 通道（model 保留原名），由 handler 明确
// 报错，不静默改走 GPT。
func (s *server) routeFor(requested string) upstreamRoute {
	keys := &keySelection{index: -1}
	snapshot := s.currentProviderSnapshot()
	if requested == "" {
		requested = snapshot.forcedModel
	}
	if snapshot.disabled[requested] {
		return upstreamRoute{model: requested, disabled: true}
	}
	if requested != "" {
		if pool := snapshot.models[requested]; pool != nil {
			choice := &providerSelection{pool: pool, index: pool.next(nil), failed: make([]bool, len(pool.candidates)), payloads: map[*provider]map[string]interface{}{}, windows: map[*provider]string{}, omitUsage: map[*provider]bool{}}
			route := upstreamRoute{model: requested, providers: choice}
			for _, entry := range snapshot.entries {
				if entry.ID == requested {
					route.reasoningEffort = entry.ReasoningEffort
					route.upstreamModel = entry.UpstreamModel
					break
				}
			}
			return route
		}
	}
	if !snapshot.fallbackEnabled {
		return upstreamRoute{model: requested, disabled: true}
	}
	if s.isClaudeModel(requested) {
		return upstreamRoute{claude: true, model: requested, keys: keys}
	}
	// 主通道按前缀透传，兼容尚未列入 /v1/models 的新模型。
	if strings.HasPrefix(requested, "gpt-") || strings.HasPrefix(requested, "codex-") {
		return upstreamRoute{model: requested, keys: keys}
	}
	if snapshot.disabled[snapshot.forcedModel] {
		return upstreamRoute{model: requested, disabled: true}
	}
	return upstreamRoute{model: snapshot.forcedModel, keys: keys}
}

var clientHeaderNames = map[string]bool{
	"user-agent": true, "originator": true, "version": true, "openai-beta": true,
	"x-app": true, "anthropic-version": true, "anthropic-beta": true,
}

func (s *server) routeForRequest(r *http.Request, payload map[string]interface{}, group *apiKeyGroup) upstreamRoute {
	model, _ := payload["model"].(string)
	route := s.routeFor(model)
	route.api = strings.TrimRight(r.URL.Path, "/")
	route.group = group
	if group == nil && s.cfg.HeaderReplacement {
		return route
	}
	normalize := group != nil && group.HeaderReplacement
	// 只保留客户端身份头。鉴权、会话窗口和传输相关的头由代理或 net/http 设置。
	route.clientHeaders = make(http.Header)
	for name := range clientHeaderNames {
		if normalize && name != "anthropic-version" {
			continue
		}
		for _, value := range r.Header.Values(name) {
			route.clientHeaders.Add(name, value)
		}
	}
	// Connection 点名的字段也是逐跳头，即使它在上述列表中。
	for _, line := range r.Header.Values("Connection") {
		for _, name := range strings.Split(line, ",") {
			route.clientHeaders.Del(strings.TrimSpace(name))
		}
	}
	if normalize {
		route.clientHeaders.Set("User-Agent", "codex-proxy-go/4.6")
		if route.clientHeaders.Get("anthropic-version") == "" && (route.claude || route.api == apiMessages) {
			route.clientHeaders.Set("anthropic-version", "2023-06-01")
		}
	}
	return route
}

func (s *server) routeAvailable(w http.ResponseWriter, route upstreamRoute) bool {
	if route.disabled {
		s.sendJSON(w, http.StatusServiceUnavailable, errorEnvelope("模型未配置启用的上游: "+route.model))
		return false
	}
	if route.providers != nil && route.providers.index < 0 {
		s.sendJSON(w, http.StatusServiceUnavailable, errorEnvelope("模型 "+route.model+" 暂无可用密钥或站点正在冷却"))
		return false
	}
	if route.claude && !s.claudeEnabled() {
		s.sendJSON(w, http.StatusServiceUnavailable, errorEnvelope("Claude 模型未配置第二密钥（config/key-claude.json），无法调用 "+route.model))
		return false
	}
	return true
}

func routePayload(payload map[string]interface{}, route upstreamRoute) map[string]interface{} {
	if p := route.provider(); p != nil {
		if prepared := route.providers.payloads[p]; prepared != nil {
			return prepared
		}
	}
	return payload
}

func (s *server) claudeEnabled() bool { return s.claudeKeys.size() > 0 }

func (s *server) logKeyPools(keySource, claudeKeySource string) {
	logf("GPT 密钥池：%d 把，来源：%s", s.apiKeys.size(), keySource)
	logf("密钥失败冷却：%d 秒（0 = 不冷却）", s.cfg.KeyCooldownSeconds)
	if s.claudeEnabled() {
		logf("Claude 密钥池：%d 把，来源：%s", s.claudeKeys.size(), claudeKeySource)
		logf("Claude 通道：开启，模型 %s（另含任何 claude- 前缀）走独立密钥池", strings.Join(s.cfg.ClaudeModels, ", "))
	} else {
		logf("Claude 密钥池：0 把，来源：%s（不存在或无有效 key/keys）；通道关闭，Claude 模型请求会返回 503", s.cfg.ClaudeKeyJSONFile)
	}
}

func (s *server) logInboundPolicy() {
	groups := s.cfg.APIKeyGroups
	if len(groups) == 0 {
		logf("入站鉴权：未启用，使用全局 header_replacement=%t", s.cfg.HeaderReplacement)
		return
	}
	var total, normalized int
	for _, group := range groups {
		total += len(group.keyHashes)
		if group.HeaderReplacement {
			normalized++
		}
	}
	logf("入站鉴权：%d 组，共 %d 把密钥（透传 %d 组，规范化 %d 组）", len(groups), total, len(groups)-normalized, normalized)
}

// findRealErrorEvent 返回事件列表里第一个真正的错误事件（没有则 nil）。
func findRealErrorEvent(events []map[string]interface{}) map[string]interface{} {
	for _, evt := range events {
		if eventIsRealError(evt) {
			return evt
		}
	}
	return nil
}

// ---------- 会话窗口 ----------

// 一个会话的窗口状态：当前窗口 ID + 本窗口内已用请求数。
type sessionWindow struct {
	windowID   string
	count      int
	source     string // 会话来源标签（日志用，如 ip / prompt_cache_key）
	lastAccess time.Time
}

type server struct {
	cfg                 *config
	apiKeys             *keyPool
	claudeKeys          *keyPool // v4.3：Claude 独立密钥池；空 = 通道关闭
	providers           []*provider
	providerModels      map[string]*providerModelPool
	providerRuntime     atomic.Pointer[providerSnapshot]
	gate                providerGate
	configPath          string
	providerReloadHash  [sha256.Size]byte
	lastReloadErrorHash [sha256.Size]byte
	mu                  sync.Mutex
	windows             map[string]*sessionWindow // 会话键 -> 窗口（每个会话独立计数）

	httpClient *http.Client
}

func (s *server) routeWindow(sessKey, source, failedID string, route upstreamRoute) (string, string, bool) {
	if route.providers == nil {
		return s.getWindow(sessKey, source, failedID)
	}
	choice := route.providers
	choice.sessionKey, choice.source = sessKey, source
	choice.windowCalls++
	p := route.provider()
	if p == nil || !p.cfg.TurnLimit {
		return "", source, false
	}
	if choice.windowCalls > 1 && choice.windowProvider == p {
		failedID = choice.windowID
	}
	id, src, changed := s.getWindow("provider:"+p.cfg.Name+":"+sessKey, source, failedID)
	choice.windowID, choice.windowProvider = id, p
	choice.windows[p] = id
	return id, src, changed
}

func newWindowID() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		// crypto/rand 几乎不会失败；万一失败用时间戳兜底，保证不撞号
		return fmt.Sprintf("win-%016x", time.Now().UnixNano())
	}
	return "win-" + hex.EncodeToString(b[:])
}

func sessionDigest(kind, value string) string {
	h := sha256.Sum256([]byte(value))
	return kind + ":" + hex.EncodeToString(h[:12])
}

// sessionKeyFor 按优先级从请求里取会话身份。
// 返回会话键、来源标签、客户端原 prompt_cache_key（可能为空）。
// 优先级：client_metadata.session_id > client_metadata.thread_id >
// conversation_id > prompt_cache_key > 客户端 IP。
func sessionKeyFor(payload map[string]interface{}, r *http.Request) (key, source, clientPck string) {
	if v, ok := payload["prompt_cache_key"].(string); ok && v != "" {
		clientPck = v
	}
	if md, ok := payload["client_metadata"].(map[string]interface{}); ok {
		if v, ok := md["session_id"].(string); ok && v != "" {
			return sessionDigest("sid", v), "client_metadata.session_id", clientPck
		}
		if v, ok := md["thread_id"].(string); ok && v != "" {
			return sessionDigest("sid", v), "client_metadata.thread_id", clientPck
		}
	}
	if v, ok := payload["conversation_id"].(string); ok && v != "" {
		return sessionDigest("sid", v), "conversation_id", clientPck
	}
	if clientPck != "" {
		return sessionDigest("pck", clientPck), "prompt_cache_key", clientPck
	}
	ip, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil || ip == "" {
		ip = r.RemoteAddr
	}
	return "ip:" + ip, "ip", ""
}

// getWindow 取会话当前窗口；计数达到 window_requests 就轮换一个新窗口。
// failedWindowID 非空表示上次尝试用的窗口已满需轮换；若当前窗口已不是
// 它（并发请求已轮换过），直接复用新窗口，不重复轮换（v4.2 审查修复）。
// 返回窗口 ID、来源标签、是否刚轮换。
func (s *server) getWindow(sessKey, source, failedWindowID string) (string, string, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	w, ok := s.windows[sessKey]
	if !ok {
		// v4.2：窗口表容量上限，超限回收最久未用的会话。
		if len(s.windows) >= 4096 {
			var oldestKey string
			var oldest time.Time
			for k, ow := range s.windows {
				if oldestKey == "" || ow.lastAccess.Before(oldest) {
					oldestKey, oldest = k, ow.lastAccess
				}
			}
			delete(s.windows, oldestKey)
		}
		w = &sessionWindow{windowID: newWindowID(), source: source, lastAccess: time.Now()}
		s.windows[sessKey] = w
		logf("会话窗口轮换：会话 %s（%s）新窗口 %s（每 %d 次请求一换）",
			sessKey, source, w.windowID, s.cfg.WindowRequests)
		w.count = 1
		return w.windowID, source, true
	}
	w.lastAccess = time.Now()
	forceNew := failedWindowID != "" && w.windowID == failedWindowID
	if forceNew || w.count >= s.cfg.WindowRequests {
		old := w.windowID
		w.windowID = newWindowID()
		w.count = 1
		w.source = source
		if forceNew {
			logf("会话窗口轮换：会话 %s（%s）新窗口 %s（上游会话已满，保底重试；旧窗口 %s）",
				sessKey, source, w.windowID, old)
		} else {
			logf("会话窗口轮换：会话 %s（%s）新窗口 %s（每 %d 次请求一换）",
				sessKey, source, w.windowID, s.cfg.WindowRequests)
		}
		return w.windowID, source, true
	}
	w.count++
	return w.windowID, w.source, false
}

// ---------- “会话已满”判定 ----------
//
// 真实上游的会话满错误格式已于 2026-11-25 21:30 确认（用户客户端
// CC Switch 在调 /v1/responses 时收到的 HTTP 400 原文）：
//
//	"当前会话已达到 100 次请求上限，请新开一个会话后继续（Codex 输入 /new，
//	 其他客户端新建对话）。This session has reached the limit of 100 requests.
//	 Please start a new session to continue."
//
// 判定按这段原文的关键词做（中英文全认）；旧的宽匹配关键词保留作兜底。
// HTTP 4xx 状态 + 正文含以下任一关键词，或 SSE 真正的错误事件 JSON 里含
// 以下任一关键词，就当作会话已满处理。注意：SSE 匹配只对真正的错误事件
// 做（见 eventIsRealError），正常事件即使含宽匹配词（如 tools 描述里的
// exceed）也不得判为会话已满——2026-11-26 实测证实，不加这个门会把正常
// 流式输出误判成会话已满而主动掐断流，代价远大于一次多余的换窗重试。
// 注意：textLooksSessionFull 会先把正文转小写，所以英文关键词一律小写。
var sessionFullKeywords = []string{
	// 真实报错原文里的关键词（2026-11-25 21:30 确认）
	"当前会话已达到 100 次请求上限", "请新开一个会话后继续",
	"100 次请求上限", "100 requests", "reached the limit",
	"limit of 100", "start a new session",
	"this session has reached the limit of 100 requests",
	"please start a new session to continue",
	// 旧的宽匹配（保留作兜底）
	"session_full", "session_limit", "session round", "round limit",
	"round_limit", "100 rounds", "conversation limit",
}

func textLooksSessionFull(text string) bool {
	low := strings.ToLower(text)
	for _, kw := range sessionFullKeywords {
		if strings.Contains(low, kw) {
			return true
		}
	}
	return false
}

func httpStatusLooksSessionFull(status int, body string) bool {
	if status != 400 && status != 403 && status != 429 {
		return false
	}
	return textLooksSessionFull(body)
}

// ---------- “轮数已满”判定 ----------
//
// 上游另一套上限：按对话内容计的模型回复轮数，已于 2026-11-25 21:54 确认
// （用户客户端 CC Switch 在调 /v1/responses 时收到的 HTTP 400 原文）：
//
//	{"error":{"code":"session_turn_limit_exceeded","message":"当前会话模型已回复
//	 105 轮，达到上限。Codex 请输入 /compact 压缩上下文后继续，或输入 /new 新开会话；
//	 其他客户端请新建对话。This conversation has reached 105 model turns.
//	 Run /compact to continue with a summarized context, or /new to start a new session.",
//	 "type":"invalid_request_error"}}
//
// 轮数取决于对话内容，单换窗口无效。能合并时合并历史后再试一次。
// 注：上面引用的报错原文里的“105 轮”是当时已回复的轮数；用户 2026-11-26
// 纠正，上限本身是 100 轮（不是 105 轮），本文与 README 里关于上限的说法
// 一律按 100 轮写；报错原文与 Mock 回放里的引文保持原样不动。
// 判定优先级高于“会话已满”：这段报错里也有 "start a new session"，
// code 里也有 "exceed"，不先判轮数会被误判成会话满而白白重试。
// 关键词与“100 次请求”那类错不重叠：“达到上限”在 100 次报错里是
// “达到 100 次请求上限”（中间隔着“100 次请求”，不是连续子串），
// “已回复”只在轮数报错里出现。
// 注意：textLooksTurnLimit 会先把正文转小写，所以英文关键词一律小写。
var turnLimitKeywords = []string{
	// 真实报错原文里的关键词（2026-11-25 21:54 确认）
	"session_turn_limit_exceeded", "turn_limit", "model turns",
	"已回复",
}

func textLooksTurnLimit(text string) bool {
	low := strings.ToLower(text)
	for _, kw := range turnLimitKeywords {
		if strings.Contains(low, kw) {
			return true
		}
	}
	return false
}

func httpStatusLooksTurnLimit(status int, body string) bool {
	if status != 400 && status != 403 && status != 429 {
		return false
	}
	return textLooksTurnLimit(body)
}

// ---------- “加密内容解不开”判定（v3，2026-11-28） ----------
//
// 上游第三类错：历史里的加密内容（reasoning 的 encrypted_content、
// 工具返回里的密文块等）绑定其产生时的对话上下文，换了上下文
// （压缩/合并后重拼）再发，上游解不开、整轮拒绝。实测原文
// （2026-11-28，代理日志里同一会话连着出现多次）：
//
//	{"type":"response.failed","response":{"error":{"code":
//	 "invalid_encrypted_content","message":"Encrypted function output
//	 content could not be decrypted or decoded."},"status":"failed",...}}
//
// 历史上还出现过同 code 的变体 message：
// "Encrypted content is invalid for this conversation."
//
// 与前两类的区别：这类错不靠换窗口、也不靠合并能修——密文本身还在
// input 里，发多少次拒多少次；唯一出路是把密文从 input 里去掉再发
// （见 sanitizeInputForEncryptedRetry 的“最小剥离”）。判定关键词只认
// 上面实测过的原文，不做宽匹配；流式判定同样只对真正的错误事件做
// （见 eventIsRealError），正常输出里出现这些词不触发。
// 注意：判定函数会先把正文转小写，所以英文关键词一律小写。
var encryptedContentKeywords = []string{
	"invalid_encrypted_content",
	"could not be decrypted or decoded",
	"encrypted function output content",
	"encrypted content is invalid for this conversation",
}

func textLooksEncryptedContent(text string) bool {
	low := strings.ToLower(text)
	for _, kw := range encryptedContentKeywords {
		if strings.Contains(low, kw) {
			return true
		}
	}
	return false
}

func httpStatusLooksEncryptedContent(status int, body string) bool {
	if status != 400 && status != 403 && status != 429 {
		return false
	}
	return textLooksEncryptedContent(body)
}

// truncateForLog 把文本截断到前 n 个字符，超长时末尾加截断说明。
func truncateForLog(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n]) + "……（原文已截断至前 2000 字符）"
}

// logMergedPayloadSize 在每次合并历史成功后记一行合并后 payload 的大小：
// 发给上游的整个请求 JSON 字节数 + 粗略 token 估算（字节数/4）。
// 用途：验证“合并后的巨型消息本身太大”这个猜想——如果合并后 payload
// 仍有几十上百 KB，上游可能因为单条消息过大而拒绝。
// 注意：提前合并时 prompt_cache_key 还没加上（在调上游时才加），
// 误差只有几十字节；只记日志，不改 payload。
func logMergedPayloadSize(payload map[string]interface{}, sessKey string) {
	b, err := marshalJSONNoEscape(payload)
	if err != nil {
		return
	}
	logf("合并后 payload 约 %d 字节（约 %d token）：会话 %s", len(b), len(b)/4, sessKey)
}

// logRemainingOpaque 仅统计合并后的长串位置、数量与长度，用于诊断请求大小。
// 长串可能是路径、哈希或编码数据，统计值不参与清理或重试。
func logRemainingOpaque(payload map[string]interface{}, sessKey string, numBlocks int) {
	input, ok := payload["input"].([]interface{})
	if !ok {
		return
	}
	var findings []string
	// scanText 扫一段文本，返回一条“位置 + 字段 + 处数 + 最长长度”的记录，
	// 没找到返回 ""。field 为空时只写位置。
	scanText := func(where, field, s string) string {
		n, max := countOpaqueRuns(s)
		if n == 0 {
			return ""
		}
		if field == "" {
			return fmt.Sprintf("%s 仍含不透明长串 %d 处（最长 %d 字符）", where, n, max)
		}
		return fmt.Sprintf("%s %s 仍含不透明长串 %d 处（最长 %d 字符）", where, field, n, max)
	}
	scanContentBlocks := func(where, field string, content interface{}) {
		switch c := content.(type) {
		case string:
			if f := scanText(where, field, c); f != "" {
				findings = append(findings, f)
			}
		case []interface{}:
			for _, p := range c {
				pm, ok := p.(map[string]interface{})
				if !ok {
					continue
				}
				if t, ok := pm["text"].(string); ok && t != "" {
					if f := scanText(where, field, t); f != "" {
						findings = append(findings, f)
					}
				} else {
					b, _ := marshalJSONNoEscape(pm)
					if f := scanText(where, field, string(b)); f != "" {
						findings = append(findings, f)
					}
				}
			}
		}
	}
	for idx, item := range input {
		// idx < numBlocks 是历史块消息，之后是 tail 项（与 mergeHistory 的构造一致）。
		m, ok := item.(map[string]interface{})
		if !ok {
			if s, ok := item.(string); ok {
				where := fmt.Sprintf("第 %d 项", idx)
				if idx >= numBlocks {
					where = fmt.Sprintf("tail 第 %d 项", idx-numBlocks+1)
				}
				if f := scanText(where, "（字符串）", s); f != "" {
					findings = append(findings, f)
				}
			}
			continue
		}
		typ, _ := m["type"].(string)
		if idx < numBlocks {
			// 历史块消息：只扫它的文本内容，处数与最长长度各记一笔。
			scanContentBlocks(fmt.Sprintf("历史块 %d 文本", idx+1), "", m["content"])
			continue
		}
		where := fmt.Sprintf("tail 第 %d 项", idx-numBlocks+1)
		switch typ {
		case "message":
			scanContentBlocks(where, "message.content", m["content"])
		case "function_call_output":
			out, present := m["output"]
			if !present || out == nil {
				continue
			}
			switch o := out.(type) {
			case string:
				if f := scanText(where, "function_call_output.output", o); f != "" {
					findings = append(findings, f)
				}
			case []interface{}:
				for _, p := range o {
					pm, ok := p.(map[string]interface{})
					if !ok {
						continue
					}
					if t, ok := pm["text"].(string); ok && t != "" {
						if f := scanText(where, "function_call_output.output", t); f != "" {
							findings = append(findings, f)
						}
					} else {
						b, _ := marshalJSONNoEscape(pm)
						if f := scanText(where, "function_call_output.output", string(b)); f != "" {
							findings = append(findings, f)
						}
					}
				}
			default:
				b, _ := marshalJSONNoEscape(out)
				if f := scanText(where, "function_call_output.output", string(b)); f != "" {
					findings = append(findings, f)
				}
			}
		case "function_call":
			if args, ok := m["arguments"].(string); ok && args != "" {
				if f := scanText(where, "function_call.arguments", args); f != "" {
					findings = append(findings, f)
				}
			}
		case "reasoning":
			if ec, present := m["encrypted_content"]; present && ec != nil {
				l := 0
				if s, ok := ec.(string); ok {
					l = len([]rune(s))
				} else {
					b, _ := marshalJSONNoEscape(ec)
					l = len(b)
				}
				if l > 0 {
					findings = append(findings, fmt.Sprintf("%s reasoning.encrypted_content 仍在（长 %d 字符）", where, l))
				}
			}
			scanContentBlocks(where, "reasoning.summary", m["summary"])
		default:
			b, _ := marshalJSONNoEscape(m)
			if f := scanText(where, typ+" 整项", string(b)); f != "" {
				findings = append(findings, f)
			}
		}
	}
	if len(findings) == 0 {
		logf("合并后长串统计：会话 %s：无", sessKey)
		return
	}
	shown := findings
	suffix := ""
	if len(findings) > 10 {
		shown = findings[:10]
		suffix = fmt.Sprintf("；另有 %d 处未列出", len(findings)-10)
	}
	logf("合并后长串统计：会话 %s：共 %d 处：%s%s", sessKey, len(findings), strings.Join(shown, "；"), suffix)
}

// 只记录是否收到有效完成事件，不在日志里展开可能包含请求内容的上游错误。
func logStreamEnd(sessKey string, completed bool) {
	yesNo := "否"
	if completed {
		yesNo = "是"
	}
	logf("流式收尾：收到 response.completed：%s，会话 %s", yesNo, sessKey)
}

// logClientGone 在流式收尾时记一行：客户端是否已经断开。只记日志，不改行为。
// 背景（2026-11-26）：长对话 18:38:06 那次上游 96 秒后回完、日志“流式收尾：
// 是”，但用户那边全是报错、根本没收到回复——“流式收尾：是”只说明上游回完
// 了，不说明客户端收到了：写回的错误在 writeSSEData 里被丢掉（_, _ = w.Write），
// 客户端中途断开时日志里原来一条痕迹都没有。r.Context() 是请求上下文，
// 客户端断开时由 net/http 取消，所以收尾时它非空就说明客户端已经不在了。
// 诚实说明：这行只能证明“客户端在收尾时已断开”；没有这行也不能证明客户端
// 收到了——断开发生在最后一次写回之后时，收尾检查可能还看不到（残留盲区）。
func logClientGone(r *http.Request, sessKey string) {
	if r.Context().Err() != nil {
		logf("客户端已断开：会话 %s", sessKey)
	}
}

// ---------- 合并历史与显式加密内容处理 ----------

const encryptedOutputNote = "[加密内容未传送，代理没有明文]"

// base64LikeChar 判断字符是否属于 base64/hex 一类不透明编码字符集。
func base64LikeChar(r rune) bool {
	return r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' ||
		r == '+' || r == '/' || r == '=' || r == '-' || r == '_' || r == '.'
}

// countOpaqueRuns 数一段字符串里 ≥32 字符的连续 base64/hex 长串有几处，
// 以及最长的一处有多长（rune 数）。诊断用：只返回个数与长度，不返回内容。
func countOpaqueRuns(s string) (n, maxLen int) {
	run := 0
	flush := func() {
		if run >= 32 {
			n++
			if run > maxLen {
				maxLen = run
			}
		}
		run = 0
	}
	for _, r := range s {
		if base64LikeChar(r) {
			run++
		} else {
			flush()
		}
	}
	flush()
	return n, maxLen
}

func copyItemMap(m map[string]interface{}) map[string]interface{} {
	cp := make(map[string]interface{}, len(m))
	for k, v := range m {
		cp[k] = v
	}
	return cp
}

// 只检查协议规定的条目和内容块。字符串（含 JSON 文本）、调用参数和
// 业务对象内部的数据均不递归扫描。只有字段被移除时才复制对象。
func stripEncryptedBlock(value interface{}, inArray bool) (interface{}, bool) {
	m, ok := value.(map[string]interface{})
	if !ok {
		return value, false
	}
	typ, _ := m["type"].(string)
	if typ != "encrypted" && typ != "encrypted_content" {
		if _, exists := m["encrypted_content"]; !exists {
			return value, false
		}
		cp := copyItemMap(m)
		delete(cp, "encrypted_content")
		if len(cp) > 0 && !(len(cp) == 1 && (typ == "input_text" || typ == "output_text" || typ == "text")) {
			return cp, true
		}
	}
	if inArray {
		return map[string]interface{}{"type": "input_text", "text": encryptedOutputNote}, true
	}
	return encryptedOutputNote, true
}

func stripEncryptedBlocks(value interface{}) (interface{}, bool) {
	blocks, ok := value.([]interface{})
	if !ok {
		return stripEncryptedBlock(value, false)
	}
	var cleaned []interface{}
	for i, block := range blocks {
		if b, changed := stripEncryptedBlock(block, true); changed {
			if cleaned == nil {
				cleaned = append([]interface{}(nil), blocks...)
			}
			cleaned[i] = b
		}
	}
	if cleaned == nil {
		return value, false
	}
	return cleaned, true
}

// 首发仅处理两类工具结果。合并、解密重试还检查其他历史项的显式字段和
// 内容块，保留 call_id、参数、推理摘要等明文。不同候选可安全共享原输入。
func stripEncryptedItem(item interface{}, toolsOnly bool) (interface{}, bool) {
	m, ok := item.(map[string]interface{})
	if !ok {
		return item, false
	}
	typ, _ := m["type"].(string)
	tool := typ == "function_call_output" || typ == "custom_tool_call_output"
	if toolsOnly && !tool {
		return item, false
	}
	if typ == "encrypted" || typ == "encrypted_content" {
		return map[string]interface{}{"type": "message", "role": "user", "content": encryptedOutputNote}, true
	}
	var cp map[string]interface{}
	if _, exists := m["encrypted_content"]; exists {
		cp = copyItemMap(m)
		delete(cp, "encrypted_content")
		if tool && m["output"] == nil {
			cp["output"] = encryptedOutputNote
		}
	}
	fields := []string{"content"}
	if tool {
		fields = []string{"output"}
	} else if typ == "reasoning" {
		fields = []string{"content", "summary"}
	}
	for _, field := range fields {
		if cleaned, changed := stripEncryptedBlocks(m[field]); changed {
			if cp == nil {
				cp = copyItemMap(m)
			}
			cp[field] = cleaned
		}
	}
	if cp == nil {
		return item, false
	}
	return cp, true
}

func sanitizeTailItem(item interface{}, strip bool) interface{} {
	if strip {
		item, _ = stripEncryptedItem(item, false)
	}
	return item
}

// 写时复制。没有显式标记时返回零，调用方直接传达上游错误。
func stripEncryptedInput(payload map[string]interface{}, toolsOnly bool) int {
	input, _ := payload["input"].([]interface{})
	var cleaned []interface{}
	changed := 0
	for i, item := range input {
		if next, ok := stripEncryptedItem(item, toolsOnly); ok {
			if cleaned == nil {
				cleaned = append([]interface{}(nil), input...)
			}
			cleaned[i] = next
			changed++
		}
	}
	if changed > 0 {
		payload["input"] = cleaned
	}
	return changed
}

func sanitizeInputForEncryptedRetry(payload map[string]interface{}) int {
	return stripEncryptedInput(payload, false)
}

func stripInputToolOutputsEncrypted(payload map[string]interface{}) int {
	return stripEncryptedInput(payload, true)
}

const (
	mergeInputMinLen           = 60 // input 项数超过这个才值得合并
	mergeKeepTailRuns          = 30 // 合并后保留最后这么多段原样（段数，见 100.txt 事实二）
	mergeBlockMaxRuns          = 20 // 每个历史密封块最多这么多段
	mergeKeepTailItemsFallback = 40 // 段数 ≤ 30 但仍要合并时（项数兜底触发的单段巨对话），改按项数留最后这么多项
)

// ---------- 段数（run）计数 ----------
//
// 上游 100 轮上限数的是 assistant 连续段（run），不是项数——见 100.txt
// 事实二（实测判定矩阵，离线脚本 run-counter-check.py 已全部通过）：
// 一段 = 顺序扫描 input 时连续的 assistant 侧项；user / system /
// developer / function_call_output（工具结果）打断段；一段内混排
// assistant 文本、function_call、reasoning 只算 1 段。
// 开新段的项：assistant message（含空消息）、function_call、
// custom_tool_call、reasoning。custom_tool_call_output 按文档定义
// “任何工具结果都会打断段”算打断（判定矩阵没单独测它）；agent_message
// 不改变段状态（子代理交接项，既不开段也不打断）。字符串项按 user 消息
// 处理（打断段，与 renderHistoryItem 一致）。
func classifyRunItem(item interface{}) (opens, breaks bool) {
	if _, ok := item.(string); ok {
		return false, true
	}
	m, ok := item.(map[string]interface{})
	if !ok {
		return false, false
	}
	typ, _ := m["type"].(string)
	role, _ := m["role"].(string)
	switch {
	case typ == "function_call" || typ == "custom_tool_call" || typ == "reasoning":
		return true, false
	case typ == "message" && role == "assistant":
		return true, false
	case role == "assistant" && typ == "":
		return true, false
	case typ == "function_call_output" || typ == "custom_tool_call_output":
		return false, true
	case role == "user" || role == "system" || role == "developer":
		return false, true
	default:
		return false, false
	}
}

func countRuns(input []interface{}) int {
	runs := 0
	inRun := false
	for _, item := range input {
		opens, breaks := classifyRunItem(item)
		if opens {
			if !inRun {
				runs++
				inRun = true
			}
		} else if breaks {
			inRun = false
		}
	}
	return runs
}

// tailStartByRuns 返回 input 里最后 keepRuns 段开始的下标（0-based）：
// 从该下标起的尾部正好是最后 keepRuns 段；段数 ≤ keepRuns 时返回 0
// （整个 input 都在尾部里，不用切）。切点一定落在段首，所以一对
// function_call / function_call_output（调用开段、结果断段）永远不会
// 被切散到 head 与 tail 两边。
func tailStartByRuns(input []interface{}, keepRuns int) int {
	var starts []int
	inRun := false
	for i, item := range input {
		opens, breaks := classifyRunItem(item)
		if opens {
			if !inRun {
				starts = append(starts, i)
				inRun = true
			}
		} else if breaks {
			inRun = false
		}
	}
	if len(starts) <= keepRuns {
		return 0
	}
	return starts[len(starts)-keepRuns]
}

// splitHeadIntoBlocks 把 head 按段切块：每块最多 maxRuns 段，块边界只落
// 在段首（新段开始处），所以一对 function_call / function_call_output
// （或 custom_tool_call / custom_tool_call_output）永远不会被切散到两
// 块里。单段极长时一块可能含很多项——上限判据是段数（100.txt 事实二），
// 项数多不触发上游轮数上限。head 里一段都没有（全是 user 消息）时整段
// head 就是一块。块的顺序与 head 一致，拼好一次就不再改（密封）。
func splitHeadIntoBlocks(head []interface{}, maxRuns int) [][]interface{} {
	if maxRuns <= 0 {
		maxRuns = mergeBlockMaxRuns
	}
	var blocks [][]interface{}
	var cur []interface{}
	curRuns := 0
	inRun := false
	for _, item := range head {
		opens, breaks := classifyRunItem(item)
		if opens && !inRun {
			if curRuns >= maxRuns && len(cur) > 0 {
				blocks = append(blocks, cur)
				cur = nil
				curRuns = 0
			}
			curRuns++
			inRun = true
		} else if breaks {
			inRun = false
		}
		cur = append(cur, item)
	}
	if len(cur) > 0 {
		blocks = append(blocks, cur)
	}
	return blocks
}

// 仅在 input 项数超过 mergeInputMinLen 时合并。早期历史按段转成文本块，
// 无法嵌入的附件注明原因，结构化尾部的切点按调用配对向前调整。
func (s *server) mergeHistory(payload map[string]interface{}, sessKey string) bool {
	return s.mergeHistoryMode(payload, sessKey, s.cfg.StripEncryptedOutputs)
}

// mergeForRoute 沿用各通道的合并策略，Claude 不剥离。
func (s *server) mergeForRoute(payload map[string]interface{}, sessKey string, route upstreamRoute) bool {
	return route.turnLimited() && s.mergeHistoryMode(routePayload(payload, route), sessKey, s.cfg.StripEncryptedOutputs && !route.claude)
}

// safeTailStart 把切点左移到不拆散工具调用/结果对的位置：尾部每个
// function_call_output/custom_tool_call_output 的 call_id，其对应调用
// 必须也在尾部。重复左移直到闭合（v4.2 审查修复）。
func safeTailStart(input []interface{}, tailStart int) int {
	for tailStart > 0 {
		need := map[string]bool{}
		for _, item := range input[tailStart:] {
			m, ok := item.(map[string]interface{})
			if !ok {
				continue
			}
			if typ, _ := m["type"].(string); typ == "function_call_output" || typ == "custom_tool_call_output" {
				if cid, _ := m["call_id"].(string); cid != "" {
					need[cid] = true
				}
			}
		}
		if len(need) == 0 {
			return tailStart
		}
		moved := tailStart
		for i := tailStart - 1; i >= 0; i-- {
			m, ok := input[i].(map[string]interface{})
			if !ok {
				continue
			}
			if typ, _ := m["type"].(string); typ == "function_call" || typ == "custom_tool_call" {
				if cid, _ := m["call_id"].(string); need[cid] {
					moved = i
				}
			}
		}
		if moved == tailStart {
			return tailStart
		}
		tailStart = moved
	}
	return tailStart
}

func (s *server) mergeHistoryMode(payload map[string]interface{}, sessKey string, strip bool) bool {
	input, ok := payload["input"].([]interface{})
	if !ok || len(input) <= mergeInputMinLen {
		return false
	}
	tailStart := tailStartByRuns(input, mergeKeepTailRuns)
	if tailStart == 0 {
		// 段数 ≤ 30：按段切不出尾部。走到这里说明是项数兜底触发的
		// 单段巨对话（>600 项、≤30 段）：改按项数留最后 40 项，
		// 保证合并确实缩小了请求；项数也不多就没什么可合的。
		if len(input) <= mergeKeepTailItemsFallback {
			return false
		}
		tailStart = len(input) - mergeKeepTailItemsFallback
	}
	// v4.2 审查修复：切点不得拆开工具调用/结果对。尾部若有结果而其
	// 调用落在 head，把切点左移到最早的那个调用处（允许尾部超目标项数）。
	tailStart = safeTailStart(input, tailStart)
	head := input[:tailStart]
	tail := input[tailStart:]
	// v4.2 审查修复：system/developer 消息不降级进 user 历史块，
	// 以原角色保留在结构化输入最前面。
	var preserved []interface{}
	restHead := head[:0:0]
	for _, item := range head {
		if m, ok := item.(map[string]interface{}); ok {
			if role, _ := m["role"].(string); role == "system" || role == "developer" {
				preserved = append(preserved, sanitizeTailItem(item, strip))
				continue
			}
		}
		restHead = append(restHead, item)
	}
	head = restHead
	blocks := splitHeadIntoBlocks(head, mergeBlockMaxRuns)
	newInput := make([]interface{}, 0, len(preserved)+len(blocks)+len(tail))
	newInput = append(newInput, preserved...)
	idx := 0
	for bi, block := range blocks {
		var sb strings.Builder
		if bi == 0 {
			sb.WriteString("[说明：以下按顺序合并早期对话。非文本附件无法嵌入历史文本，未传内容见相应标注。]\n")
		}
		fmt.Fprintf(&sb, "[历史块 %d]\n", bi+1)
		for _, item := range block {
			idx++
			renderHistoryItem(item, idx, &sb, strip)
		}
		newInput = append(newInput, map[string]interface{}{
			"type": "message", "role": "user",
			"content": []interface{}{map[string]interface{}{"type": "input_text", "text": sb.String()}},
		})
	}
	for _, item := range tail {
		newInput = append(newInput, sanitizeTailItem(item, strip))
	}
	payload["input"] = newInput
	logf("合并：head %d 项（%d 段）切成 %d 个历史块（每块 ≤ %d 段），尾部 %d 项（%d 段），合计 %d 项：会话 %s",
		len(head), countRuns(head), len(blocks), mergeBlockMaxRuns, len(tail), countRuns(tail), len(newInput), sessKey)
	logMergedPayloadSize(payload, sessKey)
	logRemainingOpaque(payload, sessKey, len(blocks))
	return true
}

// proactiveMerge 提前合并（主动防中途掐断，2026-11-26；2026-11-27 改 A+B）：
// 每次调上游之前先数 input 的 assistant 段数（run）与项数，任一超过阈值
// 就先合并再发，不等上游报 100 轮上限。只对数组 input 生效；字符串 input
// 跳过，事后合并重试留着当备用。
// 阈值依据（100.txt 事实二：上游 100 轮上限数的是连续 assistant 段，
// 不是项数）：proactive_merge_runs 默认 90 段（留 10 段余量）；
// proactive_merge_items 默认 600 项只是 token 窗口兜底（防单段巨对话
// 无限长）。旧的 180 项触发已废弃：它既会误触发（990 项/99 段的对话
// 本来不用合，白烧 token 与缓存），又会漏触发（100 项/100 段已撞上限
// 却不合）。合并后段数 ≤ 30，远低于阈值，不会反复触发。
// 任一阈值 ≤ 0 表示关掉该触发；两个都 ≤ 0 = 关掉提前合并（只留事后合并重试）。
func (s *server) proactiveMerge(payload map[string]interface{}, sessKey string) {
	s.proactiveMergeMode(payload, sessKey, s.cfg.StripEncryptedOutputs)
}

// proactiveMergeRoute：v4.1 起 Claude 通道也做提前合并（它同样有轮数
// 上限，2026-12-01 实测），只是不剥离。
func (s *server) proactiveMergeRoute(payload map[string]interface{}, sessKey string, route upstreamRoute) {
	if route.providers != nil {
		return // provider 的副本在选定候选后处理，防止污染无轮数限制候选。
	}
	s.proactiveMergeMode(payload, sessKey, s.cfg.StripEncryptedOutputs && !route.claude)
}

func (s *server) proactiveMergeMode(payload map[string]interface{}, sessKey string, strip bool) {
	input, ok := payload["input"].([]interface{})
	if !ok {
		return
	}
	runs := countRuns(input)
	runsThreshold := s.cfg.ProactiveMergeRuns
	itemsThreshold := s.cfg.ProactiveMergeItems
	triggerRuns := runsThreshold > 0 && runs > runsThreshold
	triggerItems := itemsThreshold > 0 && len(input) > itemsThreshold
	if !triggerRuns && !triggerItems {
		return
	}
	before := len(input)
	if s.mergeHistoryMode(payload, sessKey, strip) {
		after, _ := payload["input"].([]interface{})
		logf("提前合并：input %d 项（%d 段）超过阈值（段数 %d / 项数 %d），已合并为 %d 项（%d 段）再发上游：会话 %s", before, runs, runsThreshold, itemsThreshold, len(after), countRuns(after), sessKey)
	}
}

// renderHistoryItem 与结构化尾部共用清理规则，再按原顺序写入历史文本。
func renderHistoryItem(item interface{}, idx int, sb *strings.Builder, strip bool) {
	item = sanitizeTailItem(item, strip)
	if s, ok := item.(string); ok {
		fmt.Fprintf(sb, "\n[早轮 %d · 用户]\n%s\n", idx, s)
		return
	}
	m, ok := item.(map[string]interface{})
	if !ok {
		b, _ := marshalJSONNoEscape(item)
		fmt.Fprintf(sb, "\n[早轮 %d · 其他]\n%s\n", idx, string(b))
		return
	}
	typ, _ := m["type"].(string)
	switch typ {
	case "message":
		role, _ := m["role"].(string)
		if role == "" {
			role = "user"
		}
		label, ok := map[string]string{"user": "用户", "assistant": "助手", "system": "系统", "developer": "开发者"}[role]
		if !ok {
			label = role
		}
		fmt.Fprintf(sb, "\n[早轮 %d · %s]\n", idx, label)
		writeHistoryContent(m["content"], sb)
	case "function_call":
		name, _ := m["name"].(string)
		cid, _ := m["call_id"].(string)
		fmt.Fprintf(sb, "\n[早轮 %d · 工具调用：%s（call_id=%s）]\n", idx, name, cid)
		if args := m["arguments"]; args != nil {
			writeHistoryContent(args, sb)
		}
	case "custom_tool_call":
		name, _ := m["name"].(string)
		cid, _ := m["call_id"].(string)
		fmt.Fprintf(sb, "\n[早轮 %d · 工具调用：%s（call_id=%s）]\n", idx, name, cid)
		input := m["input"]
		if input == nil || input == "" {
			input = m["arguments"]
		}
		if input != nil {
			writeHistoryContent(input, sb)
		}
	case "function_call_output", "custom_tool_call_output":
		cid, _ := m["call_id"].(string)
		fmt.Fprintf(sb, "\n[早轮 %d · 工具结果（call_id=%s）]\n", idx, cid)
		writeHistoryContent(m["output"], sb)
		for _, field := range []string{"status", "exit_code", "is_error", "error"} {
			if value, ok := m[field]; ok {
				fmt.Fprintf(sb, "%s=", field)
				writeHistoryContent(value, sb)
			}
		}
	case "agent_message":
		fmt.Fprintf(sb, "\n[早轮 %d · 子代理消息]\n", idx)
		writeHistoryContent(m["content"], sb)
	case "reasoning":
		fmt.Fprintf(sb, "\n[早轮 %d · 推理摘要]\n", idx)
		if summary := m["summary"]; summary != nil {
			writeHistoryContent(summary, sb)
		}
		if content := m["content"]; content != nil {
			writeHistoryContent(content, sb)
		}
	default:
		b, _ := marshalJSONNoEscape(m)
		fmt.Fprintf(sb, "\n[早轮 %d · %s]\n%s\n", idx, typ, string(b))
	}
}

// 历史块只能包含文本。保留字符串和 JSON 数据，对无法嵌入的附件说明类型与原因。
func writeHistoryContent(content interface{}, sb *strings.Builder) {
	switch c := content.(type) {
	case string:
		sb.WriteString(c)
		sb.WriteByte('\n')
	case []interface{}:
		// 业务 JSON 数组整体序列化，避免把对象的 text 字段误当成所有内容。
		blocks := false
		for _, part := range c {
			m, _ := part.(map[string]interface{})
			if m["type"] != nil {
				blocks = true
				break
			}
		}
		if !blocks {
			b, _ := marshalJSONNoEscape(c)
			sb.Write(b)
			sb.WriteByte('\n')
			return
		}
		for _, part := range c {
			m, _ := part.(map[string]interface{})
			typ, _ := m["type"].(string)
			switch typ {
			case "text", "input_text", "output_text", "summary_text":
				if text, ok := m["text"].(string); ok {
					sb.WriteString(text)
					sb.WriteByte('\n')
					continue
				}
			case "input_image", "image", "image_url", "input_file", "file", "binary", "input_audio", "audio", "video":
				fmt.Fprintf(sb, "[非文本块 %s 未传送：合并历史仅支持文本]\n", typ)
				continue
			}
			b, _ := marshalJSONNoEscape(part)
			sb.Write(b)
			sb.WriteByte('\n')
		}
	default:
		b, _ := marshalJSONNoEscape(content)
		sb.Write(b)
		sb.WriteByte('\n')
	}
}

// ---------- 上游调用 ----------

func (s *server) setUpstreamHeaders(h http.Header, route upstreamRoute, extraHeaders map[string]string, windowID string) {
	h.Set("Content-Type", "application/json")
	if route.api == apiCompact {
		h.Set("Accept", "application/json")
	} else {
		h.Set("Accept", "text/event-stream")
	}
	if route.group == nil && !route.turnLimited() {
		return
	}
	if route.group == nil && s.cfg.HeaderReplacement {
		for k, v := range s.cfg.FingerprintHeaders {
			h.Set(k, v)
		}
		for k, v := range extraHeaders {
			if h.Get(k) == "" {
				h.Set(k, v)
			}
		}
		if route.claude {
			h.Del("originator")
			h.Del("OpenAI-Beta")
			h.Del("version")
			for k, v := range s.cfg.ClaudeHeaders {
				h.Set(k, v)
			}
		}
	} else {
		// 客户端未提供 User-Agent 时，避免 net/http 补上默认值。
		h.Set("User-Agent", "")
		for name, values := range route.clientHeaders {
			h[name] = values
		}
	}
	if route.windowed() {
		h.Set("X-Session-Id", windowID)
		h.Set("X-Client-Request-Id", windowID)
	}
}

// 2xx 的正文由调用方读取并关闭。其他状态在候选切换前读出错误并关闭。
type upstreamReply struct {
	status  int
	header  http.Header
	body    io.ReadCloser
	errBody string
}

func (s *server) doUpstream(req *http.Request) (*http.Response, error) {
	// 重定向也是上游返回的非 2xx，不能让 net/http 自动改成新的请求。
	client := *s.httpClient
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	return client.Do(req)
}

func successfulStatus(status int) bool {
	return status >= 200 && status < 300
}

func upstreamURL(base, style string, route upstreamRoute) string {
	if route.api == apiCompact {
		return providerURL(base, "responses") + "/compact"
	}
	return providerURL(base, style)
}

// 生成请求沿用 1 MiB 的错误诊断上限。compact 的响应是直接转发的 JSON，
// 无论成功或失败都要完整读取，避免截断错误对象。
func readUpstreamFailure(resp *http.Response, compact bool) (upstreamReply, error) {
	defer resp.Body.Close()
	var reader io.Reader = resp.Body
	if !compact {
		reader = io.LimitReader(reader, 1<<20)
	}
	body, err := io.ReadAll(reader)
	return upstreamReply{status: resp.StatusCode, header: resp.Header, errBody: string(body)}, err
}

// compact 只复用路由、窗口头和密钥池，不改写历史或生成参数。
func (s *server) callUpstreamOnceWithWindow(ctx context.Context, payload map[string]interface{}, extraHeaders map[string]string, windowID, clientPck string, route upstreamRoute) (upstreamReply, error) {
	if route.disabled {
		return upstreamReply{status: 503, errBody: "模型已停用"}, nil
	}
	if route.providers != nil {
		return s.callProvider(ctx, payload, route)
	}
	if route.api != apiCompact {
		if route.claude {
			delete(payload, "prompt_cache_key")
		} else if s.cfg.PreserveClientPck && clientPck != "" {
			payload["prompt_cache_key"] = clientPck
		} else {
			payload["prompt_cache_key"] = windowID
		}
		delete(payload, "conversation_id")
		delete(payload, "previous_response_id")
	}
	body, err := marshalJSONNoEscape(payload)
	if err != nil {
		return upstreamReply{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, upstreamURL(s.cfg.Upstream, "responses", route), bytes.NewReader(body))
	if err != nil {
		return upstreamReply{}, err
	}
	s.setUpstreamHeaders(req.Header, route, extraHeaders, windowID)
	pool, channel := s.apiKeys, "GPT"
	if route.claude {
		pool, channel = s.claudeKeys, "Claude"
	}
	if pool.size() == 0 {
		return upstreamReply{status: http.StatusServiceUnavailable, errBody: channel + " 密钥池为空"}, nil
	}
	choice := route.keys
	if choice == nil {
		choice = &keySelection{index: -1}
	}
	if choice.failed == nil {
		choice.failed = make([]bool, pool.size())
	}
	if choice.failureCount == pool.size() {
		return upstreamReply{status: choice.lastStatus, errBody: choice.lastBody}, nil
	}
	if choice.index < 0 {
		choice.index = pool.next(choice.failed)
	}
	for {
		if err := ctx.Err(); err != nil {
			return upstreamReply{}, err
		}
		// 同一个窗口/请求体/客户端身份头，只替换 Authorization；重建 body 防止重发空请求。
		attemptReq := req.Clone(ctx)
		attemptReq.Body = io.NopCloser(bytes.NewReader(body))
		attemptReq.Header.Set("Authorization", "Bearer "+pool.keys[choice.index])
		resp, err := s.doUpstream(attemptReq)
		if err != nil {
			// 网络错误与密钥无关，既不冷却也不切换。
			return upstreamReply{}, err
		}
		if successfulStatus(resp.StatusCode) {
			pool.succeeded(choice.index)
			return upstreamReply{status: resp.StatusCode, header: resp.Header, body: resp.Body}, nil
		}
		failure, err := readUpstreamFailure(resp, route.api == apiCompact)
		if err != nil || !httpStatusLooksKeyFailure(resp.StatusCode, failure.errBody) {
			return failure, err
		}
		pool.failed(choice.index)
		choice.failed[choice.index] = true
		choice.failureCount++
		if choice.failureCount == pool.size() {
			choice.lastStatus, choice.lastBody = resp.StatusCode, failure.errBody
			return failure, nil
		}
		choice.index = pool.next(choice.failed)
		logf("密钥失败切换：通道 %s，试第 %d 把/共 %d 把，上一把状态码 %d",
			channel, choice.failureCount+1, pool.size(), resp.StatusCode)
	}
}

// 兼容 https://host 与 https://host/v1（以及带路径前缀的部署）。
func providerURL(base, style string) string {
	base = strings.TrimRight(base, "/")
	if !strings.HasSuffix(base, "/v1") {
		base += "/v1"
	}
	if style == "chat" {
		return base + "/chat/completions"
	}
	return base + "/responses"
}

func (s *server) callProvider(ctx context.Context, payload map[string]interface{}, route upstreamRoute) (upstreamReply, error) {
	choice := route.providers
	if choice.index < 0 {
		return upstreamReply{status: http.StatusServiceUnavailable, errBody: "provider 密钥池为空"}, nil
	}
	for {
		release, err := choice.reserve(ctx)
		if err != nil {
			return upstreamReply{}, err
		}
		if release == nil {
			return upstreamReply{status: 503, errBody: "站点已停用或冷却，请重试"}, nil
		}
		reply, retry, err := s.tryProvider(ctx, payload, route)
		if reply.body != nil {
			reply.body = &releaseOnCloseReadCloser{ReadCloser: reply.body, release: release}
		} else {
			release()
		}
		if !retry {
			if reply.body != nil {
				logf("Provider %s，模型 %s，状态码 %d", route.provider().cfg.Name, route.model, reply.status)
			}
			return reply, err
		}
	}
}

func (s *server) tryProvider(ctx context.Context, payload map[string]interface{}, route upstreamRoute) (upstreamReply, bool, error) {
	choice := route.providers
	candidate := choice.pool.candidates[choice.index]
	p := candidate.provider
	prepared := choice.payloads[p]
	if prepared == nil {
		// JSON 深拷贝：合并/剥离永远只改当前 provider，不能污染后续候选。
		data, err := marshalJSONNoEscape(payload)
		if err != nil {
			return upstreamReply{}, false, err
		}
		prepared, err = decodePayload(data)
		if err != nil {
			return upstreamReply{}, false, err
		}
		if route.api != apiCompact && p.cfg.TurnLimit {
			if s.cfg.StripEncryptedOutputs {
				stripInputToolOutputsEncrypted(prepared)
			}
			s.proactiveMergeMode(prepared, choice.sessionKey, s.cfg.StripEncryptedOutputs)
		}
		choice.payloads[p] = prepared
	}
	model := route.model
	if route.upstreamModel != "" {
		model = route.upstreamModel
	}
	if p.cfg.UpstreamModel != "" {
		model = p.cfg.UpstreamModel
	}
	prepared["model"] = model
	if route.reasoningEffort != "" && route.api != apiCompact {
		if p.cfg.APIStyle == "chat" {
			prepared["reasoning_effort"] = route.reasoningEffort
		} else {
			if reasoning, ok := prepared["reasoning"].(map[string]interface{}); ok {
				reasoning["effort"] = route.reasoningEffort
			} else {
				prepared["reasoning"] = map[string]interface{}{"effort": route.reasoningEffort}
			}
		}
	}
	if route.api != apiCompact {
		prepared["stream"] = true
		delete(prepared, "conversation_id")
		delete(prepared, "previous_response_id")
	}
	windowID := ""
	if p.cfg.TurnLimit {
		windowID = choice.windows[p]
		if windowID == "" {
			windowID, _, _ = s.getWindow("provider:"+p.cfg.Name+":"+choice.sessionKey, choice.source, "")
			choice.windows[p] = windowID
		}
		choice.windowID, choice.windowProvider = windowID, p
	}
	if route.api != apiCompact {
		clientPck, _ := payload["prompt_cache_key"].(string)
		if !p.cfg.TurnLimit {
			delete(prepared, "prompt_cache_key")
		} else if !s.cfg.PreserveClientPck || clientPck == "" {
			prepared["prompt_cache_key"] = windowID
		}
	}
	outgoing := prepared
	chat := p.cfg.APIStyle == "chat" && route.api != apiCompact
	if chat {
		var err error
		outgoing, err = buildUpstreamChatPayload(prepared)
		if err != nil {
			return upstreamReply{}, false, err
		}
		if p.cfg.TurnLimit {
			outgoing["prompt_cache_key"] = prepared["prompt_cache_key"]
		}
		if choice.omitUsage[p] {
			delete(outgoing, "stream_options")
		}
	}
	data, err := marshalJSONNoEscape(outgoing)
	if err != nil {
		return upstreamReply{}, false, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, upstreamURL(p.cfg.Upstream, p.cfg.APIStyle, route), bytes.NewReader(data))
	if err != nil {
		return upstreamReply{}, false, fmt.Errorf("provider 请求地址无效")
	}
	s.setUpstreamHeaders(req.Header, route, nil, windowID)
	for k, v := range p.cfg.Headers {
		if route.group != nil && clientHeaderNames[strings.ToLower(k)] {
			continue
		}
		req.Header.Set(k, v)
	}
	req.Header.Set("Authorization", "Bearer "+p.keys.keys[candidate.key])
	resp, err := s.providerRequest(req, time.Duration(p.cfg.HeaderTimeoutSeconds)*time.Second)
	if err != nil {
		if ctx.Err() == nil && choice.failover(0, route.api == apiCompact, "") {
			return upstreamReply{}, true, nil
		}
		return upstreamReply{}, false, err
	}
	if successfulStatus(resp.StatusCode) {
		// A concurrent failure may have cooled this key since admission.
		// Never clear that cooldown when an older request receives headers.
		if chat {
			custom := map[string]bool{}
			if tools, ok := prepared["tools"].([]interface{}); ok {
				for _, tool := range tools {
					if m, ok := tool.(map[string]interface{}); ok && m["type"] == "custom" {
						name, _ := m["name"].(string)
						custom[name] = true
					}
				}
			}
			resp.Body = translateChatStream(ctx, resp.Body, route.model, custom)
		}
		return upstreamReply{status: resp.StatusCode, header: resp.Header, body: resp.Body}, false, nil
	}
	failure, err := readUpstreamFailure(resp, route.api == apiCompact)
	if secret := p.keys.keys[candidate.key]; len(secret) >= 12 && strings.Contains(failure.errBody, secret) {
		failure.errBody = strings.ReplaceAll(failure.errBody, secret, "[redacted]")
	}
	if err == nil && chat && !choice.omitUsage[p] && streamOptionsUnsupported(resp.StatusCode, failure.errBody) {
		choice.omitUsage[p] = true
		return upstreamReply{}, true, nil
	}
	if providerShouldRetry(p.cfg.RetryStatuses, resp.StatusCode, failure.errBody) && ctx.Err() == nil && choice.failover(resp.StatusCode, route.api == apiCompact, failure.errBody) {
		return upstreamReply{}, true, nil
	}
	return failure, false, err
}

func streamOptionsUnsupported(status int, body string) bool {
	if status != http.StatusBadRequest && status != http.StatusUnprocessableEntity {
		return false
	}
	if httpStatusLooksKeyFailure(status, body) || textLooksSessionFull(body) || textLooksTurnLimit(body) || textLooksEncryptedContent(body) {
		return false
	}
	low := strings.ToLower(body)
	if !strings.Contains(low, "stream_options") {
		return false
	}
	for _, word := range []string{"unsupported", "not supported", "unknown", "unrecognized", "not permitted", "extra inputs", "不支持", "未知参数"} {
		if strings.Contains(low, word) {
			return true
		}
	}
	return false
}

// ---------- responses -> chat 上游请求 ----------

func chatContent(content interface{}) (interface{}, error) {
	if text, ok := content.(string); ok {
		return text, nil
	}
	parts, ok := content.([]interface{})
	if content == nil {
		return "", nil
	}
	if !ok {
		return nil, fmt.Errorf("chat 上游不支持此消息 content 形状")
	}
	out := make([]interface{}, 0, len(parts))
	for _, part := range parts {
		m, ok := part.(map[string]interface{})
		if !ok {
			return nil, fmt.Errorf("chat 上游消息内容块必须是对象")
		}
		switch m["type"] {
		case "input_text", "output_text", "text", nil:
			out = append(out, map[string]interface{}{"type": "text", "text": m["text"]})
		case "input_image":
			image := map[string]interface{}{"url": m["image_url"]}
			if detail, ok := m["detail"]; ok {
				image["detail"] = detail
			}
			out = append(out, map[string]interface{}{"type": "image_url", "image_url": image})
		case "image_url":
			out = append(out, m)
		default:
			return nil, fmt.Errorf("chat 上游不支持此消息内容块类型")
		}
	}
	return out, nil
}

func buildUpstreamChatPayload(payload map[string]interface{}) (map[string]interface{}, error) {
	messages := []interface{}{}
	if instructions, _ := payload["instructions"].(string); instructions != "" {
		messages = append(messages, map[string]interface{}{"role": "system", "content": instructions})
	}
	var input []interface{}
	switch v := payload["input"].(type) {
	case string:
		input = []interface{}{map[string]interface{}{"role": "user", "content": v}}
	case []interface{}:
		input = v
	case nil:
	default:
		return nil, fmt.Errorf("chat 上游要求 input 为字符串或数组")
	}
	for _, item := range input {
		m, ok := item.(map[string]interface{})
		if !ok {
			return nil, fmt.Errorf("chat 上游 input 项必须是对象")
		}
		switch m["type"] {
		case "function_call", "custom_tool_call":
			var assistant map[string]interface{}
			if len(messages) > 0 {
				last := messages[len(messages)-1].(map[string]interface{})
				if last["role"] == "assistant" {
					assistant = last
				}
			}
			if assistant == nil {
				assistant = map[string]interface{}{"role": "assistant", "content": nil}
				messages = append(messages, assistant)
			}
			calls, _ := assistant["tool_calls"].([]interface{})
			arguments := m["arguments"]
			if m["type"] == "custom_tool_call" {
				data, err := marshalJSONNoEscape(map[string]interface{}{"input": m["input"]})
				if err != nil {
					return nil, err
				}
				arguments = strings.TrimSpace(string(data))
			}
			assistant["tool_calls"] = append(calls, map[string]interface{}{"id": m["call_id"], "type": "function", "function": map[string]interface{}{"name": m["name"], "arguments": arguments}})
		case "function_call_output", "custom_tool_call_output":
			output := m["output"]
			if _, ok := output.(string); !ok {
				data, err := marshalJSONNoEscape(output)
				if err != nil {
					return nil, err
				}
				output = strings.TrimSuffix(string(data), "\n")
			}
			messages = append(messages, map[string]interface{}{"role": "tool", "tool_call_id": m["call_id"], "content": output})
		case "reasoning":
			// responses 专有的密封 reasoning 没有 chat 协议对应项，不改写工具结果。
		case "message", nil, "":
			content, err := chatContent(m["content"])
			if err != nil {
				return nil, err
			}
			role, _ := m["role"].(string)
			if role == "" {
				role = "user"
			}
			msg := map[string]interface{}{"role": role, "content": content}
			if v, ok := m["reasoning_content"]; ok {
				msg["reasoning_content"] = v
			}
			messages = append(messages, msg)
		default:
			return nil, fmt.Errorf("chat 上游不支持此 input 项类型")
		}
	}
	out := map[string]interface{}{"model": payload["model"], "messages": messages, "stream": true, "stream_options": map[string]interface{}{"include_usage": true}}
	if tools, ok := payload["tools"].([]interface{}); ok {
		converted := []interface{}{}
		for _, tool := range tools {
			m, ok := tool.(map[string]interface{})
			if !ok || (m["type"] != "function" && m["type"] != "custom") {
				return nil, fmt.Errorf("chat 上游仅支持 function/custom tools")
			}
			fn := map[string]interface{}{}
			for _, key := range []string{"name", "description", "parameters", "strict"} {
				if v, ok := m[key]; ok {
					fn[key] = v
				}
			}
			if m["type"] == "custom" {
				fn["parameters"] = map[string]interface{}{"type": "object", "properties": map[string]interface{}{"input": map[string]interface{}{"type": "string"}}, "required": []interface{}{"input"}, "additionalProperties": false}
			}
			converted = append(converted, map[string]interface{}{"type": "function", "function": fn})
		}
		out["tools"] = converted
	}
	if choice, ok := payload["tool_choice"]; ok {
		if m, ok := choice.(map[string]interface{}); ok && (m["type"] == "function" || m["type"] == "custom") {
			choice = map[string]interface{}{"type": "function", "function": map[string]interface{}{"name": m["name"]}}
		}
		out["tool_choice"] = choice
	}
	for _, key := range []string{"temperature", "top_p", "parallel_tool_calls", "stop", "seed", "presence_penalty", "frequency_penalty", "reasoning_effort"} {
		if v, ok := payload[key]; ok {
			out[key] = v
		}
	}
	if v, ok := payload["max_output_tokens"]; ok {
		out["max_tokens"] = v
	}
	return out, nil
}

// ---------- chat SSE -> 内部 responses SSE ----------

type chatToolDelta struct {
	index     int
	id, name  string
	arguments []string
}

// 同步 Read 适配器：复用既有泵的超时/心跳/取消，Close 直接打断上游读取，
// 不新增后台协程。工具元数据可能任意分片，在 finish 时以完整元数据重放参数 delta。
type chatStream struct {
	body                      io.ReadCloser
	scanner                   *bufio.Scanner
	ctx                       context.Context
	model, id                 string
	created                   int64
	event                     bytes.Buffer
	pending                   []byte
	started, ended, toolsDone bool
	finish                    string
	text                      strings.Builder
	messageIndex              int
	nextIndex                 int
	tools                     map[int]*chatToolDelta
	toolOrder                 []int
	output                    map[int]interface{}
	usage                     map[string]interface{}
	sequence                  int
	customTools               map[string]bool
}

func translateChatStream(ctx context.Context, body io.ReadCloser, model string, custom ...map[string]bool) io.ReadCloser {
	scanner := bufio.NewScanner(body)
	scanner.Buffer(make([]byte, 4096), 16<<20)
	s := &chatStream{body: body, scanner: scanner, ctx: ctx, model: model, id: newRespID(), created: time.Now().Unix(),
		messageIndex: -1, tools: map[int]*chatToolDelta{}, output: map[int]interface{}{}}
	if len(custom) > 0 {
		s.customTools = custom[0]
	}
	return s
}

func (s *chatStream) Close() error { return s.body.Close() }

func (s *chatStream) emit(typ string, fields map[string]interface{}) {
	fields["type"], fields["sequence_number"] = typ, s.sequence
	s.sequence++
	data, _ := marshalJSONNoEscape(fields)
	s.pending = append(s.pending, []byte("event: "+typ+"\ndata: ")...)
	s.pending = append(s.pending, bytes.TrimSpace(data)...)
	s.pending = append(s.pending, '\n', '\n')
}

func (s *chatStream) response(status string) map[string]interface{} {
	output := []interface{}{}
	for i := 0; i < s.nextIndex; i++ {
		if item := s.output[i]; item != nil {
			output = append(output, item)
		}
	}
	return map[string]interface{}{"id": s.id, "object": "response", "created_at": s.created, "model": s.model, "status": status, "output": output, "usage": s.usage}
}

func (s *chatStream) start() {
	if !s.started {
		s.started = true
		s.emit("response.created", map[string]interface{}{"response": s.response("in_progress")})
	}
}

func (s *chatStream) finishTools() error {
	if s.toolsDone {
		return nil
	}
	s.toolsDone = true
	for _, key := range s.toolOrder {
		t := s.tools[key]
		if t.id == "" || t.name == "" {
			return fmt.Errorf("chat 上游工具调用缺少 id/name")
		}
		itemID := fmt.Sprintf("%s_tool_%d", s.id, t.index)
		args := strings.Join(t.arguments, "")
		if s.customTools[t.name] {
			var wrapper map[string]interface{}
			if err := json.Unmarshal([]byte(args), &wrapper); err != nil {
				return fmt.Errorf("chat 上游 custom tool 的 input 包装无效")
			}
			input, ok := wrapper["input"].(string)
			if !ok {
				return fmt.Errorf("chat 上游 custom tool 缺少字符串 input")
			}
			item := map[string]interface{}{"id": itemID, "type": "custom_tool_call", "call_id": t.id, "name": t.name, "input": "", "status": "in_progress"}
			s.emit("response.output_item.added", map[string]interface{}{"output_index": t.index, "item": item})
			s.emit("response.custom_tool_call_input.delta", map[string]interface{}{"output_index": t.index, "item_id": itemID, "delta": input})
			s.emit("response.custom_tool_call_input.done", map[string]interface{}{"output_index": t.index, "item_id": itemID, "input": input})
			item["input"], item["status"] = input, "completed"
			s.output[t.index] = item
			s.emit("response.output_item.done", map[string]interface{}{"output_index": t.index, "item": item})
			continue
		}
		item := map[string]interface{}{"id": itemID, "type": "function_call", "call_id": t.id, "name": t.name, "arguments": "", "status": "in_progress"}
		s.emit("response.output_item.added", map[string]interface{}{"output_index": t.index, "item": item})
		for _, delta := range t.arguments {
			s.emit("response.function_call_arguments.delta", map[string]interface{}{"output_index": t.index, "item_id": itemID, "delta": delta})
		}
		s.emit("response.function_call_arguments.done", map[string]interface{}{"output_index": t.index, "item_id": itemID, "arguments": args})
		item["arguments"], item["status"] = args, "completed"
		s.output[t.index] = item
		s.emit("response.output_item.done", map[string]interface{}{"output_index": t.index, "item": item})
	}
	return nil
}

func (s *chatStream) complete() error {
	if s.ended {
		return nil
	}
	if s.finish == "" {
		return io.ErrUnexpectedEOF
	}
	s.start()
	if err := s.finishTools(); err != nil {
		return err
	}
	if s.messageIndex >= 0 {
		id := s.id + "_message"
		part := map[string]interface{}{"type": "output_text", "text": s.text.String(), "annotations": []interface{}{}}
		s.emit("response.output_text.done", map[string]interface{}{"output_index": s.messageIndex, "content_index": 0, "item_id": id, "text": s.text.String()})
		s.emit("response.content_part.done", map[string]interface{}{"output_index": s.messageIndex, "content_index": 0, "item_id": id, "part": part})
		item := map[string]interface{}{"id": id, "type": "message", "role": "assistant", "status": "completed", "content": []interface{}{part}}
		s.output[s.messageIndex] = item
		s.emit("response.output_item.done", map[string]interface{}{"output_index": s.messageIndex, "item": item})
	}
	response := s.response("completed")
	response["finish_reason"] = s.finish
	s.emit("response.completed", map[string]interface{}{"response": response})
	s.ended = true
	return nil
}

// 两类上游共用 SSE 字段解析，event: error 也必须保留其错误正文。
func (s *chatStream) chunk() error {
	chunk, err := parseSSEEvent(s.event.Bytes())
	s.event.Reset()
	if err == io.EOF {
		return s.complete()
	}
	if err != nil || chunk == nil || chunk["type"] == "ping" {
		return err
	}
	if eventIsRealError(chunk) {
		typ, _ := chunk["type"].(string)
		if !failureEventType(typ) {
			typ = "error"
		}
		s.emit(typ, chunk)
		s.ended = true
		return nil
	}
	choices, ok := chunk["choices"].([]interface{})
	if !ok && (chunk["choices"] != nil || chunk["usage"] == nil) {
		return fmt.Errorf("chat 上游 SSE choices 无效")
	}
	if !s.started {
		if id, _ := chunk["id"].(string); id != "" {
			s.id = "resp_" + strings.TrimPrefix(id, "chatcmpl-")
		}
		if created, ok := chunk["created"].(float64); ok {
			s.created = int64(created)
		}
	}
	s.start()
	if usage, ok := chunk["usage"].(map[string]interface{}); ok {
		in, _ := usage["prompt_tokens"].(float64)
		out, _ := usage["completion_tokens"].(float64)
		total, ok := usage["total_tokens"].(float64)
		if !ok {
			total = in + out
		}
		s.usage = map[string]interface{}{"input_tokens": in, "output_tokens": out, "total_tokens": total}
		if details, ok := usage["prompt_tokens_details"]; ok {
			s.usage["input_tokens_details"] = details
		} else if cached, ok := usage["prompt_cache_hit_tokens"]; ok {
			s.usage["input_tokens_details"] = map[string]interface{}{"cached_tokens": cached}
		}
		if details, ok := usage["completion_tokens_details"]; ok {
			s.usage["output_tokens_details"] = details
		}
	}
	for _, choice := range choices {
		c, ok := choice.(map[string]interface{})
		if !ok {
			return fmt.Errorf("chat 上游 SSE choice 无效")
		}
		if c["index"] != nil && c["index"] != float64(0) {
			continue // 内部 responses 只支持一个候选输出。
		}
		if eventIsRealError(c) {
			s.emit("error", c)
			s.ended = true
			return nil
		}
		delta, ok := c["delta"].(map[string]interface{})
		if !ok && (c["delta"] != nil || c["finish_reason"] == nil) {
			return fmt.Errorf("chat 上游 SSE delta 无效")
		}
		text, ok := delta["content"].(string)
		if !ok && delta["content"] != nil {
			return fmt.Errorf("chat 上游 SSE content 无效")
		}
		if text != "" {
			if s.messageIndex < 0 {
				s.messageIndex = s.nextIndex
				s.nextIndex++
				item := map[string]interface{}{"id": s.id + "_message", "type": "message", "role": "assistant", "status": "in_progress", "content": []interface{}{}}
				s.emit("response.output_item.added", map[string]interface{}{"output_index": s.messageIndex, "item": item})
				s.emit("response.content_part.added", map[string]interface{}{"output_index": s.messageIndex, "content_index": 0, "item_id": s.id + "_message", "part": map[string]interface{}{"type": "output_text", "text": "", "annotations": []interface{}{}}})
			}
			s.text.WriteString(text)
			s.emit("response.output_text.delta", map[string]interface{}{"output_index": s.messageIndex, "content_index": 0, "item_id": s.id + "_message", "delta": text})
		}
		calls, ok := delta["tool_calls"].([]interface{})
		if !ok && delta["tool_calls"] != nil {
			return fmt.Errorf("chat 上游 SSE tool_calls 无效")
		}
		for _, call := range calls {
			m, ok := call.(map[string]interface{})
			if !ok {
				return fmt.Errorf("chat 上游 tool_calls 项无效")
			}
			index, ok := m["index"].(float64)
			if !ok || index < 0 || index != float64(int(index)) || s.toolsDone {
				return fmt.Errorf("chat 上游工具索引或顺序无效")
			}
			t := s.tools[int(index)]
			if t == nil {
				t = &chatToolDelta{index: s.nextIndex}
				s.nextIndex++
				s.tools[int(index)] = t
				s.toolOrder = append(s.toolOrder, int(index))
			}
			id, _ := m["id"].(string)
			t.id += id
			fn, _ := m["function"].(map[string]interface{})
			name, _ := fn["name"].(string)
			t.name += name
			if args, ok := fn["arguments"].(string); ok {
				t.arguments = append(t.arguments, args)
			}
		}
		if finish, _ := c["finish_reason"].(string); finish != "" {
			switch finish {
			case "length", "content_filter":
				// 不为截断的消息或工具调用生成 completed 项。
				reason := finish
				if finish == "length" {
					reason = "max_output_tokens"
				}
				response := s.response("incomplete")
				response["finish_reason"] = finish
				response["incomplete_details"] = map[string]interface{}{"reason": reason}
				s.emit("response.incomplete", map[string]interface{}{"response": response})
				s.ended = true
				return nil
			case "stop", "tool_calls", "function_call":
				s.finish = finish
			default:
				return fmt.Errorf("chat 上游 finish_reason=%s", finish)
			}
			if err := s.finishTools(); err != nil {
				return err
			}
		}
	}
	return nil
}

func (s *chatStream) Read(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	for len(s.pending) == 0 {
		if err := s.ctx.Err(); err != nil {
			return 0, err
		}
		if s.ended {
			return 0, io.EOF
		}
		if !s.scanner.Scan() {
			if err := s.scanner.Err(); err != nil {
				return 0, err
			}
			if s.event.Len() > 0 {
				if err := s.chunk(); err != nil {
					return 0, err
				}
			}
			if err := s.complete(); err != nil {
				return 0, err
			}
			continue
		}
		line := strings.TrimSuffix(s.scanner.Text(), "\r")
		if strings.HasPrefix(line, ":") {
			s.pending = append(s.pending, []byte(": upstream\n\n")...)
		} else if line != "" {
			if s.event.Len()+len(line) > 16<<20 {
				return 0, fmt.Errorf("chat 上游 SSE 单事件超过 16MiB 上限")
			}
			s.event.WriteString(line)
			s.event.WriteByte('\n')
		} else if s.event.Len() > 0 {
			if err := s.chunk(); err != nil {
				return 0, err
			}
			if len(s.pending) == 0 {
				// 仅工具/usage chunk 也算上游活动，不能被外层误判为空闲超时。
				s.pending = append(s.pending, []byte(": upstream\n\n")...)
			}
		}
	}
	n := copy(p, s.pending)
	s.pending = s.pending[n:]
	return n, nil
}

func marshalJSONNoEscape(v interface{}) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	// Encoder.Encode 会多加一个换行，去掉它。
	return bytes.TrimRight(buf.Bytes(), "\n"), nil
}

// ---------- SSE 解析 ----------

// SSE 注释和心跳没有业务数据。[DONE] 只代表流结束，不能代替成功终态。
// 有些上游只在 event 行标出错误，不能只检查 JSON 的 type。
func parseSSEEvent(raw []byte) (map[string]interface{}, error) {
	var dataLines []string
	var name string
	for _, line := range strings.Split(string(raw), "\n") {
		line = strings.TrimSuffix(line, "\r")
		switch {
		case strings.HasPrefix(line, "data:"):
			dataLines = append(dataLines, strings.TrimPrefix(line[5:], " "))
		case strings.HasPrefix(line, "event:"):
			name = strings.TrimSpace(line[6:])
		case strings.HasPrefix(line, ":"), strings.HasPrefix(line, "id:"), strings.HasPrefix(line, "retry:"), strings.TrimSpace(line) == "":
		default:
			return nil, fmt.Errorf("invalid upstream SSE field")
		}
	}
	if len(dataLines) == 0 {
		if failureEventType(name) {
			return map[string]interface{}{"type": name}, nil
		}
		if name != "" && name != "ping" {
			return nil, fmt.Errorf("missing upstream SSE data")
		}
		return nil, nil
	}
	data := strings.TrimSpace(strings.Join(dataLines, "\n"))
	if data == "[DONE]" && !failureEventType(name) {
		return nil, io.EOF
	}
	var evt map[string]interface{}
	if err := json.Unmarshal([]byte(data), &evt); err != nil || evt == nil {
		if failureEventType(name) {
			return map[string]interface{}{"type": name, "message": data}, nil
		}
		return nil, fmt.Errorf("invalid upstream SSE JSON")
	}
	if typ, _ := evt["type"].(string); failureEventType(name) || typ == "" && name != "" {
		evt["type"] = name
	}
	return evt, nil
}

func failureEventType(typ string) bool {
	switch typ {
	case "error", "response.error", "response.failed", "response.incomplete", "response.cancelled", "response.canceled":
		return true
	}
	return false
}

func eventIsRealError(evt map[string]interface{}) bool {
	typ, _ := evt["type"].(string)
	resp, _ := evt["response"].(map[string]interface{})
	if failureEventType(typ) || evt["error"] != nil || resp["error"] != nil {
		return true
	}
	for _, obj := range []map[string]interface{}{evt, resp} {
		switch obj["status"] {
		case "failed", "incomplete", "cancelled", "canceled", "error":
			return true
		}
	}
	return false
}

// 只对错误字段做关键词匹配，避免把工具描述、model output 误判为可重试报错。
func eventIsEncryptedContent(evt map[string]interface{}) bool {
	if !eventIsRealError(evt) {
		return false
	}
	b, _ := marshalJSONNoEscape(eventErrorDetail(evt))
	return textLooksEncryptedContent(string(b))
}

// eventCarriesModelContent（v3.1）：这个事件是否标志着“模型产出内容
// 已经开始”——正文 delta、工具调用参数 delta、非 reasoning 项的
// output_item.done、以及 response.completed 本身。在此之前到达的
// 事件（created / in_progress / reasoning 的 added、summary delta、
// done 等）都不算内容开始：上游的加密内容报错实测会隔着一整个
// reasoning 项才到达（sequence_number 8），流式重试的“还没发过数据”
// 判断必须以本函数为准，见 handleGeneration 的内容前暂存。
func eventCarriesModelContent(evt map[string]interface{}) bool {
	etype, _ := evt["type"].(string)
	switch etype {
	case "response.output_text.delta", "response.output_text.done",
		"response.refusal.delta", "response.refusal.done",
		"response.function_call_arguments.delta", "response.function_call_arguments.done",
		"response.custom_tool_call_input.delta", "response.custom_tool_call_input.done",
		"response.completed":
		return true
	case "response.output_item.done":
		item, _ := evt["item"].(map[string]interface{})
		itype, _ := item["type"].(string)
		return itype == "function_call" || itype == "custom_tool_call" || itype == "message"
	}
	return false
}

// ---------- SSE 事件泵 ----------

// pumpResult 是 pumpEvents 的一次返回。
type pumpResult struct {
	stoppedByCallback bool
	err               error
}

// pumpEvents 从 body 里增量读 SSE 事件，每解析出一个就调 onEvent。
// onEvent 返回 false 表示“停泵”（如遇到会话已满错误事件）。
// 无数据超过 idleTimeout：返回超时错误；
// 无事件超过 heartbeat：调 onHeartbeat（调用方往客户端写 ": ping"）。
// 读完（EOF）后还会处理残留的不完整事件块（与 Python 一致）。
// findSSESeparator 找最早的 SSE 事件分隔符，支持 LF 与 CRLF 混排
// （v4.2 审查修复：旧版只认 \n\n，CRLF 上游事件会整段丢失）。
func findSSESeparator(buf []byte) (int, int) {
	best, bestLen := -1, 0
	for _, sep := range []string{"\n\n", "\r\n\r\n", "\n\r\n", "\r\n\n"} {
		if idx := bytes.Index(buf, []byte(sep)); idx >= 0 && (best < 0 || idx < best) {
			best, bestLen = idx, len(sep)
		}
	}
	return best, bestLen
}

func pumpEvents(ctx context.Context, body io.ReadCloser, idleTimeout, heartbeat time.Duration, onEvent func(map[string]interface{}) bool, onHeartbeat func()) pumpResult {
	type item struct {
		evt  map[string]interface{}
		err  error
		done bool
	}
	ch := make(chan item, 16)
	// v4.2 审查修复：内部 done 信号，pumpEvents 任何路径返回都关闭，
	// 读协程的 send 同时监听它，不再泄漏协程；退出时关 body 打断 Read。
	done := make(chan struct{})
	defer close(done)
	defer body.Close()
	activity := make(chan struct{}, 1)
	send := func(it item) bool {
		select {
		case ch <- it:
			return true
		case <-ctx.Done():
			return false
		case <-done:
			return false
		}
	}
	go func() {
		defer close(ch)
		buf := make([]byte, 0, 4096)
		tmp := make([]byte, 1024)
		dispatch := func(raw []byte) bool {
			evt, err := parseSSEEvent(raw)
			if err != nil {
				if err != io.EOF {
					send(item{err: err})
				}
				return false
			}
			return evt == nil || send(item{evt: evt})
		}
		flush := func(final bool) bool {
			for {
				idx, sepLen := findSSESeparator(buf)
				if idx < 0 {
					return !final || len(bytes.TrimSpace(buf)) == 0 || dispatch(buf)
				}
				if !dispatch(buf[:idx]) {
					return false
				}
				buf = buf[idx+sepLen:]
			}
		}
		for {
			n, err := body.Read(tmp)
			if n > 0 {
				select {
				case activity <- struct{}{}:
				default:
				}
				buf = append(buf, tmp[:n]...)
				if len(buf) > 16<<20 {
					send(item{err: fmt.Errorf("上游 SSE 单事件超过 16MiB 上限，断开")})
					return
				}
				if !flush(false) {
					return
				}
			}
			if err != nil {
				if err != io.EOF {
					send(item{err: err})
				} else if flush(true) {
					send(item{done: true})
				}
				return
			}
		}
	}()

	var idleTimer *time.Timer
	var idleCh <-chan time.Time
	if idleTimeout > 0 {
		idleTimer = time.NewTimer(idleTimeout)
		defer idleTimer.Stop()
		idleCh = idleTimer.C
	}
	var hbTimer *time.Timer
	var hbCh <-chan time.Time
	if heartbeat > 0 {
		hbTimer = time.NewTimer(heartbeat)
		defer hbTimer.Stop()
		hbCh = hbTimer.C
	}
	resetTimers := func() {
		if idleTimer != nil {
			if !idleTimer.Stop() {
				select {
				case <-idleTimer.C:
				default:
				}
			}
			idleTimer.Reset(idleTimeout)
		}
		if hbTimer != nil {
			if !hbTimer.Stop() {
				select {
				case <-hbTimer.C:
				default:
				}
			}
			hbTimer.Reset(heartbeat)
		}
	}
	for {
		select {
		case it, ok := <-ch:
			if !ok {
				return pumpResult{err: ctx.Err()}
			}
			resetTimers()
			if it.err != nil {
				return pumpResult{err: it.err}
			}
			if it.done {
				return pumpResult{}
			}
			if it.evt != nil {
				if !onEvent(it.evt) {
					return pumpResult{stoppedByCallback: true}
				}
			}
		case <-activity:
			// 收到字节即活动，只重置空闲计时（心跳仍按无事件计）。
			if idleTimer != nil {
				if !idleTimer.Stop() {
					select {
					case <-idleTimer.C:
					default:
					}
				}
				idleTimer.Reset(idleTimeout)
			}
		case <-hbCh:
			if onHeartbeat != nil {
				onHeartbeat()
			}
			if hbTimer != nil {
				hbTimer.Reset(heartbeat)
			}
		case <-idleCh:
			return pumpResult{err: fmt.Errorf("upstream idle timeout after %s: %w", idleTimeout, context.DeadlineExceeded)}
		case <-ctx.Done():
			return pumpResult{err: ctx.Err()}
		}
	}
}

// collectEvents 一次性读完上游 SSE 正文，返回全部解析出的事件。
// 仅用于协议测试，生产请求在 handleGeneration 里检查终态。
func collectEvents(ctx context.Context, body io.ReadCloser) ([]map[string]interface{}, error) {
	var events []map[string]interface{}
	res := pumpEvents(ctx, body, 0, 0, func(evt map[string]interface{}) bool {
		events = append(events, evt)
		return true
	}, nil)
	if res.err != nil {
		return events, res.err
	}
	return events, nil
}

// ---------- 通用响应 ----------

func (s *server) sendJSON(w http.ResponseWriter, code int, obj interface{}) {
	data, err := marshalJSONNoEscape(obj)
	if err != nil {
		data = []byte(`{"error":{"message":"internal json error"}}`)
		code = http.StatusInternalServerError
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Content-Length", strconv.Itoa(len(data)))
	w.WriteHeader(code)
	_, _ = w.Write(data)
}

func errorEnvelope(msg string) map[string]interface{} {
	return map[string]interface{}{"error": map[string]interface{}{"message": msg}}
}

func sendSSEHeaders(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "close")
	w.WriteHeader(http.StatusOK)
}

func writeSSEData(w http.ResponseWriter, data []byte) {
	_, _ = w.Write(data)
	if f, ok := w.(http.Flusher); ok {
		f.Flush()
	}
}

func newRespID() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return fmt.Sprintf("chatcmpl-%032x", time.Now().UnixNano())
	}
	return "chatcmpl-" + hex.EncodeToString(b[:])
}

func boolField(m map[string]interface{}, key string, def bool) bool {
	if v, ok := m[key].(bool); ok {
		return v
	}
	return def
}

func textOf(content interface{}) string {
	switch c := content.(type) {
	case string:
		return c
	case []interface{}:
		var sb strings.Builder
		for _, p := range c {
			if pm, ok := p.(map[string]interface{}); ok {
				if t, ok := pm["text"].(string); ok {
					sb.WriteString(t)
				}
			}
		}
		return sb.String()
	default:
		return ""
	}
}

// Chat 和 Messages 的工具结果可以是多块内容。只转换协议字段，
// 不用 textOf 拼接各块，否则图片、空块和结构化结果会消失。
func toolResultItem(m map[string]interface{}, id interface{}) map[string]interface{} {
	output := m["content"]
	if blocks, ok := output.([]interface{}); ok {
		parts := make([]interface{}, len(blocks))
		for i, part := range blocks {
			parts[i] = part
			b, _ := part.(map[string]interface{})
			switch b["type"] {
			case "text":
				cp := copyItemMap(b)
				cp["type"] = "input_text"
				parts[i] = cp
			case "image_url", "image":
				source, _ := b["source"].(map[string]interface{})
				if b["type"] == "image_url" {
					source, _ = b["image_url"].(map[string]interface{})
				}
				url, _ := source["url"].(string)
				if data, ok := source["data"].(string); ok {
					mt, _ := source["media_type"].(string)
					url = "data:" + mt + ";base64," + data
				}
				if url != "" {
					img := copyItemMap(b)
					delete(img, "source")
					img["type"], img["image_url"] = "input_image", url
					if detail, ok := source["detail"]; ok {
						img["detail"] = detail
					}
					parts[i] = img
				}
			}
		}
		output = parts
	}
	item := map[string]interface{}{"type": "function_call_output", "call_id": id, "output": output}
	if encrypted, ok := m["encrypted_content"]; ok {
		item["encrypted_content"] = encrypted
	}
	return item
}

// ---------- 翻译：chat -> responses payload ----------

func buildChatPayload(chat map[string]interface{}, model string) map[string]interface{} {
	messages, _ := chat["messages"].([]interface{})
	var instructionsParts []string
	var convo []map[string]interface{}
	for _, m := range messages {
		mm, ok := m.(map[string]interface{})
		if !ok {
			continue
		}
		role, _ := mm["role"].(string)
		if role == "" {
			role = "user"
		}
		text := textOf(mm["content"])
		if role == "system" || role == "developer" {
			instructionsParts = append(instructionsParts, text)
			continue
		}
		// v4.2 审查修复：tool 结果与 assistant tool_calls 正确翻译，
		// image_url 转 input_image，不再静默丢失。
		if role == "tool" || role == "function" {
			cid, _ := mm["tool_call_id"].(string)
			convo = append(convo, toolResultItem(mm, cid))
			continue
		}
		ctype := "input_text"
		if role == "assistant" {
			ctype = "output_text"
		}
		content := []interface{}{}
		if parts, ok := mm["content"].([]interface{}); ok {
			for _, p := range parts {
				pm, ok := p.(map[string]interface{})
				if !ok {
					continue
				}
				switch pm["type"] {
				case "image_url":
					if iu, ok := pm["image_url"].(map[string]interface{}); ok {
						if u, ok := iu["url"].(string); ok && u != "" {
							content = append(content, map[string]interface{}{"type": "input_image", "image_url": u})
						}
					}
				default:
					if t, ok := pm["text"].(string); ok && t != "" {
						content = append(content, map[string]interface{}{"type": ctype, "text": t})
					}
				}
			}
		}
		if len(content) == 0 && text != "" {
			content = append(content, map[string]interface{}{"type": ctype, "text": text})
		}
		toolCalls, _ := mm["tool_calls"].([]interface{})
		if len(content) > 0 || len(toolCalls) == 0 {
			if len(content) == 0 {
				content = append(content, map[string]interface{}{"type": ctype, "text": ""})
			}
			convo = append(convo, map[string]interface{}{
				"type": "message", "role": role, "content": content,
			})
		}
		for _, tc := range toolCalls {
			tcm, ok := tc.(map[string]interface{})
			if !ok {
				continue
			}
			fn, _ := tcm["function"].(map[string]interface{})
			name, _ := fn["name"].(string)
			args, _ := fn["arguments"].(string)
			cid, _ := tcm["id"].(string)
			convo = append(convo, map[string]interface{}{
				"type": "function_call", "call_id": cid, "name": name, "arguments": args,
			})
		}
	}
	instructions := strings.Join(instructionsParts, "\n\n")
	if instructions == "" {
		instructions = "You are a helpful assistant."
	}
	input := make([]interface{}, 0, len(convo))
	for _, c := range convo {
		input = append(input, c)
	}
	payload := map[string]interface{}{
		"model":        model,
		"instructions": instructions,
		"input":        input,
		"stream":       true,
		"store":        false,
	}
	if tools, ok := chat["tools"].([]interface{}); ok && len(tools) > 0 {
		var conv []interface{}
		for _, t := range tools {
			tm, ok := t.(map[string]interface{})
			if !ok {
				continue
			}
			if fn, ok := tm["function"].(map[string]interface{}); ok {
				nt := map[string]interface{}{"type": "function"}
				for _, k := range []string{"name", "description", "parameters", "strict"} {
					if v, ok := fn[k]; ok {
						nt[k] = v
					}
				}
				conv = append(conv, nt)
			} else {
				conv = append(conv, tm)
			}
		}
		if len(conv) > 0 {
			payload["tools"] = conv
		}
	}
	if tc, ok := chat["tool_choice"]; ok && tc != nil {
		if tcm, ok := tc.(map[string]interface{}); ok {
			if fn, ok := tcm["function"].(map[string]interface{}); ok {
				payload["tool_choice"] = map[string]interface{}{"type": "function", "name": fn["name"]}
			} else {
				payload["tool_choice"] = tc
			}
		} else {
			payload["tool_choice"] = tc
		}
	}
	for src, dst := range map[string]string{
		"temperature": "temperature", "top_p": "top_p", "max_tokens": "max_output_tokens",
	} {
		if v, ok := chat[src]; ok && v != nil {
			payload[dst] = v
		}
	}
	return payload
}

// ---------- 翻译：messages -> responses payload ----------

func buildMessagesPayload(req map[string]interface{}, model, fallback string) map[string]interface{} {
	instructions := textOf(req["system"])
	if instructions == "" {
		instructions = fallback
	}
	messages, _ := req["messages"].([]interface{})
	input := make([]interface{}, 0, len(messages))
	for _, m := range messages {
		mm, ok := m.(map[string]interface{})
		if !ok {
			continue
		}
		role, _ := mm["role"].(string)
		if role == "" {
			role = "user"
		}
		var text string
		var extra []interface{}
		switch c := mm["content"].(type) {
		case string:
			text = c
		case []interface{}:
			var sb strings.Builder
			for _, b := range c {
				bm, ok := b.(map[string]interface{})
				if !ok {
					continue
				}
				typ, _ := bm["type"].(string)
				switch typ {
				case "text", "":
					t, _ := bm["text"].(string)
					sb.WriteString(t)
				case "tool_use":
					args, _ := marshalJSONNoEscape(bm["input"])
					extra = append(extra, map[string]interface{}{
						"type": "function_call", "call_id": bm["id"],
						"name": bm["name"], "arguments": string(args),
					})
				case "tool_result":
					extra = append(extra, toolResultItem(bm, bm["tool_use_id"]))
				case "image":
					if src, ok := bm["source"].(map[string]interface{}); ok {
						if src["type"] == "url" {
							extra = append(extra, map[string]interface{}{
								"type": "message", "role": role,
								"content": []interface{}{map[string]interface{}{"type": "input_image", "image_url": src["url"]}},
							})
						} else if data, ok := src["data"].(string); ok {
							mt, _ := src["media_type"].(string)
							extra = append(extra, map[string]interface{}{
								"type": "message", "role": role,
								"content": []interface{}{map[string]interface{}{"type": "input_image", "image_url": "data:" + mt + ";base64," + data}},
							})
						}
					}
				}
			}
			text = sb.String()
		}
		if text != "" || len(extra) == 0 {
			input = append(input, map[string]interface{}{
				"type": "message", "role": role,
				"content": []interface{}{map[string]interface{}{"type": "input_text", "text": text}},
			})
		}
		input = append(input, extra...)
	}
	payload := map[string]interface{}{
		"model":        model,
		"instructions": instructions,
		"input":        input,
		"stream":       true,
		"store":        false,
	}
	if v, ok := req["max_tokens"]; ok && v != nil {
		payload["max_output_tokens"] = v
	}
	if v, ok := req["temperature"]; ok && v != nil {
		payload["temperature"] = v
	}
	if v, ok := req["top_p"]; ok && v != nil {
		payload["top_p"] = v
	}
	if tools, ok := req["tools"].([]interface{}); ok && len(tools) > 0 {
		var conv []interface{}
		for _, t := range tools {
			tm, ok := t.(map[string]interface{})
			if !ok {
				continue
			}
			conv = append(conv, map[string]interface{}{
				"type": "function", "name": tm["name"],
				"description": tm["description"], "parameters": tm["input_schema"],
			})
		}
		if len(conv) > 0 {
			payload["tools"] = conv
		}
	}
	return payload
}

// ---------- usage 映射 ----------

func mapUsageOpenAI(u map[string]interface{}) interface{} {
	if u == nil {
		return nil
	}
	in, _ := u["input_tokens"].(float64)
	out, _ := u["output_tokens"].(float64)
	total, ok := u["total_tokens"].(float64)
	if !ok {
		total = in + out
	}
	return map[string]interface{}{
		"prompt_tokens":     int(in),
		"completion_tokens": int(out),
		"total_tokens":      int(total),
	}
}

func mapUsageAnthropic(u map[string]interface{}) map[string]interface{} {
	if u == nil {
		return map[string]interface{}{"input_tokens": 0, "output_tokens": 0}
	}
	in, _ := u["input_tokens"].(float64)
	out, _ := u["output_tokens"].(float64)
	return map[string]interface{}{"input_tokens": int(in), "output_tokens": int(out)}
}

// ---------- 非流式聚合 ----------

// 调用方只在收到有效的 response.completed 后才会进入这里。
// 终态自带完整 output 时优先保留，否则用已收到的文本和工具项补全。
func collectedResponse(events []map[string]interface{}, route upstreamRoute) map[string]interface{} {
	last := events[len(events)-1]
	response, _ := last["response"].(map[string]interface{})
	usage, _ := response["usage"].(map[string]interface{})
	var text strings.Builder
	var items []interface{}
	for _, evt := range events {
		switch evt["type"] {
		case "response.output_text.delta":
			d, _ := evt["delta"].(string)
			text.WriteString(d)
		case "response.output_item.done":
			items = append(items, evt["item"])
		}
	}
	if output, _ := response["output"].([]interface{}); len(output) > 0 {
		items = output
	}
	if route.api == apiResponses {
		final := copyItemMap(response)
		final["model"], final["status"] = route.model, "completed"
		hasMessage := false
		for _, raw := range items {
			item, _ := raw.(map[string]interface{})
			hasMessage = hasMessage || item["type"] == "message"
		}
		if !hasMessage && text.Len() > 0 {
			items = append(items, map[string]interface{}{
				"type": "message", "role": "assistant", "status": "completed",
				"content": []interface{}{map[string]interface{}{"type": "output_text", "text": text.String()}},
			})
		}
		if len(items) > 0 {
			final["output"] = items
		}
		return final
	}

	var calls []interface{}
	var finalText strings.Builder
	for _, raw := range items {
		item, _ := raw.(map[string]interface{})
		switch item["type"] {
		case "message":
			finalText.WriteString(textOf(item["content"]))
		case "function_call":
			if route.api == apiChat {
				calls = append(calls, map[string]interface{}{
					"id": item["call_id"], "type": "function",
					"function": map[string]interface{}{"name": item["name"], "arguments": item["arguments"]},
				})
			} else {
				args, _ := item["arguments"].(string)
				calls = append(calls, map[string]interface{}{
					"type": "tool_use", "id": item["call_id"], "name": item["name"], "input": json.RawMessage(args),
				})
			}
		}
	}
	if text.Len() == 0 {
		text.WriteString(finalText.String())
	}
	if route.api == apiChat {
		msg := map[string]interface{}{"role": "assistant", "content": text.String()}
		finish := "stop"
		if len(calls) > 0 {
			msg["tool_calls"], finish = calls, "tool_calls"
		}
		return map[string]interface{}{
			"id": newRespID(), "object": "chat.completion", "created": time.Now().Unix(),
			"model": route.model, "usage": mapUsageOpenAI(usage),
			"choices": []interface{}{map[string]interface{}{
				"index": 0, "message": msg, "finish_reason": finish,
			}},
		}
	}
	stop := "end_turn"
	if len(calls) > 0 {
		stop = "tool_use"
	}
	if text.Len() > 0 || len(calls) == 0 {
		calls = append([]interface{}{map[string]interface{}{"type": "text", "text": text.String()}}, calls...)
	}
	return map[string]interface{}{
		"id": newRespID(), "type": "message", "role": "assistant", "content": calls,
		"model": route.model, "stop_reason": stop, "stop_sequence": nil, "usage": mapUsageAnthropic(usage),
	}
}

func findEncryptedContentEvent(events []map[string]interface{}) map[string]interface{} {
	for _, evt := range events {
		if eventIsEncryptedContent(evt) {
			return evt
		}
	}
	return nil
}

// ---------- 路由 ----------

func (cfg *config) authenticate(headers http.Header) *apiKeyGroup {
	auth, keys := headers.Values("Authorization"), headers.Values("X-Api-Key")
	if len(auth)+len(keys) != 1 {
		return nil
	}
	var key string
	if len(auth) == 1 {
		scheme, value, ok := strings.Cut(strings.TrimSpace(auth[0]), " ")
		if !ok || !strings.EqualFold(scheme, "Bearer") {
			return nil
		}
		key = strings.TrimSpace(value)
	} else {
		key = strings.TrimSpace(keys[0])
	}
	if key == "" {
		return nil
	}
	hash := sha256.Sum256([]byte(key))
	matched := -1
	for index, group := range cfg.APIKeyGroups {
		for _, expected := range group.keyHashes {
			equal := subtle.ConstantTimeCompare(hash[:], expected[:])
			matched = subtle.ConstantTimeSelect(equal, index, matched)
		}
	}
	if matched < 0 {
		return nil
	}
	return &cfg.APIKeyGroups[matched]
}

func (s *server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	path := strings.TrimRight(r.URL.Path, "/")
	var handle func(http.ResponseWriter, *http.Request, *apiKeyGroup)
	switch {
	case r.Method == http.MethodGet && path == "/v1/models":
		handle = s.handleModels
	case r.Method == http.MethodGet && r.URL.Path == "/health":
		s.handleHealth(w, r)
		return
	case r.Method == http.MethodPost && path == apiChat:
		handle = s.handleChat
	case r.Method == http.MethodPost && path == apiResponses:
		handle = s.handleResponses
	case r.Method == http.MethodPost && path == apiCompact:
		handle = s.handleCompact
	case r.Method == http.MethodPost && path == apiMessages:
		handle = s.handleMessages
	default:
		s.sendJSON(w, http.StatusNotFound, errorEnvelope("not found"))
		return
	}
	var group *apiKeyGroup
	auth := s.cfg
	if snap := s.providerRuntime.Load(); snap != nil && s.configPath != "" {
		auth = snap.auth
	}
	if len(auth.APIKeyGroups) > 0 {
		group = auth.authenticate(r.Header)
		if group == nil {
			w.Header().Set("WWW-Authenticate", "Bearer")
			s.sendJSON(w, http.StatusUnauthorized, map[string]interface{}{
				"error": map[string]interface{}{
					"message": "Missing or invalid API key", "type": "invalid_request_error",
					"param": nil, "code": "invalid_api_key",
				},
			})
			return
		}
	}
	handle(w, r, group)
}

func (s *server) handleHealth(w http.ResponseWriter, r *http.Request) {
	s.sendJSON(w, http.StatusOK, map[string]interface{}{"status": "ok"})
}

func (s *server) handleModels(w http.ResponseWriter, _ *http.Request, _ *apiKeyGroup) {
	snapshot := s.currentProviderSnapshot()
	data := make([]interface{}, 0, len(snapshot.entries)+len(snapshot.models))
	seen := map[string]bool{}
	metadata := map[string]modelEntry{}
	for _, m := range snapshot.entries {
		metadata[m.ID] = m
	}
	appendModel := func(m modelEntry, ownedBy string) {
		if m.ID == "" || m.Disabled || seen[m.ID] {
			return
		}
		if snapshot.disabled[m.ID] || (!snapshot.fallbackEnabled && snapshot.models[m.ID] == nil) || (snapshot.models[m.ID] != nil && len(snapshot.models[m.ID].candidates) == 0) {
			return
		}
		seen[m.ID] = true
		name := m.Name
		if name == "" {
			name = m.ID
		}
		item := map[string]interface{}{
			"created":      0,
			"display_name": name,
			"id":           m.ID,
			"object":       "model",
			"owned_by":     ownedBy,
			"type":         "model",
		}
		if m.Group != "" {
			item["group"] = m.Group
		}
		data = append(data, item)
	}
	for _, m := range snapshot.entries {
		owner := m.OwnedBy
		if owner == "" {
			owner = "openai"
		}
		appendModel(m, owner)
	}
	// v4：第二密钥已配置时，把 Claude 模型一并列出（与 GPT 模型同表）。
	if snapshot.fallbackEnabled && s.claudeEnabled() {
		for _, id := range s.cfg.ClaudeModels {
			if id == "" || seen[id] {
				continue
			}
			appendModel(modelEntry{ID: id, Name: id}, "anthropic")
		}
	}
	for _, p := range snapshot.providers {
		for _, id := range p.cfg.Models {
			m, ok := metadata[id]
			if !ok {
				m = modelEntry{ID: id, Name: id}
			}
			appendModel(m, "openai")
		}
	}
	s.sendJSON(w, http.StatusOK, map[string]interface{}{"data": data, "object": "list"})
}

// 保留业务 JSON 中的大整数和小数原值，拒绝尾随的第二份 JSON。
func decodePayload(raw []byte) (map[string]interface{}, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var obj map[string]interface{}
	if err := dec.Decode(&obj); err != nil || obj == nil || len(bytes.TrimSpace(raw[dec.InputOffset():])) != 0 {
		return nil, fmt.Errorf("invalid json")
	}
	return obj, nil
}

func (s *server) readJSONBody(w http.ResponseWriter, r *http.Request) (map[string]interface{}, bool) {
	raw, err := io.ReadAll(io.LimitReader(r.Body, (32<<20)+1))
	if err != nil {
		s.sendJSON(w, http.StatusBadRequest, errorEnvelope("invalid json"))
		return nil, false
	}
	if len(raw) > 32<<20 {
		s.sendJSON(w, http.StatusRequestEntityTooLarge, errorEnvelope("request body too large"))
		return nil, false
	}
	obj, err := decodePayload(raw)
	if err != nil {
		s.sendJSON(w, http.StatusBadRequest, errorEnvelope("invalid json"))
		return nil, false
	}
	return obj, true
}

// ---------- /v1/chat/completions ----------

func (s *server) handleChat(w http.ResponseWriter, r *http.Request, group *apiKeyGroup) {
	chat, ok := s.readJSONBody(w, r)
	if !ok {
		return
	}
	route := s.routeForRequest(r, chat, group)
	if !s.routeAvailable(w, route) {
		return
	}
	payload := buildChatPayload(chat, route.model)
	if route.providers != nil {
		for _, key := range []string{"parallel_tool_calls", "stop", "seed", "presence_penalty", "frequency_penalty"} {
			if v, ok := chat[key]; ok {
				payload[key] = v
			}
		}
		if v, ok := chat["max_completion_tokens"]; ok {
			payload["max_output_tokens"] = v
		}
	}
	if group == nil && route.claude {
		ins, _ := payload["instructions"].(string)
		payload["instructions"] = ensureCCIdentity(ins)
	}
	// 注意：会话键按翻译后的 payload 取——客户端 chat 请求里的
	// prompt_cache_key 不参与会话判定（实测旧二进制行为）。
	s.handleGeneration(w, r, payload, route, boolField(chat, "stream", false))
}

// ---------- /v1/responses ----------

func (s *server) handleResponses(w http.ResponseWriter, r *http.Request, group *apiKeyGroup) {
	payload, ok := s.readJSONBody(w, r)
	if !ok {
		return
	}
	// 按模型选通道，再补全缺失的默认字段。
	route := s.routeForRequest(r, payload, group)
	if !s.routeAvailable(w, route) {
		return
	}
	payload["model"] = route.model
	if group == nil && route.claude {
		// Claude 通道：instructions 必须含上游校验的那句话（见 ensureCCIdentity）。
		ins, _ := payload["instructions"].(string)
		payload["instructions"] = ensureCCIdentity(ins)
	} else if _, ok := payload["instructions"]; !ok {
		if group != nil || route.providers != nil {
			payload["instructions"] = "You are a helpful assistant."
		} else {
			payload["instructions"] = "You are Codex."
		}
	}
	if _, ok := payload["store"]; !ok {
		payload["store"] = false
	}
	clientStream := boolField(payload, "stream", false) // v4.2：与 OpenAI 默认一致
	payload["stream"] = true                            // 上游始终流式，按需还原
	s.handleGeneration(w, r, payload, route, clientStream)
}

// emitResponseEvent 把上游事件规范化（强制模型名）后原样发给客户端。
func emitResponseEvent(w http.ResponseWriter, evt map[string]interface{}, model string) {
	etype, _ := evt["type"].(string)
	if etype == "response.created" || etype == "response.in_progress" || etype == "response.completed" || etype == "response.incomplete" {
		if resp, ok := evt["response"].(map[string]interface{}); ok {
			resp["model"] = model
		}
	}
	b, _ := marshalJSONNoEscape(evt)
	var sb strings.Builder
	sb.WriteString("event: ")
	sb.WriteString(etype)
	sb.WriteString("\ndata: ")
	sb.Write(b)
	sb.WriteString("\n\n")
	writeSSEData(w, []byte(sb.String()))
}

// ---------- /v1/messages (Anthropic) ----------

func (s *server) handleMessages(w http.ResponseWriter, r *http.Request, group *apiKeyGroup) {
	raw, err := io.ReadAll(io.LimitReader(r.Body, (32<<20)+1))
	if err != nil {
		s.sendJSON(w, http.StatusBadRequest, map[string]interface{}{
			"error": map[string]interface{}{"type": "invalid_request_error", "message": "invalid json"},
		})
		return
	}
	if len(raw) > 32<<20 {
		s.sendJSON(w, http.StatusRequestEntityTooLarge, map[string]interface{}{
			"error": map[string]interface{}{"type": "invalid_request_error", "message": "request body too large"},
		})
		return
	}
	req, err := decodePayload(raw)
	if err != nil {
		s.sendJSON(w, http.StatusBadRequest, map[string]interface{}{
			"error": map[string]interface{}{"type": "invalid_request_error", "message": "invalid json"},
		})
		return
	}
	route := s.routeForRequest(r, req, group)
	if (route.disabled || route.providers != nil) && !s.routeAvailable(w, route) {
		return
	}
	if route.claude && !s.claudeEnabled() {
		s.sendJSON(w, http.StatusServiceUnavailable, map[string]interface{}{
			"error": map[string]interface{}{"type": "api_error", "message": "Claude 模型未配置第二密钥（config/key-claude.json），无法调用 " + route.model},
		})
		return
	}
	fallback := "You are a helpful assistant."
	if group == nil && route.providers == nil {
		fallback = ccIdentitySentence
	}
	payload := buildMessagesPayload(req, route.model, fallback)
	if group == nil && route.claude {
		ins, _ := payload["instructions"].(string)
		payload["instructions"] = ensureCCIdentity(ins)
	}
	// messages 是现拼的 payload，不带任何会话标识，会话键恒为客户端 IP。
	s.handleGeneration(w, r, payload, route, boolField(req, "stream", false))
}

// ---------- 共用上游请求与终态处理 ----------

func gatewayStatus(err error) int {
	var timeout net.Error
	if errors.Is(err, context.DeadlineExceeded) || errors.As(err, &timeout) && timeout.Timeout() {
		return http.StatusGatewayTimeout
	}
	return http.StatusBadGateway
}

// 只提取错误本身。failed 里还可能有整个模型输入、工具说明或部分输出。
func eventErrorDetail(evt map[string]interface{}) map[string]interface{} {
	resp, _ := evt["response"].(map[string]interface{})
	detail := map[string]interface{}{}
	for _, obj := range []map[string]interface{}{resp, evt} {
		for _, k := range []string{"code", "message", "param", "incomplete_details", "finish_reason", "reason"} {
			if v := obj[k]; v != nil {
				detail[k] = v
			}
		}
		switch e := obj["error"].(type) {
		case string:
			detail["message"] = e
		case map[string]interface{}:
			for key, v := range e {
				detail[key] = v
			}
		}
	}
	// 不把与失败终态矛盾的成功原因继续传给客户端。
	if reason := detail["finish_reason"]; reason == "stop" || reason == "tool_calls" || reason == "function_call" {
		delete(detail, "finish_reason")
	}
	if reason := detail["stop_reason"]; reason == "end_turn" || reason == "tool_use" {
		delete(detail, "stop_reason")
	}
	typ, _ := evt["type"].(string)
	if failureEventType(typ) {
		detail["upstream_event"] = typ
	} else if status, ok := resp["status"].(string); ok && status != "completed" {
		typ = status
	} else {
		typ = "upstream error"
	}
	if msg, _ := detail["message"].(string); msg == "" {
		message := typ
		incomplete, _ := detail["incomplete_details"].(map[string]interface{})
		for _, value := range []interface{}{incomplete["reason"], detail["reason"], detail["code"], detail["finish_reason"]} {
			if reason, ok := value.(string); ok && reason != "" {
				message += ": " + reason
				break
			}
		}
		detail["message"] = message
	}
	return detail
}

func eventErrorStatus(evt, detail map[string]interface{}) int {
	resp, _ := evt["response"].(map[string]interface{})
	for _, obj := range []map[string]interface{}{detail, evt, resp} {
		for _, key := range []string{"status_code", "http_status", "status", "code"} {
			if code, err := strconv.Atoi(fmt.Sprint(obj[key])); err == nil && code >= 400 && code < 600 {
				return code
			}
		}
	}
	return 0
}

// 已发 SSE 头时，HTTP 状态已固定。用唯一的 error 事件结束，不发
// [DONE]、message_stop 或成功的 finish_reason / stop_reason。
func (s *server) sendFailure(w http.ResponseWriter, api string, headersSent bool, status int, detail map[string]interface{}) {
	// 上游正文可能含有敏感数据，仅记录入口和状态。
	logf("上游请求失败：%s，状态 %d，已发送流式响应头 %t", api, status, headersSent)
	if detail["type"] == nil {
		detail["type"] = "api_error"
	}
	obj := map[string]interface{}{"type": "error", "error": detail, "status": status}
	if !headersSent {
		s.sendJSON(w, status, obj)
		return
	}
	if api == apiResponses {
		// Responses 的 error 事件在顶层携带 message、code、param。
		for _, key := range []string{"message", "code", "param"} {
			if v, ok := detail[key]; ok {
				obj[key] = v
			}
		}
	}
	data, _ := marshalJSONNoEscape(obj)
	writeSSEData(w, []byte("event: error\ndata: "+string(data)+"\n\n"))
}

// 在已知的三类错误中最多恢复一次。无显式密文时不能借解密错误清空历史，
// 包括非流式在内，一旦收到模型正文或工具输出便不再重放。
func (s *server) recoverGeneration(route upstreamRoute, payload map[string]interface{}, sessKey string, status int, msg string) bool {
	if !route.turnLimited() {
		return false
	}
	switch {
	case httpStatusLooksEncryptedContent(status, msg):
		if route.api == apiResponses && route.windowed() && s.cfg.EncryptedContentRetry {
			if n := sanitizeInputForEncryptedRetry(routePayload(payload, route)); n > 0 {
				logf("解密失败，移除显式加密内容后重试：会话 %s（改动 %d 项）", sessKey, n)
				return true
			}
		}
	case httpStatusLooksTurnLimit(status, msg):
		return s.mergeForRoute(payload, sessKey, route)
	case route.windowed() && httpStatusLooksSessionFull(status, msg):
		logf("上游会话已满，换窗重试：会话 %s", sessKey)
		return true
	}
	return false
}

// 流式请求等待响应头时也要有上限。收到响应头后切换为泵的空闲超时，
// 让持续有输出的长请求正常运行。非流式请求保留单次尝试的总超时。
func (s *server) openGeneration(parent context.Context, payload map[string]interface{}, route upstreamRoute, windowID, clientPck string, stream bool, timeout time.Duration) (context.Context, context.CancelFunc, upstreamReply, error) {
	var headers map[string]string
	if route.api == apiMessages {
		headers = s.cfg.ClaudeHeaders
	}
	if !stream {
		ctx, cancel := context.WithTimeout(parent, timeout)
		reply, err := s.callUpstreamOnceWithWindow(ctx, payload, headers, windowID, clientPck, route)
		return ctx, cancel, reply, err
	}
	ctx, cancel := context.WithCancel(parent)
	timer := time.AfterFunc(timeout, cancel)
	reply, err := s.callUpstreamOnceWithWindow(ctx, payload, headers, windowID, clientPck, route)
	if !timer.Stop() {
		if reply.body != nil {
			reply.body.Close()
		}
		return ctx, cancel, upstreamReply{}, context.DeadlineExceeded
	}
	return ctx, cancel, reply, err
}

// 只有 Responses 的完成事件（或 Chat 适配器验证过的成功 finish_reason）
// 可以触发成功收尾。类型和内层状态矛盾、必需字段损坏都按协议错误处理。
func validateGenerationEvent(evt map[string]interface{}, api string) error {
	typ, _ := evt["type"].(string)
	if typ == "" || strings.ContainsAny(typ, "\r\n") {
		return fmt.Errorf("invalid upstream SSE event type")
	}
	var items []interface{}
	switch typ {
	case "response.completed":
		resp, ok := evt["response"].(map[string]interface{})
		if !ok {
			return fmt.Errorf("missing upstream response object")
		}
		if st := resp["status"]; st != nil && st != "completed" {
			return fmt.Errorf("invalid upstream terminal status: %v", st)
		}
		if reason := resp["finish_reason"]; reason != nil && reason != "stop" && reason != "tool_calls" && reason != "function_call" {
			return fmt.Errorf("upstream finish_reason: %v", reason)
		}
		if output := resp["output"]; output != nil {
			items, ok = output.([]interface{})
			if !ok {
				return fmt.Errorf("invalid upstream response output")
			}
		}
	case "response.output_text.delta", "response.function_call_arguments.delta", "response.custom_tool_call_input.delta":
		if _, ok := evt["delta"].(string); !ok {
			return fmt.Errorf("invalid upstream SSE delta")
		}
	case "response.output_item.done":
		items = []interface{}{evt["item"]}
	}
	for _, value := range items {
		item, ok := value.(map[string]interface{})
		if !ok {
			return fmt.Errorf("invalid upstream output item")
		}
		if api == apiMessages && item["type"] == "function_call" {
			args, _ := item["arguments"].(string)
			if !json.Valid([]byte(args)) {
				return fmt.Errorf("invalid upstream tool arguments JSON")
			}
		}
	}
	return nil
}

func (s *server) handleGeneration(w http.ResponseWriter, r *http.Request, payload map[string]interface{}, route upstreamRoute, stream bool) {
	sessKey, source, clientPck := sessionKeyFor(payload, r)
	if s.cfg.StripEncryptedOutputs && !route.claude && route.providers == nil {
		stripInputToolOutputsEncrypted(payload)
	}
	s.proactiveMergeRoute(payload, sessKey, route)

	timeout := time.Duration(s.cfg.UpstreamTimeoutSeconds) * time.Second
	var idleTimeout, heartbeat time.Duration
	if stream {
		idleTimeout = timeout
		heartbeat = time.Duration(s.cfg.HeartbeatSeconds) * time.Second
	}
	headersSent := false
	windowID := ""
	recovered := false
	for {
		windowID, _, _ = s.routeWindow(sessKey, source, windowID, route)
		ctx, cancel, reply, err := s.openGeneration(r.Context(), payload, route, windowID, clientPck, stream, timeout)
		if err != nil {
			cancel()
			s.sendFailure(w, route.api, headersSent, gatewayStatus(err), map[string]interface{}{"message": err.Error()})
			return
		}
		if !successfulStatus(reply.status) {
			cancel()
			if !recovered && s.recoverGeneration(route, payload, sessKey, reply.status, reply.errBody) {
				recovered = true
				continue
			}
			if !headersSent {
				copyResponseHeaders(w.Header(), reply.header)
				// 分组请求保留上游 JSON 拒绝原文。已发 SSE 头时只能用 error 事件收尾。
				if route.group != nil && json.Valid([]byte(reply.errBody)) {
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(reply.status)
					_, _ = io.WriteString(w, reply.errBody)
					return
				}
			}
			msg := reply.errBody
			if msg == "" {
				msg = fmt.Sprintf("HTTP %d %s", reply.status, http.StatusText(reply.status))
			}
			// 保留 HTTP 报错原文，包括 provider 的首尾空白，同时传出错误码。
			detail := map[string]interface{}{"message": msg}
			var envelope struct{ Error map[string]interface{} }
			if json.Unmarshal([]byte(msg), &envelope) == nil {
				for _, key := range []string{"code", "type", "param"} {
					if v := envelope.Error[key]; v != nil {
						detail[key] = v
					}
				}
			}
			s.sendFailure(w, route.api, headersSent, reply.status, detail)
			return
		}
		if stream && !headersSent {
			sendSSEHeaders(w)
			headersSent = true
		}

		// 首个模型输出前允许丢弃本次尝试的生命周期事件，避免重试时重复发送。
		var pending []map[string]interface{}
		var failure map[string]interface{}
		var parseErr error
		completed, started := false, false
		out := generationStream{w: w, route: route, id: newRespID(), created: time.Now().Unix(), textIndex: -1}
		flush := func() {
			for _, e := range pending {
				out.emit(e)
			}
			pending = nil
		}
		res := pumpEvents(ctx, reply.body, idleTimeout, heartbeat, func(evt map[string]interface{}) bool {
			if eventIsRealError(evt) {
				failure = evt
				return false
			}
			if parseErr = validateGenerationEvent(evt, route.api); parseErr != nil {
				return false
			}
			completed = evt["type"] == "response.completed"
			started = started || eventCarriesModelContent(evt)
			if !stream {
				pending = append(pending, evt)
			} else if !started {
				if route.api == apiResponses {
					pending = append(pending, evt)
				}
			} else {
				flush()
				out.emit(evt)
			}
			return !completed
		}, func() {
			writeSSEData(w, []byte(": ping\n\n"))
		})
		cancel()
		if stream {
			logStreamEnd(sessKey, completed)
			logClientGone(r, sessKey)
		}
		if completed {
			if !stream {
				s.sendJSON(w, http.StatusOK, collectedResponse(pending, route))
			}
			return
		}
		var status int
		var detail map[string]interface{}
		if failure != nil {
			detail = eventErrorDetail(failure)
			status = eventErrorStatus(failure, detail)
			// Some gateways deliver an overload as a 200 SSE error without
			// a numeric status. Only classify explicit availability failures.
			if status == 0 {
				code, _ := detail["code"].(string)
				message, _ := detail["message"].(string)
				switch strings.ToLower(code) {
				case "upstream_unavailable", "service_unavailable", "server_overloaded", "overloaded_error":
					status = http.StatusServiceUnavailable
				case "rate_limit_exceeded", "rate_limit_error":
					status = http.StatusTooManyRequests
				default:
					if strings.Contains(strings.ToLower(message), "upstream unavailable") || strings.Contains(strings.ToLower(message), "upstream service unavailable") {
						status = http.StatusServiceUnavailable
					}
				}
			}
			explicitStatus := status != 0
			if !explicitStatus {
				status = http.StatusBadGateway
			}
			data, _ := marshalJSONNoEscape(detail)
			msg := string(data)
			if failure["type"] != "response.incomplete" {
				// SSE 错误没有 HTTP 4xx 外层，仅按错误字段识别可恢复的类型。
				if !started && !recovered && s.recoverGeneration(route, payload, sessKey, http.StatusBadRequest, msg) {
					recovered = true
					continue
				}
				if p := route.provider(); p != nil && explicitStatus && !started && r.Context().Err() == nil &&
					providerShouldRetry(p.cfg.RetryStatuses, status, msg) && route.providers.failover(status, false, msg) {
					continue
				}
				if started && route.windowed() && textLooksSessionFull(msg) && !textLooksTurnLimit(msg) {
					s.routeWindow(sessKey, source, windowID, route)
				}
			}
		} else {
			err = res.err
			if parseErr != nil {
				err = parseErr
			} else if err == nil {
				err = fmt.Errorf("upstream SSE ended without a completion event: %w", io.ErrUnexpectedEOF)
			}
			status, detail = gatewayStatus(err), map[string]interface{}{"message": err.Error()}
			if !started && parseErr == nil && r.Context().Err() == nil && route.providers != nil &&
				(errors.Is(err, io.ErrUnexpectedEOF) || errors.Is(err, io.EOF) || status == 504) && route.providers.failover(0, false, "") {
				continue
			}
		}
		if stream {
			flush()
		}
		s.sendFailure(w, route.api, headersSent, status, detail)
		return
	}
}

// 限制透传的响应头，传输分帧和 Content-Length 由下游重新计算。
func copyResponseHeaders(dst, src http.Header) {
	for _, name := range []string{"Content-Type", "Retry-After", "X-Request-Id"} {
		if value := src.Get(name); value != "" {
			dst.Set(name, value)
		}
	}
}

func (s *server) handleCompact(w http.ResponseWriter, r *http.Request, group *apiKeyGroup) {
	payload, ok := s.readJSONBody(w, r)
	if !ok {
		return
	}
	route := s.routeForRequest(r, payload, group)
	if !s.routeAvailable(w, route) {
		return
	}
	payload["model"] = route.model
	sessKey, source, clientPck := sessionKeyFor(payload, r)
	windowID, _, _ := s.routeWindow(sessKey, source, "", route)
	ctx, cancel := context.WithTimeout(r.Context(), time.Duration(s.cfg.UpstreamTimeoutSeconds)*time.Second)
	defer cancel()
	reply, err := s.callUpstreamOnceWithWindow(ctx, payload, nil, windowID, clientPck, route)
	if err != nil {
		s.sendJSON(w, gatewayStatus(err), errorEnvelope(err.Error()))
		return
	}
	copyResponseHeaders(w.Header(), reply.header)
	if reply.body == nil {
		w.WriteHeader(reply.status)
		_, _ = io.WriteString(w, reply.errBody)
		return
	}
	defer reply.body.Close()
	// 透传原始压缩结果。完整读取再写头，断流不能伪装成成功的 JSON。
	data, err := io.ReadAll(reply.body)
	if err != nil {
		s.sendJSON(w, gatewayStatus(err), errorEnvelope(err.Error()))
		return
	}
	w.WriteHeader(reply.status)
	_, _ = w.Write(data)
}

// 三入口共用同一终态判断。这里仅翻译已验证的事件。
type generationStream struct {
	w          http.ResponseWriter
	route      upstreamRoute
	id         string
	created    int64
	started    bool
	toolCount  int
	blockIndex int
	textIndex  int
}

func (out *generationStream) data(obj map[string]interface{}) {
	data, _ := marshalJSONNoEscape(obj)
	writeSSEData(out.w, []byte("data: "+string(data)+"\n\n"))
}

func (out *generationStream) emit(evt map[string]interface{}) {
	if out.route.api == apiResponses {
		emitResponseEvent(out.w, evt, out.route.model)
		return
	}
	var text string
	var tool, usage map[string]interface{}
	switch evt["type"] {
	case "response.output_text.delta":
		text, _ = evt["delta"].(string)
		if text == "" {
			return
		}
	case "response.output_item.done":
		tool, _ = evt["item"].(map[string]interface{})
		if tool["type"] != "function_call" {
			return
		}
	case "response.completed":
		response, _ := evt["response"].(map[string]interface{})
		usage, _ = response["usage"].(map[string]interface{})
	default:
		return
	}
	if out.route.api == apiChat {
		out.chat(text, tool, usage)
	} else {
		out.message(text, tool, usage)
	}
}

func (out *generationStream) chat(text string, tool, usage map[string]interface{}) {
	delta := map[string]interface{}{}
	choice := map[string]interface{}{"index": 0, "delta": delta, "finish_reason": nil}
	chunk := map[string]interface{}{
		"id": out.id, "object": "chat.completion.chunk", "created": out.created,
		"model": out.route.model, "choices": []interface{}{choice},
	}
	switch {
	case text != "":
		delta["content"] = text
	case tool != nil:
		delta["tool_calls"] = []interface{}{map[string]interface{}{
			"index": out.toolCount, "id": tool["call_id"], "type": "function",
			"function": map[string]interface{}{"name": tool["name"], "arguments": tool["arguments"]},
		}}
		out.toolCount++
	default:
		choice["finish_reason"] = "stop"
		if out.toolCount != 0 {
			choice["finish_reason"] = "tool_calls"
		}
		if usage != nil {
			chunk["usage"] = mapUsageOpenAI(usage)
		}
	}
	out.data(chunk)
	if choice["finish_reason"] != nil {
		writeSSEData(out.w, []byte("data: [DONE]\n\n"))
	}
}

func (out *generationStream) message(text string, tool, usage map[string]interface{}) {
	if !out.started {
		out.started = true
		out.data(map[string]interface{}{"type": "message_start", "message": map[string]interface{}{
			"id": out.id, "type": "message", "role": "assistant", "model": out.route.model,
			"content": []interface{}{}, "stop_reason": nil, "usage": mapUsageAnthropic(nil),
		}})
	}
	if text != "" {
		if out.textIndex < 0 {
			out.textIndex = out.blockIndex
			out.blockIndex++
			out.data(map[string]interface{}{"type": "content_block_start", "index": out.textIndex,
				"content_block": map[string]interface{}{"type": "text", "text": ""}})
		}
		out.data(map[string]interface{}{"type": "content_block_delta", "index": out.textIndex,
			"delta": map[string]interface{}{"type": "text_delta", "text": text}})
		return
	}
	if out.textIndex >= 0 {
		out.data(map[string]interface{}{"type": "content_block_stop", "index": out.textIndex})
		out.textIndex = -1
	}
	if tool != nil {
		out.data(map[string]interface{}{"type": "content_block_start", "index": out.blockIndex,
			"content_block": map[string]interface{}{"type": "tool_use", "id": tool["call_id"], "name": tool["name"], "input": map[string]interface{}{}}})
		out.data(map[string]interface{}{"type": "content_block_delta", "index": out.blockIndex,
			"delta": map[string]interface{}{"type": "input_json_delta", "partial_json": tool["arguments"]}})
		out.data(map[string]interface{}{"type": "content_block_stop", "index": out.blockIndex})
		out.blockIndex++
		out.toolCount++
		return
	}
	stop := "end_turn"
	if out.toolCount > 0 {
		stop = "tool_use"
	}
	out.data(map[string]interface{}{"type": "message_delta",
		"delta": map[string]interface{}{"stop_reason": stop, "stop_sequence": nil}, "usage": mapUsageAnthropic(usage)})
	out.data(map[string]interface{}{"type": "message_stop"})
}

// ---------- main ----------

func findConfigPath(flagPath string) (string, error) {
	if flagPath != "" {
		return flagPath, nil
	}
	if _, err := os.Stat("config.yaml"); err == nil {
		return "config.yaml", nil
	}
	p := filepath.Join(execDir(), "config.yaml")
	if _, err := os.Stat(p); err == nil {
		return p, nil
	}
	return "", fmt.Errorf("找不到 config.yaml：请用 --config 指定，或把它放在当前目录/程序目录下")
}

func main() {
	configFlag := flag.String("config", "", "配置文件路径（默认：当前目录或程序目录下的 config.yaml）")
	hostFlag := flag.String("host", "", "监听地址（覆盖配置）")
	portFlag := flag.Int("port", 0, "监听端口（覆盖配置）")
	upstreamFlag := flag.String("upstream", "", "上游地址（覆盖配置）")
	keyFlag := flag.String("key", "", "上游 API key（覆盖配置与 key 文件；只供临时调试）")
	flag.Parse()

	cfgPath, err := findConfigPath(*configFlag)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	cfg, err := loadConfig(cfgPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "配置加载失败，请检查文件路径与配置格式")
		os.Exit(1)
	}
	if *hostFlag != "" {
		cfg.ListenHost = *hostFlag
	}
	if *portFlag != 0 {
		cfg.ListenPort = *portFlag
	}
	if *upstreamFlag != "" {
		cfg.Upstream = strings.TrimRight(*upstreamFlag, "/")
	}
	if cfg.WindowRequests < 1 {
		fmt.Fprintln(os.Stderr, "window_requests 必须 >= 1")
		os.Exit(1)
	}
	if cfg.WindowLimit < 1 {
		cfg.WindowLimit = cfg.WindowRequests
	}
	if cfg.UpstreamTimeoutSeconds <= 0 {
		cfg.UpstreamTimeoutSeconds = 300
	}
	if cfg.HeartbeatSeconds < 0 {
		cfg.HeartbeatSeconds = 0
	}

	apiKeys, keySource, err := loadKeys(cfg, *keyFlag)
	if err != nil && cfg.FallbackEnabled {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	claudeKeys, claudeKeySource := loadClaudeKeys(cfg)
	cooldown := time.Duration(cfg.KeyCooldownSeconds) * time.Second

	srv := &server{
		cfg:        cfg,
		configPath: cfgPath,
		apiKeys:    newKeyPool(apiKeys, cooldown),
		claudeKeys: newKeyPool(claudeKeys, cooldown),
		windows:    map[string]*sessionWindow{},
		httpClient: &http.Client{Transport: http.DefaultTransport},
	}
	if err := srv.initProvidersChecked(); err != nil {
		fmt.Fprintln(os.Stderr, "Provider 初始化失败，配置或密钥文件无效")
		os.Exit(1)
	}
	watchCtx, stopWatching := context.WithCancel(context.Background())
	defer stopWatching()
	go srv.watchProviderConfig(watchCtx)

	addr := net.JoinHostPort(cfg.ListenHost, strconv.Itoa(cfg.ListenPort))
	logf("反代已启动: http://%s", addr)
	logf("旧版 GPT / Claude 通道启用=%t", cfg.FallbackEnabled)
	logf("客户端 base_url 设为: http://%s:%d/v1", cfg.ListenHost, cfg.ListenPort)
	logf("暴露端点: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/responses, POST /v1/responses/compact, POST /v1/messages")
	if cfg.FallbackEnabled {
		srv.logKeyPools(keySource, claudeKeySource)
	}
	srv.logInboundPolicy()
	logf("仅限启用轮数策略的通道：每 %d 次请求一换（上游单会话上限 %d 次）", cfg.WindowRequests, cfg.WindowLimit)
	if cfg.WindowRequests > cfg.WindowLimit {
		logf("警告：window_requests=%d 已超过已知的上游单会话上限 %d 次", cfg.WindowRequests, cfg.WindowLimit)
	}
	logf("提前合并阈值：段数 %d / 项数 %d（任一超过就合并；0 = 关掉该触发）", cfg.ProactiveMergeRuns, cfg.ProactiveMergeItems)
	if cfg.EncryptedContentRetry {
		logf("加密内容报错重试：开启（上游报 invalid_encrypted_content 时最小剥离后重试一次，仅 /v1/responses）")
	} else {
		logf("加密内容报错重试：关闭（encrypted_content_retry=false）")
	}
	if cfg.StripEncryptedOutputs {
		logf("工具输出清理：开启（仅移除显式加密内容，不依赖合并门槛）")
	} else {
		logf("工具输出加密内容常开剥离：关闭（strip_encrypted_outputs=false）")
	}
	if cfg.PreserveClientPck {
		logf("注意：preserve_client_pck=true，prompt_cache_key 将保留客户端原值（身份测试模式），X-Session-Id 照常轮换")
		if cfg.StripEncryptedOutputs {
			logf("警告：身份测试需 strip_encrypted_outputs=false，当前为 true，密文仍会被剥离")
		}
	}

	httpServer := &http.Server{
		Addr:         addr,
		Handler:      srv,
		ReadTimeout:  time.Duration(cfg.ServerReadTimeoutSeconds) * time.Second,
		WriteTimeout: time.Duration(cfg.ServerWriteTimeoutSeconds) * time.Second,
	}
	if err := httpServer.ListenAndServe(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
