package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestDefaultModels(t *testing.T) {
	want := []struct{ id, name string }{
		{"gpt-5.6-sol", "GPT-5.6 Sol"},
		{"gpt-6", "GPT-6 (Astra)"},
		{"gpt-5.6", "GPT-5.6 (Sol)"},
		{"gpt-5.6-terra", "GPT-5.6 Terra"},
		{"gpt-5.6-luna", "GPT-5.6 Luna"},
		{"gpt-6.3-astra", "GPT-6.3 Astra"},
		{"gpt-6.2-sol", "GPT-6.2 Sol"},
		{"gpt-6.2-astra", "GPT-6.2 Astra"},
		{"gpt-6.1-terra", "GPT-6.1 Terra"},
		{"gpt-6.1-sol", "GPT-6.1 Sol"},
		{"gpt-6-sol", "GPT-6 Sol"},
		{"gpt-6-luna", "GPT-6 Luna"},
		{"gpt-6-astra", "GPT-6 Astra"},
		{"gpt-5.5", "GPT-5.5"},
		{"gpt-5.4", "GPT-5.4"},
		{"gpt-5.4-mini", "GPT-5.4 Mini"},
		{"gpt-5.3-codex-spark", "GPT-5.3 Codex Spark"},
		{"codex-auto-review", "Codex Auto Review"},
		{"gpt-5.2", "GPT-5.2"},
		{"gpt-image-1", "GPT Image 1"},
		{"gpt-image-1.5", "GPT Image 1.5"},
		{"gpt-image-2", "GPT Image 2"},
		{"gpt-image-2.5-flare", "GPT Image 2.5 Flare"},
		{"gpt-image-2.5-sunburst", "GPT Image 2.5 Sunburst"},
		{"gpt-image-2.6-flare", "GPT Image 2.6 Flare"},
		{"gpt-image-2.6-sunburst", "GPT Image 2.6 Sunburst"},
	}
	s := &server{cfg: defaultConfig()}
	if s.cfg.ForcedModel != "gpt-6.3-astra" {
		t.Errorf("default forced_model = %q", s.cfg.ForcedModel)
	}
	w := httptest.NewRecorder()
	s.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	var listing struct {
		Data []struct {
			ID      string `json:"id"`
			Name    string `json:"display_name"`
			OwnedBy string `json:"owned_by"`
		}
	}
	if err := json.Unmarshal(w.Body.Bytes(), &listing); err != nil {
		t.Fatal(err)
	}
	if w.Code != http.StatusOK || len(listing.Data) != len(want) || len(s.cfg.Models) != len(want) {
		t.Fatalf("GET /v1/models returned %d with %d models (%d configured), want 200 with %d models", w.Code, len(listing.Data), len(s.cfg.Models), len(want))
	}
	for i, m := range listing.Data {
		if m.ID != want[i].id || m.Name != want[i].name || m.OwnedBy != "openai" {
			t.Errorf("model %d = %+v, want %v owned by openai", i, m, want[i])
		}
	}
}

func TestMainModelRouting(t *testing.T) {
	s := &server{cfg: defaultConfig()}
	// 用不同的回落值，确保点名默认模型也确实走透传。
	s.cfg.ForcedModel = "test-fallback"
	check := func(requested, want string) {
		t.Helper()
		route := s.routeFor(requested)
		if route.model != want || route.claude || route.providers != nil || route.keys == nil {
			t.Errorf("routeFor(%q) = %+v, want %q on the main pool", requested, route, want)
		}
	}
	for _, m := range s.cfg.Models {
		check(m.ID, m.ID)
	}
	check("gpt-future", "gpt-future")
	check("codex-future", "codex-future")
	check("", "test-fallback")
	check("placeholder", "test-fallback")
}

func TestHeaderReplacementConfig(t *testing.T) {
	cfg := defaultConfig()
	if cfg.HeaderReplacement {
		t.Fatal("header_replacement must default to false")
	}
	for _, want := range []bool{true, false} {
		err := parseYAMLConfig([]byte("header_replacement: "+strconv.FormatBool(want)), cfg)
		if err != nil || cfg.HeaderReplacement != want {
			t.Fatalf("header_replacement=%t: got %t, err=%v", want, cfg.HeaderReplacement, err)
		}
	}
	for _, invalid := range []string{"1", "yes", "'false'"} {
		err := parseYAMLConfig([]byte("header_replacement: "+invalid), cfg)
		if err == nil || !strings.Contains(err.Error(), "header_replacement 必须是 true/false") {
			t.Errorf("header_replacement=%s: unexpected error %v", invalid, err)
		}
	}
}

const testAPIKeyGroups = `api_key_groups:
  - name: passthrough
    header_replacement: false
    keys:
      - "example one: #value" # quoted special characters
      - 00123
  - name: normalized
    keys:
      - 'example-normalized'
      - true
    header_replacement: true
`

func TestAPIKeyGroupsConfig(t *testing.T) {
	cfg := defaultConfig()
	if err := parseYAMLConfig([]byte(testAPIKeyGroups+"listen_port: 9876\n"), cfg); err != nil {
		t.Fatal(err)
	}
	if len(cfg.APIKeyGroups) != 2 || cfg.ListenPort != 9876 {
		t.Fatal("missing groups or subsequent top-level setting")
	}
	for index, name := range []string{"passthrough", "normalized"} {
		group := cfg.APIKeyGroups[index]
		if group.Name != name || group.HeaderReplacement != (index == 1) || len(group.keyHashes) != 2 {
			t.Fatalf("unexpected group %d", index)
		}
	}
	for key, index := range map[string]int{"example one: #value": 0, "00123": 0, "example-normalized": 1, "true": 1} {
		headers := make(http.Header)
		headers.Set("Authorization", "Bearer "+key)
		if cfg.authenticate(headers) != &cfg.APIKeyGroups[index] {
			t.Errorf("key did not match group %d", index)
		}
	}
}

func TestAPIKeyGroupsInvalid(t *testing.T) {
	const base = "api_key_groups:\n  - name: first\n    keys:\n      - example-private\n"
	for name, data := range map[string]string{
		"empty block":     "api_key_groups:\n",
		"missing name":    "api_key_groups:\n  - keys:\n      - example-private\n",
		"missing keys":    "api_key_groups:\n  - name: first\n",
		"blank name":      strings.Replace(base, "first", `" "`, 1),
		"empty list":      base + "  - name: other\n    keys:\n",
		"empty key":       base + "      - ''\n",
		"blank key":       base + "      - \"  \"\n",
		"duplicate key":   base + "      - 'example-private'\n",
		"cross-group key": base + "  - name: other\n    keys:\n      - example-private\n",
		"duplicate group": base + "  - name: first\n    keys:\n      - different\n",
		"duplicate field": base + "    name: other\n",
		"duplicate block": base + base,
		"unknown field":   base + "    other: example-private\n",
		"invalid bool":    base + "    header_replacement: 'true'\n",
		"bad keys indent": base + "       - bad\n",
		"not a list":      base + "      name: example-private\n",
	} {
		t.Run(name, func(t *testing.T) {
			err := parseYAMLConfig([]byte(data), defaultConfig())
			if err == nil || strings.Contains(err.Error(), "example-private") {
				t.Fatal("expected a config error without key values")
			}
		})
	}
}

func TestAPIKeyGroupsAuth(t *testing.T) {
	server := &server{cfg: defaultConfig()}
	if err := parseYAMLConfig([]byte(testAPIKeyGroups), server.cfg); err != nil {
		t.Fatal(err)
	}
	logs := tCaptureKeyLogs(t, func() {
		server.logInboundPolicy()
		var failure string
		for _, path := range []string{"/v1/models", "/v1/chat/completions", "/v1/responses/", "/v1/responses/compact", "/v1/responses/compact/", "/v1/messages"} {
			method := http.MethodPost
			if path == "/v1/models" {
				method = http.MethodGet
			}
			for _, headers := range []http.Header{
				{}, {"Authorization": {"Bearer wrong-example"}}, {"Authorization": {"Basic 00123"}},
				{"X-Api-Key": {"wrong-example"}}, {"Authorization": {"Bearer "}},
				{"Authorization": {"Bearer 00123"}, "X-Api-Key": {"example-normalized"}},
				{"X-Api-Key": {"00123", "example-normalized"}},
			} {
				request := httptest.NewRequest(method, path, strings.NewReader("invalid json"))
				request.Header = headers
				result := httptest.NewRecorder()
				server.ServeHTTP(result, request)
				var envelope struct {
					Error struct{ Message, Type, Code string }
				}
				if result.Code != http.StatusUnauthorized || json.Unmarshal(result.Body.Bytes(), &envelope) != nil ||
					envelope.Error.Message == "" || envelope.Error.Type == "" || envelope.Error.Code != "invalid_api_key" {
					t.Fatalf("%s: expected OpenAI-style 401 before body parsing", path)
				}
				if failure == "" {
					failure = result.Body.String()
				}
				if failure != result.Body.String() || strings.Contains(failure, "passthrough") || strings.Contains(failure, "normalized") || strings.Contains(failure, "wrong-example") {
					t.Fatal("authentication errors must be uniform and not disclose details")
				}
			}
		}
		for _, path := range []string{"/health", "/v1/models"} {
			request := httptest.NewRequest(http.MethodGet, path, nil)
			if path == "/v1/models" {
				request.Header.Set("Authorization", "bearer example one: #value")
			}
			result := httptest.NewRecorder()
			server.ServeHTTP(result, request)
			if result.Code != http.StatusOK {
				t.Errorf("%s: unexpected status %d", path, result.Code)
			}
		}
	})
	if !strings.Contains(logs, "2 组，共 4 把密钥") || strings.Contains(logs, "example") || strings.Contains(logs, "00123") {
		t.Fatal("startup and auth logs must report counts without credentials")
	}
}

func TestAPIKeyGroupsUpstream(t *testing.T) {
	const compactResult = " {\"object\":\"response.compaction\",\"output\":[]}\n"
	for _, route := range []struct {
		path, model, pool string
		limited           bool
	}{
		{"/v1/responses", "gpt-test", "test-gpt", true},
		{"/v1/chat/completions", "claude-test", "test-claude", true},
		{"/v1/messages", "claude-test", "test-claude", true},
		{"/v1/responses", "claude-test", "test-claude", true},
		{"/v1/messages", "gpt-test", "test-gpt", true},
		{"/v1/responses", "provider-test", "test-provider", true},
		{"/v1/responses", "provider-test", "test-provider", false},
		{apiCompact, "gpt-test", "test-gpt", true},
		{apiCompact, "claude-test", "test-claude", true},
		{apiCompact, "provider-test", "test-provider", true},
		{apiCompact, "provider-test", "test-provider", false},
	} {
		t.Run(fmt.Sprintf("%s%s/limited=%t", route.model, route.path, route.limited), func(t *testing.T) {
			type observed struct {
				headers http.Header
				payload map[string]interface{}
			}
			requests := make(chan observed, 3)
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, request *http.Request) {
				var payload map[string]interface{}
				if err := json.NewDecoder(request.Body).Decode(&payload); err != nil {
					t.Error(err)
				}
				requests <- observed{request.Header.Clone(), payload}
				if request.URL.Path == apiCompact {
					_, _ = io.WriteString(w, compactResult)
					return
				}
				_, _ = io.WriteString(w, tPoolSSE)
			}))
			defer upstream.Close()
			cfg := defaultConfig()
			if err := parseYAMLConfig([]byte(testAPIKeyGroups), cfg); err != nil {
				t.Fatal(err)
			}
			cfg.HeaderReplacement = true
			cfg.Upstream = upstream.URL
			cfg.Providers = []providerConfig{tProviderConfig("test", upstream.URL, "responses", route.limited, "provider-test")}
			cfg.Providers[0].Headers = map[string]string{"uSeR-AgEnT": "provider-agent", "originator": "provider-origin", "X-Test-Provider": "keep"}
			server := tProviderServer(t, cfg, [][]string{{"test-provider"}})
			for _, normalize := range []bool{true, false, true} {
				data := fmt.Sprintf(`{"model":%q,"input":"hello","messages":[{"role":"user","content":"hello"}]}`, route.model)
				request := httptest.NewRequest(http.MethodPost, route.path, strings.NewReader(data))
				if normalize {
					request.Header.Set("X-Api-Key", "example-normalized")
				} else {
					request.Header.Set("Authorization", "Bearer 00123")
				}
				request.Header.Set("User-Agent", "client-test/1.2")
				for _, name := range []string{"originator", "version", "OpenAI-Beta", "x-app", "anthropic-beta"} {
					request.Header.Set(name, "real-client")
				}
				request.Header.Set("Connection", "version")
				request.Header.Set("anthropic-version", "test-version")
				result := httptest.NewRecorder()
				server.ServeHTTP(result, request)
				if result.Code != http.StatusOK || len(requests) != 1 {
					t.Fatalf("expected one successful upstream call, got HTTP %d", result.Code)
				}
				got := <-requests
				if got.headers.Get("Authorization") != "Bearer "+route.pool || got.headers.Get("X-Api-Key") != "" {
					t.Fatal("expected only the upstream pool credential")
				}
				wantAgent, wantIdentity := "client-test/1.2", "real-client"
				if normalize {
					wantAgent, wantIdentity = "codex-proxy-go/4.6", ""
				}
				if got.headers.Get("User-Agent") != wantAgent || got.headers.Get("anthropic-version") != "test-version" || got.headers.Get("version") != "" {
					t.Errorf("incorrect identity, protocol version or hop-by-hop handling (normalize=%t)", normalize)
				}
				for _, name := range []string{"originator", "OpenAI-Beta", "x-app", "anthropic-beta"} {
					if got.headers.Get(name) != wantIdentity {
						t.Errorf("unexpected %s (normalize=%t)", name, normalize)
					}
				}
				if route.path == apiCompact {
					want, err := decodePayload([]byte(data))
					if err != nil || !reflect.DeepEqual(got.payload, want) || got.headers.Get("Accept") != "application/json" || result.Body.String() != compactResult {
						t.Error("group policy changed compact payload, protocol or response")
					}
				} else if got.payload["instructions"] != "You are a helpful assistant." {
					t.Error("proxy must not inject a client identity into the request body")
				}
				if route.model == "provider-test" && (got.headers.Get("X-Test-Provider") != "keep" || (got.headers.Get("X-Session-Id") != "") != route.limited) {
					t.Error("provider headers or window policy changed")
				}
			}
		})
	}
}

func TestAPIKeyGroupsUpstreamRefusal(t *testing.T) {
	const refusal = "{\"error\":{\"code\":\"client_not_allowed\",\"message\":\"Unsupported client\"}}\n"
	server := tKeyPoolServer(t, func(w http.ResponseWriter, request *http.Request) {
		if request.Header.Get("anthropic-version") != "2023-06-01" || request.Header.Get("User-Agent") != "codex-proxy-go/4.6" {
			t.Error("expected neutral user agent and protocol version fallback")
		}
		var payload map[string]interface{}
		if err := json.NewDecoder(request.Body).Decode(&payload); err != nil || payload["instructions"] != "Client instructions" {
			t.Error("client instructions must be preserved")
		}
		w.WriteHeader(http.StatusForbidden)
		_, _ = io.WriteString(w, refusal)
	}, nil, []string{"test-claude"})
	if err := parseYAMLConfig([]byte(testAPIKeyGroups), server.cfg); err != nil {
		t.Fatal(err)
	}
	request := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(`{"model":"claude-test","system":"Client instructions","messages":[],"stream":true}`))
	request.Header.Set("Authorization", "Bearer example-normalized")
	result := httptest.NewRecorder()
	server.ServeHTTP(result, request)
	if result.Code != http.StatusForbidden || result.Body.String() != refusal {
		t.Fatalf("expected the original upstream rejection, got %d %s", result.Code, result.Body.String())
	}
}

func TestAPIKeyGroupsGenerationRetry(t *testing.T) {
	const refusal = " {\"error\":{\"message\":\"retry refused\",\"code\":\"unavailable\"}}\n"
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			var calls atomic.Int32
			output := tFCO("job")
			output["output"] = "build failed\n" + tCipher + "\nexit code 7"
			input := []interface{}{tFC("job"), output}
			s := tKeyPoolServer(t, func(w http.ResponseWriter, r *http.Request) {
				var got map[string]interface{}
				if err := json.NewDecoder(r.Body).Decode(&got); err != nil || !reflect.DeepEqual(got["input"], input) {
					t.Error("plaintext tool result changed during recovery")
				}
				if r.Header.Get("User-Agent") != "codex-proxy-go/4.6" || r.Header.Get("X-Api-Key") != "" {
					t.Error("group policy lost during recovery")
				}
				if calls.Add(1) == 1 {
					_, _ = io.WriteString(w, "data: {\"type\":\"error\",\"message\":\"session_full\"}\n\n")
					return
				}
				w.Header().Set("Retry-After", "10")
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = io.WriteString(w, refusal)
			}, []string{"test-main"}, nil)
			if err := parseYAMLConfig([]byte(testAPIKeyGroups), s.cfg); err != nil {
				t.Fatal(err)
			}
			body, err := json.Marshal(map[string]interface{}{"input": input, "stream": stream})
			if err != nil {
				t.Fatal(err)
			}
			r := httptest.NewRequest(http.MethodPost, apiResponses, bytes.NewReader(body))
			r.Header.Set("X-Api-Key", "example-normalized")
			w := httptest.NewRecorder()
			s.ServeHTTP(w, r)
			if calls.Load() != 2 {
				t.Fatal("expected one retry")
			}
			if stream {
				checkGenerationFailure(t, w, true, http.StatusServiceUnavailable, "retry refused")
			} else if w.Code != http.StatusServiceUnavailable || w.Body.String() != refusal || w.Header().Get("Retry-After") != "10" {
				t.Error("lost upstream rejection before streaming")
			}
		})
	}
}

func TestClientHeaderPassthrough(t *testing.T) {
	client := make(http.Header)
	client.Set("User-Agent", "test-client/2.3")
	client.Set("originator", "test-client")
	client.Set("version", "2.3")
	client.Set("OpenAI-Beta", "test-feature")
	client.Set("x-app", "test-app")
	client.Set("anthropic-version", "test-version")
	client.Add("anthropic-beta", "first")
	client.Add("anthropic-beta", "second")
	for _, tc := range []struct{ path, model, pool string }{
		{"/v1/responses", "gpt-test", "test-gpt"},
		{"/v1/chat/completions", "gpt-test", "test-gpt"},
		{"/v1/messages", "gpt-test", "test-gpt"},
		{"/v1/messages", "claude-test", "test-claude"},
		{"/v1/responses", "provider-test", "test-provider"},
	} {
		t.Run(tc.model+tc.path, func(t *testing.T) {
			want := client.Clone()
			if tc.model == "provider-test" {
				want.Set("x-app", "provider-app")
			}
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				for name, values := range want {
					if !reflect.DeepEqual(r.Header.Values(name), values) {
						t.Errorf("unexpected upstream %s", name)
					}
				}
				if !reflect.DeepEqual(r.Header.Values("Authorization"), []string{"Bearer " + tc.pool}) {
					t.Error("expected only the selected pool's authorization")
				}
				if r.Host == "client.invalid" || r.ContentLength == 123456 || r.Header.Get("Connection") != "" || r.Header.Get("Upgrade") != "" {
					t.Error("forwarded client transport headers")
				}
				_, _ = io.WriteString(w, tPoolSSE)
			}))
			defer upstream.Close()
			cfg := defaultConfig()
			cfg.Upstream = upstream.URL
			cfg.Providers = []providerConfig{tProviderConfig("test", upstream.URL, "responses", true, "provider-test")}
			cfg.Providers[0].Headers = map[string]string{"x-app": "provider-app"}
			s := tProviderServer(t, cfg, [][]string{{"test-provider"}})
			data := fmt.Sprintf(`{"model":%q,"input":"hello","messages":[{"role":"user","content":"hello"}],"stream":true}`, tc.model)
			req := httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(data))
			req.Header = client.Clone()
			req.Header.Set("Authorization", "Bearer test-client")
			req.Host = "client.invalid"
			req.Header.Set("Content-Length", "123456")
			req.Header.Set("Connection", "Upgrade")
			req.Header.Set("Upgrade", "test-protocol")
			result := httptest.NewRecorder()
			s.ServeHTTP(result, req)
			if result.Code != http.StatusOK || !strings.Contains(result.Body.String(), "ok") {
				t.Fatalf("request failed with status %d", result.Code)
			}
		})
	}
}

func TestClientHeadersOmitted(t *testing.T) {
	s := tKeyPoolServer(t, func(w http.ResponseWriter, r *http.Request) {
		for _, name := range []string{"User-Agent", "originator", "version", "OpenAI-Beta", "x-app", "anthropic-version", "anthropic-beta"} {
			if len(r.Header.Values(name)) != 0 {
				t.Errorf("unexpected upstream %s", name)
			}
		}
		_, _ = io.WriteString(w, tPoolSSE)
	}, nil, []string{"test-claude"})
	req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(`{"model":"claude-test","messages":[]}`))
	req.Header.Set("originator", "hop-only")
	req.Header.Add("Connection", "keep-alive")
	req.Header.Add("Connection", "Upgrade, ORIGINATOR")
	result := httptest.NewRecorder()
	s.ServeHTTP(result, req)
	if result.Code != http.StatusOK {
		t.Fatalf("request failed with status %d", result.Code)
	}
}

func TestHeaderReplacementEnabled(t *testing.T) {
	for _, model := range []string{"gpt-test", "claude-test"} {
		t.Run(model, func(t *testing.T) {
			s := tKeyPoolServer(t, func(w http.ResponseWriter, r *http.Request) {
				if model == "claude-test" {
					if r.Header.Get("User-Agent") != defaultConfig().ClaudeHeaders["User-Agent"] || r.Header.Get("originator") != "" || r.Header.Get("OpenAI-Beta") != "" || r.Header.Get("version") != "" {
						t.Error("legacy Claude header replacement changed")
					}
				} else {
					for name, value := range defaultConfig().FingerprintHeaders {
						if r.Header.Get(name) != value {
							t.Errorf("legacy fingerprint %s changed", name)
						}
					}
				}
				if r.Header.Get("x-app") != "cli" {
					t.Error("legacy messages extras missing")
				}
				_, _ = io.WriteString(w, tPoolSSE)
			}, []string{"test-gpt"}, []string{"test-claude"})
			s.cfg.HeaderReplacement = true
			req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(fmt.Sprintf(`{"model":%q,"messages":[]}`, model)))
			req.Header.Set("User-Agent", "test-client/2.3")
			req.Header.Set("version", "2.3")
			result := httptest.NewRecorder()
			s.ServeHTTP(result, req)
			if result.Code != http.StatusOK {
				t.Fatalf("request failed with status %d", result.Code)
			}
		})
	}
}

// ---------- v4.3：多密钥池（只用虚构测试值） ----------

func TestProvidersConfig(t *testing.T) {
	cfg := defaultConfig()
	err := parseYAMLConfig([]byte(`providers:
  - name: deepseek
    upstream: https://tokenfuture.si/v1
    api_style: chat
    key_json_file: config/key-deepseek.json
    models: deepseek-v4.1-flash, deepseek-alias
    upstream_model: test-upstream-model
    turn_limit: false
    headers:
      X-Test-Provider: test-value
  - name: other
    upstream: https://example.invalid
    key_json_file: config/key-other.json
    models:
      - other-model
`), cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(cfg.Providers) != 2 {
		t.Fatalf("providers = %d; want 2", len(cfg.Providers))
	}
	p := cfg.Providers[0]
	if p.Name != "deepseek" || p.APIStyle != "chat" || p.TurnLimit || p.Upstream != "https://tokenfuture.si/v1" ||
		p.UpstreamModel != "test-upstream-model" || p.KeyJSONFile != "config/key-deepseek.json" ||
		!reflect.DeepEqual(p.Models, []string{"deepseek-v4.1-flash", "deepseek-alias"}) || p.Headers["X-Test-Provider"] != "test-value" {
		t.Fatalf("provider fields not preserved: %#v", p)
	}
	if cfg.Providers[1].APIStyle != "responses" || cfg.Providers[1].TurnLimit || cfg.Providers[1].Disabled {
		t.Fatal("new providers must default to enabled Responses passthrough")
	}
	for _, blank := range []string{"", `""`, "''"} {
		if err := parseYAMLConfig([]byte("providers:\n  - name: test\n    upstream: https://example.invalid\n    key_json_file: config/test.json\n    models: test-model\n    upstream_model: "+blank+"\n"), defaultConfig()); err != nil {
			t.Fatal("empty upstream_model must mean same model:", err)
		}
	}
}

// ---------- 第二阶段：provider 与 chat 上游（虚构值、本地 HTTP） ----------

func tProviderServer(t *testing.T, cfg *config, keys [][]string) *server {
	t.Helper()
	dir := t.TempDir()
	for i := range cfg.Providers {
		cfg.Providers[i].KeyJSONFile = filepath.Join(dir, fmt.Sprintf("provider-%d.json", i))
		data, _ := json.Marshal(map[string]interface{}{"keys": keys[i]})
		if err := os.WriteFile(cfg.Providers[i].KeyJSONFile, data, 0600); err != nil {
			t.Fatal(err)
		}
	}
	s := &server{cfg: cfg, apiKeys: newKeyPool([]string{"test-gpt"}, time.Minute),
		claudeKeys: newKeyPool([]string{"test-claude"}, time.Minute), windows: map[string]*sessionWindow{}, httpClient: &http.Client{}}
	s.initProviders()
	return s
}

func tProviderConfig(name, endpoint, style string, limited bool, models ...string) providerConfig {
	return providerConfig{Name: name, Upstream: endpoint, APIStyle: style, Models: models, TurnLimit: limited}
}

func TestProvidersConfigInvalid(t *testing.T) {
	base := "providers:\n  - name: test\n    upstream: https://example.invalid/v1\n    key_json_file: config/test.json\n    models: test-model\n"
	for _, field := range []string{
		"    api_style: invalid\n", "    turn_limit: 1\n", "    turn_limit: \"false\"\n",
		"    unknown: value\n", "    upstream: not-a-url\n", "    upstream: https://user:password@example.invalid\n",
		"    upstream: https://example.invalid?key=test\n", "    models: []\n",
		"    headers:\n      Authorization: test-secret\n", "      api_style: chat\n",
	} {
		if err := parseYAMLConfig([]byte(base+field), defaultConfig()); err == nil {
			t.Errorf("invalid provider accepted: %s", field)
		}
	}
	for _, invalid := range []string{
		"providers:\n  - name: test\n", base + "  - name: test\n    upstream: https://example.invalid\n    key_json_file: test.json\n    models: other\n",
	} {
		if err := parseYAMLConfig([]byte(invalid), defaultConfig()); err == nil {
			t.Fatal("missing fields or duplicate names accepted")
		}
	}
}

func TestProviderPriority503CooldownAndModelMetadata(t *testing.T) {
	var firstCalls, secondCalls, lowCalls atomic.Int32
	first := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		firstCalls.Add(1)
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = io.WriteString(w, `{"error":"busy"}`)
	}))
	defer first.Close()
	second := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		secondCalls.Add(1)
		_, _ = io.WriteString(w, tPoolSSE)
	}))
	defer second.Close()
	low := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		lowCalls.Add(1)
		_, _ = io.WriteString(w, tPoolSSE)
	}))
	defer low.Close()
	cfg := defaultConfig()
	cfg.FallbackEnabled = false
	cfg.Models = []modelEntry{{ID: "astra-xhigh", Name: "GPT-6.3 Astra xhigh（无限制）", OwnedBy: "openai", Group: "Astra", ReasoningEffort: "xhigh"}}
	cfg.Providers = []providerConfig{
		tProviderConfig("first", first.URL, "responses", false, "astra-xhigh"),
		tProviderConfig("second", second.URL, "responses", false, "astra-xhigh"),
		tProviderConfig("low", low.URL, "responses", false, "astra-xhigh"),
	}
	cfg.Providers[2].Priority = 50
	s := tProviderServer(t, cfg, [][]string{{"first-key"}, {"second-key"}, {"low-key"}})
	s.claudeKeys = newKeyPool(nil, 0)
	if got := s.routeFor("astra-xhigh"); got.provider() == nil || got.provider().cfg.Name != "first" || got.reasoningEffort != "xhigh" || got.turnLimited() {
		t.Fatalf("first configured candidate/model policy was lost: %#v", got)
	}
	for i := 0; i < 2; i++ {
		result := tKeyPoolRequest(s, "/v1/responses", "astra-xhigh", false)
		if result.Code != http.StatusOK {
			t.Fatalf("routed request failed: %d %s", result.Code, result.Body.String())
		}
	}
	if firstCalls.Load() != 1 || secondCalls.Load() != 2 || lowCalls.Load() != 0 {
		t.Fatalf("503 did not cool the busy site and preserve priority: first=%d second=%d low=%d", firstCalls.Load(), secondCalls.Load(), lowCalls.Load())
	}
	w := httptest.NewRecorder()
	s.handleModels(w, httptest.NewRequest(http.MethodGet, "/v1/models", nil), nil)
	var listing struct {
		Data []map[string]interface{} `json:"data"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &listing); err != nil {
		t.Fatal(err)
	}
	if len(listing.Data) != 1 || listing.Data[0]["display_name"] != "GPT-6.3 Astra xhigh（无限制）" || listing.Data[0]["group"] != "Astra" {
		t.Fatalf("custom model display/group missing or provider name leaked: %v", listing.Data)
	}
	if route := s.routeFor("unconfigured-model"); !route.disabled {
		t.Fatal("fallback to paused Xingchi route was not disabled")
	}
}

func TestProviderConcurrencyLimit(t *testing.T) {
	cfg := defaultConfig()
	cfg.Providers = []providerConfig{tProviderConfig("test", "https://example.invalid", "responses", false, "m")}
	cfg.Providers[0].MaxConcurrent = 1
	s := tProviderServer(t, cfg, [][]string{{"test-key"}})
	firstRelease, err := s.routeFor("m").providers.reserve(context.Background())
	if err != nil || firstRelease == nil {
		t.Fatal("could not acquire first slot")
	}
	acquired := make(chan struct{})
	var secondRelease func()
	go func() {
		release, acquireErr := s.routeFor("m").providers.reserve(context.Background())
		if acquireErr == nil {
			secondRelease = release
			close(acquired)
		}
	}()
	select {
	case <-acquired:
		t.Fatal("second request exceeded per-key concurrency")
	case <-time.After(30 * time.Millisecond):
	}
	firstRelease()
	select {
	case <-acquired:
	case <-time.After(time.Second):
		t.Fatal("waiting request did not resume after capacity was released")
	}
	secondRelease()
}

func TestProviderHotReloadConfigAndKeys(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]interface{}
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Error(err)
		}
		reasoning, _ := payload["reasoning"].(map[string]interface{})
		if reasoning["effort"] != "xhigh" {
			t.Errorf("configured reasoning effort missing: %v", payload["reasoning"])
		}
		_, _ = io.WriteString(w, tPoolSSE)
	}))
	defer upstream.Close()
	dir := t.TempDir()
	configPath := filepath.Join(dir, "config.yaml")
	key1, key2 := filepath.Join(dir, "keys-1.json"), filepath.Join(dir, "keys-2.json")
	writeKeys := func(path, key string) {
		t.Helper()
		data, _ := json.Marshal(map[string]interface{}{"keys": []interface{}{
			map[string]interface{}{"key": key, "enabled": true, "max_concurrent": 1},
			map[string]interface{}{"key": "disabled-key", "enabled": false, "max_concurrent": 5},
		}})
		if err := os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
	}
	writeKeys(key1, "first-key")
	writeKeys(key2, "second-key")
	writeConfig := func(name, keyPath, modelName string, enabled bool) {
		t.Helper()
		yaml := fmt.Sprintf(`fallback_enabled: false
forced_model: astra-xhigh
models:
  - id: astra-xhigh
    name: "%s"
    owned_by: openai
    group: Astra
    reasoning_effort: xhigh
    enabled: %t
providers:
  - name: %s
    upstream: %s
    key_json_file: "%s"
    models:
      - astra-xhigh
    enabled: true
    priority: 0
    max_concurrent: 1
    max_concurrent_total: 2
    turn_limit: false
`, modelName, enabled, name, upstream.URL, keyPath)
		if err := os.WriteFile(configPath, []byte(yaml), 0600); err != nil {
			t.Fatal(err)
		}
	}
	writeConfig("primary", key1, "GPT-6.3 Astra xhigh（无限制）", true)
	cfg, err := loadConfig(configPath)
	if err != nil {
		t.Fatal(err)
	}
	s := &server{cfg: cfg, configPath: configPath, apiKeys: newKeyPool([]string{"test-gpt"}, 0), windows: map[string]*sessionWindow{}, httpClient: upstream.Client()}
	if err := s.initProvidersChecked(); err != nil {
		t.Fatal(err)
	}
	if len(s.providers) != 1 || s.providers[0].keys.size() != 1 || s.providers[0].cfg.TurnLimit {
		t.Fatalf("key/model passthrough configuration was not applied: providers=%d", len(s.providers))
	}
	if result := tKeyPoolRequest(s, "/v1/responses", "astra-xhigh", false); result.Code != http.StatusOK {
		t.Fatalf("initial provider call failed: %d %s", result.Code, result.Body.String())
	}
	writeConfig("backup", key2, "GPT-6.3 Astra xhigh（可能路由）", true)
	s.reloadProvidersIfChanged()
	if got := s.currentProviderSnapshot().providers[0]; got.cfg.Name != "backup" || got.keys.size() != 1 || got.keys.keys[0] != "second-key" {
		t.Fatalf("hot config/key reload did not replace provider: %#v", got.cfg)
	}
	w := httptest.NewRecorder()
	s.handleModels(w, httptest.NewRequest(http.MethodGet, "/v1/models", nil), nil)
	if !strings.Contains(w.Body.String(), "GPT-6.3 Astra xhigh（可能路由）") {
		t.Fatal("hot model metadata did not reload")
	}
	writeConfig("backup", key2, "GPT-6.3 Astra xhigh（可能路由）", false)
	s.reloadProvidersIfChanged()
	if !s.routeFor("astra-xhigh").disabled {
		t.Fatal("disabled model remained routable")
	}
}

func TestProviderRoutingAndModels(t *testing.T) {
	var legacy, deep atomic.Int32
	var forwarded atomic.Value
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		legacy.Add(1)
		var payload struct{ Model string }
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Error(err)
		}
		forwarded.Store(payload.Model)
		if r.Header.Get("Authorization") != "Bearer test-gpt" && r.Header.Get("Authorization") != "Bearer test-claude" {
			t.Error("wrong legacy credentials")
		}
		_, _ = io.WriteString(w, tPoolSSE)
	}))
	defer upstream.Close()
	providerUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		deep.Add(1)
		var payload map[string]interface{}
		_ = json.NewDecoder(r.Body).Decode(&payload)
		if payload["model"] != "test-upstream-model" || r.URL.Path != "/v1/responses" {
			t.Errorf("provider model/path mapping lost: %v %s", payload["model"], r.URL.Path)
		}
		_, _ = io.WriteString(w, tPoolSSE)
	}))
	defer providerUpstream.Close()
	cfg := defaultConfig()
	cfg.Upstream = upstream.URL
	cfg.ClaudeModels = append(cfg.ClaudeModels, "codex-auto-review")
	cfg.Providers = []providerConfig{tProviderConfig("deepseek", providerUpstream.URL+"/v1/", "responses", false, "deepseek-v4.1-flash", "claude-explicit", "gpt-6"),
		tProviderConfig("other", providerUpstream.URL, "responses", false, "deepseek-v4.1-flash", "other-model")}
	cfg.Providers[0].UpstreamModel = "test-upstream-model"
	s := tProviderServer(t, cfg, [][]string{{"test-deep"}, {"test-other"}})
	if !s.routeFor("codex-auto-review").claude {
		t.Fatal("configured Claude model lost priority over the codex- prefix")
	}
	cases := []struct{ requested, want string }{
		{"", cfg.ForcedModel},
		{"gpt-test", "gpt-test"},
		{"gpt-5.4-mini", "gpt-5.4-mini"},
		{"deepseek-v4.1-flash-extra", cfg.ForcedModel},
		{"DeepSeek-v4.1-flash", cfg.ForcedModel},
		{"claude-test", "claude-test"},
	}
	paths := []string{"/v1/responses", "/v1/chat/completions", "/v1/messages"}
	for _, tc := range cases {
		for _, path := range paths {
			result := tKeyPoolRequest(s, path, tc.requested, false)
			if got := forwarded.Load(); result.Code != 200 || got != tc.want {
				t.Fatalf("%s model %q: status %d, forwarded %v, want %q", path, tc.requested, result.Code, got, tc.want)
			}
		}
	}
	if int(legacy.Load()) != len(cases)*len(paths) || deep.Load() != 0 {
		t.Fatal("default, unmatched or Claude request reached DeepSeek")
	}
	for i, model := range []string{"deepseek-v4.1-flash", "claude-explicit", "gpt-6"} {
		result := tKeyPoolRequest(s, "/v1/responses", model, false)
		if int(deep.Load()) != i+1 {
			t.Fatalf("explicit provider lost priority for %q", model)
		}
		if result.Code != 200 || !strings.Contains(result.Body.String(), `"model":"`+model+`"`) {
			t.Fatalf("explicit provider request failed: %d %s", result.Code, result.Body.String())
		}
	}
	w := httptest.NewRecorder()
	s.ServeHTTP(w, httptest.NewRequest("GET", "/v1/models", nil))
	var listing struct{ Data []struct{ ID string } }
	if err := json.Unmarshal(w.Body.Bytes(), &listing); err != nil {
		t.Fatal(err)
	}
	counts := map[string]int{}
	for _, model := range listing.Data {
		counts[model.ID]++
	}
	for _, model := range []string{cfg.ForcedModel, "gpt-6", "codex-auto-review", cfg.ClaudeModels[0], "deepseek-v4.1-flash", "other-model", "claude-explicit"} {
		if counts[model] != 1 {
			t.Fatalf("model listing missing or duplicated %s: %v", model, counts)
		}
	}
	// GPT 额度失败不会自动降级为不同模型的 DeepSeek。
	s.httpClient = &http.Client{Transport: tRoundTripper(func(r *http.Request) (*http.Response, error) {
		if r.URL.Host != strings.TrimPrefix(upstream.URL, "http://") {
			t.Error("GPT failure silently fell back to a provider")
		}
		return &http.Response{StatusCode: 429, Body: io.NopCloser(strings.NewReader("test quota")), Header: http.Header{}}, nil
	})}
	if result := tKeyPoolRequest(s, "/v1/responses", "", false); result.Code != 429 {
		t.Fatalf("GPT failure status = %d", result.Code)
	}
}

func TestProviderEmptyPool(t *testing.T) {
	cfg := defaultConfig()
	cfg.Providers = []providerConfig{tProviderConfig("empty", "https://example.invalid/v1", "chat", false, "deepseek-test")}
	s := tProviderServer(t, cfg, [][]string{nil})
	s.httpClient.Transport = tRoundTripper(func(*http.Request) (*http.Response, error) {
		t.Error("disabled provider accessed upstream")
		return nil, errors.New("unexpected")
	})
	for _, path := range []string{"/v1/responses", "/v1/chat/completions", "/v1/messages"} {
		if result := tKeyPoolRequest(s, path, "deepseek-test", false); result.Code != 503 {
			t.Fatalf("empty provider must return 503: %s %d", path, result.Code)
		}
	}
}

func TestProviderErrorBodyPreserved(t *testing.T) {
	for _, style := range []string{"responses", "chat"} {
		for _, status := range []int{http.StatusBadRequest, http.StatusTooManyRequests} {
			t.Run(fmt.Sprintf("%s/%d", style, status), func(t *testing.T) {
				const rawError = " \n{\"error\":{\"message\":\"test quota exhausted\"}}\r\n\t"
				var calls atomic.Int32
				upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					calls.Add(1)
					w.WriteHeader(status)
					_, _ = io.WriteString(w, rawError)
				}))
				defer upstream.Close()
				cfg := defaultConfig()
				cfg.KeyCooldownSeconds = 0
				cfg.Providers = []providerConfig{tProviderConfig("test", upstream.URL, style, false, "test-model")}
				cfg.Providers[0].SiteCooldownConfigured = true
				s := tProviderServer(t, cfg, [][]string{{"test-a", "test-b"}})
				for _, path := range []string{"/v1/responses", "/v1/chat/completions", "/v1/messages"} {
					result := tKeyPoolRequest(s, path, "test-model", false)
					var response struct {
						Error struct{ Message string }
					}
					if err := json.Unmarshal(result.Body.Bytes(), &response); err != nil {
						t.Fatal(err)
					}
					if result.Code != status || response.Error.Message != rawError {
						t.Fatalf("%s: status=%d; provider error body changed: %q", path, result.Code, response.Error.Message)
					}
				}
				if calls.Load() != 6 {
					t.Fatalf("quota failure must try each key exactly once per request; got %d calls", calls.Load())
				}
			})
		}
	}
}

func TestProviderRoundRobinFailover(t *testing.T) {
	var mu sync.Mutex
	var calls []string
	fail := atomic.Bool{}
	allFail := atomic.Bool{}
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth := r.Header.Get("Authorization")
		mu.Lock()
		calls = append(calls, auth)
		mu.Unlock()
		if allFail.Load() || (fail.Load() && auth != "Bearer test-b1") {
			w.WriteHeader(429)
			_, _ = io.WriteString(w, "test quota "+auth)
			return
		}
		_, _ = io.WriteString(w, tPoolSSE)
	})
	upstream := httptest.NewServer(handler)
	defer upstream.Close()
	backup := httptest.NewServer(handler)
	defer backup.Close()
	cfg := defaultConfig()
	cfg.Providers = []providerConfig{tProviderConfig("a", upstream.URL, "responses", false, "shared", "alias"), tProviderConfig("b", backup.URL+"/v1", "responses", false, "shared")}
	s := tProviderServer(t, cfg, [][]string{{"test-a1", "test-a2"}, {"test-b1"}})
	for i := 0; i < 6; i++ {
		if result := tKeyPoolRequest(s, "/v1/responses", "shared", false); result.Code != 200 {
			t.Fatal(result.Body.String())
		}
	}
	want := []string{"Bearer test-a1", "Bearer test-a2", "Bearer test-b1", "Bearer test-a1", "Bearer test-a2", "Bearer test-b1"}
	if !reflect.DeepEqual(calls, want) {
		t.Fatalf("provider x key rotation = %v", calls)
	}
	fail.Store(true)
	calls = nil
	if result := tKeyPoolRequest(s, "/v1/responses", "shared", false); result.Code != 200 || !strings.Contains(result.Body.String(), "ok") {
		t.Fatalf("provider failover failed: %d %s", result.Code, result.Body.String())
	}
	if !reflect.DeepEqual(calls, []string{"Bearer test-a1", "Bearer test-b1"}) {
		t.Fatalf("failover order = %v", calls)
	}
	if got := s.routeFor("shared").provider().cfg.Name; got != "b" {
		t.Fatal("failed provider keys not cooled down")
	}
	// 别名与主模型共享同一个 provider 密钥冷却。
	if i := s.routeFor("alias").providers.index; i >= 0 {
		t.Fatal("all-cooling alias must wait rather than probe a cooled key")
	}
	allFail.Store(true)
	calls = nil
	result := tKeyPoolRequest(s, "/v1/responses", "shared", false)
	if result.Code != 429 || len(calls) != 1 || !strings.Contains(result.Body.String(), calls[0]) {
		t.Fatalf("exhaustion must return last error after each candidate once: %d %v %s", result.Code, calls, result.Body.String())
	}
}

func TestProviderConcurrentDistribution(t *testing.T) {
	var counts [3]atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		i, _ := strconv.Atoi(strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer test-"))
		if i < 0 || i >= len(counts) {
			t.Error("bad test credentials")
			return
		}
		counts[i].Add(1)
		_, _ = io.WriteString(w, tPoolSSE)
	}))
	defer upstream.Close()
	cfg := defaultConfig()
	cfg.Providers = []providerConfig{tProviderConfig("a", upstream.URL, "responses", false, "shared"), tProviderConfig("b", upstream.URL, "responses", false, "shared")}
	s := tProviderServer(t, cfg, [][]string{{"test-0", "test-1"}, {"test-2"}})
	var wg sync.WaitGroup
	for i := 0; i < 60; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if r := tKeyPoolRequest(s, "/v1/responses", "shared", false); r.Code != 200 {
				t.Errorf("request: %d", r.Code)
			}
		}()
	}
	wg.Wait()
	for i := range counts {
		if counts[i].Load() != 20 {
			t.Errorf("candidate %d count = %d", i, counts[i].Load())
		}
	}
}

func tProviderHistory() []interface{} {
	input := []interface{}{}
	for i := 0; i < 100; i++ {
		input = append(input, map[string]interface{}{"type": "message", "role": "user", "content": "question"},
			map[string]interface{}{"type": "message", "role": "assistant", "content": "answer"})
	}
	return append(input, map[string]interface{}{"type": "function_call_output", "call_id": "test-call", "output": "encrypted_content: " + strings.Repeat("A", 300), "encrypted_content": "test-sealed"})
}

func TestProviderTurnPolicies(t *testing.T) {
	for _, style := range []string{"responses", "chat"} {
		for _, limited := range []bool{false, true} {
			for _, path := range []string{"/v1/responses", "/v1/chat/completions", "/v1/messages"} {
				for _, stream := range []bool{false, true} {
					t.Run(fmt.Sprintf("%s/limited=%t%s/stream=%t", style, limited, path, stream), func(t *testing.T) {
						var received map[string]interface{}
						var headers http.Header
						var actualPath string
						upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
							_ = json.NewDecoder(r.Body).Decode(&received)
							headers, actualPath = r.Header.Clone(), r.URL.Path
							if style == "chat" {
								_, _ = io.WriteString(w, tChatSSE)
							} else {
								_, _ = io.WriteString(w, tPoolSSE)
							}
						}))
						defer upstream.Close()
						cfg := defaultConfig()
						cfg.HeaderReplacement = true // 显式验证旧版 provider 指纹策略。
						cfg.Providers = []providerConfig{tProviderConfig("deepseek", upstream.URL+"/v1/", style, limited, "deepseek-test")}
						cfg.Providers[0].Headers = map[string]string{"X-Test-Provider": "test-value"}
						s := tProviderServer(t, cfg, [][]string{{"test-provider"}})
						input := tProviderHistory()
						request := map[string]interface{}{"model": "deepseek-test", "stream": stream, "input": input, "prompt_cache_key": "test-client", "conversation_id": "test-conversation", "previous_response_id": "test-previous"}
						messages := []interface{}{}
						for _, raw := range input[:len(input)-1] {
							m := raw.(map[string]interface{})
							messages = append(messages, map[string]interface{}{"role": m["role"], "content": m["content"]})
						}
						request["messages"] = messages
						data, _ := json.Marshal(request)
						result := httptest.NewRecorder()
						s.ServeHTTP(result, httptest.NewRequest("POST", path, bytes.NewReader(data)))
						if result.Code != 200 || !strings.Contains(result.Body.String(), "ok") {
							t.Fatalf("request failed: %d %s", result.Code, result.Body.String())
						}
						if actualPath != strings.TrimPrefix(providerURL(upstream.URL, style), upstream.URL) || headers.Get("X-Test-Provider") != "test-value" {
							t.Fatal("path/header configuration lost")
						}
						for _, field := range []string{"conversation_id", "previous_response_id"} {
							if _, ok := received[field]; ok {
								t.Errorf("unsupported state field %s leaked", field)
							}
						}
						encoded, _ := json.Marshal(received)
						if strings.Contains(string(encoded), ccIdentitySentence) {
							t.Fatal("provider acquired Claude identity")
						}
						if !limited {
							for _, key := range []string{"X-Session-Id", "X-Client-Request-Id", "OpenAI-Beta", "originator", "version", "x-app", "anthropic-version"} {
								if headers.Get(key) != "" {
									t.Errorf("unlimited provider received %s", key)
								}
							}
							if strings.Contains(headers.Get("User-Agent"), "codex") || len(s.windows) != 0 || received["prompt_cache_key"] != nil || strings.Contains(string(encoded), "[历史块") {
								t.Fatal("unlimited provider got GPT policy")
							}
							if path == "/v1/responses" && !strings.Contains(string(encoded), strings.Repeat("A", 300)) {
								t.Fatal("unlimited provider tool output changed")
							}
						} else {
							if headers.Get("X-Session-Id") == "" || received["prompt_cache_key"] == nil || len(s.windows) != 1 || !strings.Contains(string(encoded), "[历史块") || headers.Get("originator") == "" {
								t.Fatal("limited provider did not inherit GPT window/merge policy")
							}
						}
					})
				}
			}
		}
	}
}

func TestProviderNoRecoveryWhenUnlimited(t *testing.T) {
	for _, event := range []bool{false, true} {
		for _, stream := range []bool{false, true} {
			for _, kind := range []string{"session_limit", "session_turn_limit_exceeded", "invalid_encrypted_content"} {
				for _, path := range []string{"/v1/responses", "/v1/chat/completions", "/v1/messages"} {
					t.Run(fmt.Sprintf("%s%s/event=%t/stream=%t", kind, path, event, stream), func(t *testing.T) {
						var calls atomic.Int32
						upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
							calls.Add(1)
							if event {
								_, _ = fmt.Fprintf(w, "data: {\"type\":\"error\",\"error\":{\"message\":%q}}\n\n", kind)
							} else {
								w.WriteHeader(400)
								_, _ = io.WriteString(w, kind)
							}
						}))
						defer upstream.Close()
						cfg := defaultConfig()
						cfg.ProactiveMergeRuns, cfg.ProactiveMergeItems = 0, 0
						cfg.Providers = []providerConfig{tProviderConfig("deepseek", upstream.URL, "responses", false, "deepseek-test")}
						s := tProviderServer(t, cfg, [][]string{{"test-a", "test-b"}})
						req := map[string]interface{}{"model": "deepseek-test", "input": tProviderHistory(), "stream": stream, "messages": []interface{}{map[string]interface{}{"role": "user", "content": "hello"}}}
						data, _ := json.Marshal(req)
						result := httptest.NewRecorder()
						s.ServeHTTP(result, httptest.NewRequest("POST", path, bytes.NewReader(data)))
						if calls.Load() != 1 || len(s.windows) != 0 {
							t.Fatalf("unlimited request retried or created window: %d %d", calls.Load(), len(s.windows))
						}
						if !event && (result.Code != 400 || !strings.Contains(result.Body.String(), kind)) {
							t.Fatal("HTTP error not preserved")
						}
						if event && !stream && result.Code != 502 {
							t.Fatal("error stream masqueraded as successful collected response")
						}
					})
				}
			}
		}
	}
}

func TestProviderMixedPolicyFailover(t *testing.T) {
	for _, firstLimited := range []bool{false, true} {
		t.Run(fmt.Sprint(firstLimited), func(t *testing.T) {
			var calls atomic.Int32
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				n := calls.Add(1)
				var payload map[string]interface{}
				_ = json.NewDecoder(r.Body).Decode(&payload)
				limited := firstLimited
				if n > 1 {
					limited = !firstLimited
				}
				data, _ := json.Marshal(payload)
				if limited != strings.Contains(string(data), "[历史块") || limited != (r.Header.Get("X-Session-Id") != "") {
					t.Error("candidate inherited another provider's policy")
				}
				wantOriginator := ""
				if limited {
					wantOriginator = "test-client"
				}
				if r.Header.Get("originator") != wantOriginator {
					t.Error("client header forwarding did not follow the current provider's turn_limit")
				}
				if !limited && !strings.Contains(string(data), strings.Repeat("A", 300)) {
					t.Error("failover lost original tool output")
				}
				if n == 1 {
					w.WriteHeader(429)
					_, _ = io.WriteString(w, "test rate limit")
					return
				}
				_, _ = io.WriteString(w, tPoolSSE)
			}))
			defer upstream.Close()
			cfg := defaultConfig()
			cfg.Providers = []providerConfig{tProviderConfig("a", upstream.URL, "responses", firstLimited, "shared"), tProviderConfig("b", upstream.URL, "responses", !firstLimited, "shared")}
			s := tProviderServer(t, cfg, [][]string{{"test-a"}, {"test-b"}})
			data, _ := json.Marshal(map[string]interface{}{"model": "shared", "input": tProviderHistory()})
			result := httptest.NewRecorder()
			req := httptest.NewRequest("POST", "/v1/responses", bytes.NewReader(data))
			req.Header.Set("originator", "test-client")
			s.ServeHTTP(result, req)
			if result.Code != 200 || calls.Load() != 2 {
				t.Fatal("mixed policy failover did not succeed")
			}
		})
	}
}

const tChatSSE = "data: {\"id\":\"chatcmpl-test\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n" +
	"data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
	"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":3,\"total_tokens\":10}}\n\n" +
	"data: [DONE]\n\n"

func tChatToolsSSE() string {
	chunks := []interface{}{
		map[string]interface{}{"id": "chatcmpl-tools", "choices": []interface{}{map[string]interface{}{"index": 0, "delta": map[string]interface{}{"content": "ok", "tool_calls": []interface{}{
			map[string]interface{}{"index": 0, "id": "call_", "function": map[string]interface{}{"name": "look", "arguments": `{"q":`}},
			map[string]interface{}{"index": 1, "id": "second_", "function": map[string]interface{}{"name": "other", "arguments": `{`}},
		}}}}},
		map[string]interface{}{"choices": []interface{}{map[string]interface{}{"index": 0, "delta": map[string]interface{}{"tool_calls": []interface{}{
			map[string]interface{}{"index": 1, "id": "id", "function": map[string]interface{}{"name": "_tool", "arguments": `}`}},
			map[string]interface{}{"index": 0, "id": "id", "function": map[string]interface{}{"name": "up", "arguments": `"hello"}`}},
		}}}}},
		map[string]interface{}{"choices": []interface{}{map[string]interface{}{"index": 0, "delta": map[string]interface{}{}, "finish_reason": "tool_calls"}}},
		map[string]interface{}{"choices": []interface{}{}, "usage": map[string]interface{}{"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10, "prompt_tokens_details": map[string]interface{}{"cached_tokens": 2}}},
	}
	var out strings.Builder
	for _, chunk := range chunks {
		data, _ := json.Marshal(chunk)
		fmt.Fprintf(&out, "data: %s\r\n\r\n", data)
	}
	out.WriteString("data: [DONE]\r\n\r\n")
	return out.String()
}

func TestChatProviderRequestTranslation(t *testing.T) {
	var actual map[string]interface{}
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&actual)
		if r.URL.Path != "/v1/chat/completions" {
			t.Error(r.URL.Path)
		}
		_, _ = io.WriteString(w, tChatSSE)
	}))
	defer upstream.Close()
	cfg := defaultConfig()
	cfg.Providers = []providerConfig{tProviderConfig("deepseek", upstream.URL+"/v1", "chat", false, "deepseek-test")}
	cfg.Providers[0].UpstreamModel = "test-real-model"
	s := tProviderServer(t, cfg, [][]string{{"test-chat"}})
	payload := map[string]interface{}{"model": "deepseek-test", "instructions": "test instructions", "max_output_tokens": 123, "temperature": 0.25, "top_p": 0.8,
		"tools":       []interface{}{map[string]interface{}{"type": "function", "name": "lookup", "description": "test", "parameters": map[string]interface{}{"type": "object"}, "strict": true}},
		"tool_choice": map[string]interface{}{"type": "function", "name": "lookup"},
		"input": []interface{}{
			map[string]interface{}{"role": "developer", "content": "developer text"},
			map[string]interface{}{"role": "user", "content": []interface{}{map[string]interface{}{"type": "input_text", "text": "hello"}, map[string]interface{}{"type": "input_image", "image_url": "https://example.invalid/image", "detail": "low"}}},
			map[string]interface{}{"role": "assistant", "content": []interface{}{map[string]interface{}{"type": "output_text", "text": "checking"}}},
			map[string]interface{}{"type": "function_call", "call_id": "call_test", "name": "lookup", "arguments": `{"q":"hello"}`},
			map[string]interface{}{"type": "function_call_output", "call_id": "call_test", "output": "encrypted_content: " + strings.Repeat("A", 300), "encrypted_content": "test-sealed"},
		}}
	data, _ := json.Marshal(payload)
	result := httptest.NewRecorder()
	s.ServeHTTP(result, httptest.NewRequest("POST", "/v1/responses", bytes.NewReader(data)))
	if result.Code != 200 {
		t.Fatalf("translation failed: %d %s", result.Code, result.Body.String())
	}
	if actual["model"] != "test-real-model" || actual["max_tokens"] != float64(123) || actual["temperature"] != 0.25 || actual["top_p"] != 0.8 || actual["stream"] != true {
		t.Fatalf("chat parameters lost: %v", actual)
	}
	for _, field := range []string{"input", "instructions", "store", "max_output_tokens", "prompt_cache_key"} {
		if actual[field] != nil {
			t.Errorf("responses-only field %s forwarded", field)
		}
	}
	messages := actual["messages"].([]interface{})
	if len(messages) != 5 || messages[0].(map[string]interface{})["content"] != "test instructions" || messages[1].(map[string]interface{})["role"] != "developer" {
		t.Fatalf("system/developer ordering changed: %v", messages)
	}
	image := messages[2].(map[string]interface{})["content"].([]interface{})[1].(map[string]interface{})["image_url"].(map[string]interface{})
	if image["url"] != "https://example.invalid/image" || image["detail"] != "low" {
		t.Fatal("image translation lost fields")
	}
	tool := messages[3].(map[string]interface{})["tool_calls"].([]interface{})[0].(map[string]interface{})
	if tool["id"] != "call_test" || tool["function"].(map[string]interface{})["arguments"] != `{"q":"hello"}` {
		t.Fatal("assistant tool call lost")
	}
	output := messages[4].(map[string]interface{})
	if output["role"] != "tool" || output["tool_call_id"] != "call_test" || output["content"] != "encrypted_content: "+strings.Repeat("A", 300) {
		t.Fatal("tool output modified")
	}
	fn := actual["tools"].([]interface{})[0].(map[string]interface{})["function"].(map[string]interface{})
	if fn["name"] != "lookup" || fn["strict"] != true || actual["tool_choice"].(map[string]interface{})["function"].(map[string]interface{})["name"] != "lookup" {
		t.Fatal("tool definitions/choice lost")
	}
}

func TestChatProviderAllEntrypoints(t *testing.T) {
	for _, path := range []string{"/v1/responses", "/v1/chat/completions", "/v1/messages"} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%t", path, stream), func(t *testing.T) {
				upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { _, _ = io.WriteString(w, tChatToolsSSE()) }))
				defer upstream.Close()
				cfg := defaultConfig()
				cfg.Providers = []providerConfig{tProviderConfig("deepseek", upstream.URL, "chat", false, "deepseek-test")}
				s := tProviderServer(t, cfg, [][]string{{"test-chat"}})
				result := tKeyPoolRequest(s, path, "deepseek-test", stream)
				if result.Code != 200 || !strings.Contains(result.Body.String(), "ok") {
					t.Fatalf("request failed: %d %s", result.Code, result.Body.String())
				}
				if !strings.Contains(result.Body.String(), "lookup") || !strings.Contains(result.Body.String(), "call_id") || !strings.Contains(result.Body.String(), "other_tool") {
					t.Fatalf("fragmented tools not delivered: %s", result.Body.String())
				}
				if stream {
					events, err := collectEvents(context.Background(), io.NopCloser(strings.NewReader(result.Body.String())))
					if err != nil {
						t.Fatal(err)
					}
					switch path {
					case "/v1/responses":
						if len(events) == 0 || events[len(events)-1]["type"] != "response.completed" {
							t.Fatal("responses terminal event missing")
						}
					case "/v1/chat/completions":
						last := events[len(events)-1]
						if last["usage"].(map[string]interface{})["total_tokens"] != float64(10) || last["choices"].([]interface{})[0].(map[string]interface{})["finish_reason"] != "tool_calls" {
							t.Fatal("chat stream finish/usage lost")
						}
					case "/v1/messages":
						if events[0]["type"] != "message_start" || events[len(events)-1]["type"] != "message_stop" {
							t.Fatal("Anthropic lifecycle missing")
						}
						found := false
						for _, event := range events {
							if event["type"] == "message_delta" {
								found = event["usage"].(map[string]interface{})["output_tokens"] == float64(3) && event["delta"].(map[string]interface{})["stop_reason"] == "tool_use"
							}
						}
						if !found {
							t.Fatal("Anthropic stream stop/usage lost")
						}
					}
				}
				if !stream {
					var response map[string]interface{}
					if err := json.Unmarshal(result.Body.Bytes(), &response); err != nil {
						t.Fatal(err)
					}
					usage := response["usage"].(map[string]interface{})
					if path == "/v1/chat/completions" {
						if usage["prompt_tokens"] != float64(7) || usage["completion_tokens"] != float64(3) {
							t.Fatal("chat usage mapping failed")
						}
					} else {
						if usage["input_tokens"] != float64(7) || usage["output_tokens"] != float64(3) {
							t.Fatal("usage mapping failed")
						}
					}
				}
			})
		}
	}
}

func TestChatStreamEventsAndFailure(t *testing.T) {
	body := translateChatStream(context.Background(), io.NopCloser(strings.NewReader(tChatToolsSSE())), "test-alias")
	events, err := collectEvents(context.Background(), body)
	if err != nil {
		t.Fatal(err)
	}
	if events[0]["type"] != "response.created" || events[len(events)-1]["type"] != "response.completed" {
		t.Fatal("missing lifecycle events")
	}
	deltas := map[string]string{}
	var tools []map[string]interface{}
	for _, event := range events {
		if event["type"] == "response.function_call_arguments.delta" {
			deltas[event["item_id"].(string)] += event["delta"].(string)
		}
		if event["type"] == "response.output_item.done" {
			if item := event["item"].(map[string]interface{}); item["type"] == "function_call" {
				tools = append(tools, item)
			}
		}
	}
	if len(tools) != 2 || tools[0]["call_id"] != "call_id" || tools[0]["name"] != "lookup" || tools[0]["arguments"] != `{"q":"hello"}` || tools[1]["call_id"] != "second_id" || tools[1]["name"] != "other_tool" || tools[1]["arguments"] != "{}" {
		t.Fatalf("tools not reassembled: %v", tools)
	}
	for _, tool := range tools {
		if deltas[tool["id"].(string)] != tool["arguments"] {
			t.Fatal("argument deltas do not match completed tool")
		}
	}
	final := events[len(events)-1]["response"].(map[string]interface{})
	if final["model"] != "test-alias" || len(final["output"].([]interface{})) != 3 || final["usage"].(map[string]interface{})["input_tokens_details"].(map[string]interface{})["cached_tokens"] != float64(2) {
		t.Fatal("completed output/usage missing")
	}
	for _, input := range []string{"data: not-json\n\n", "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"}}]}\n\n", "data: [DONE]\n\n"} {
		_, err := collectEvents(context.Background(), translateChatStream(context.Background(), io.NopCloser(strings.NewReader(input)), "test"))
		if err == nil {
			t.Fatal("invalid/truncated chat stream accepted as completed")
		}
	}
	events, err = collectEvents(context.Background(), translateChatStream(context.Background(), io.NopCloser(strings.NewReader("data: {\"error\":{\"message\":\"test-error\"}}\n\n")), "test"))
	if err != nil || findRealErrorEvent(events) == nil || events[len(events)-1]["type"] == "response.completed" {
		t.Fatal("chat SSE error converted to success")
	}
	// 无 usage、无 [DONE] 但已收到 finish_reason 时允许正常 EOF。
	events, err = collectEvents(context.Background(), translateChatStream(context.Background(), io.NopCloser(strings.NewReader("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n")), "test"))
	if err != nil || events[len(events)-1]["type"] != "response.completed" {
		t.Fatal("valid finish without optional usage/DONE was rejected")
	}
}

func TestChatStreamCustomReturnAndLength(t *testing.T) {
	custom := map[string]bool{"lookup": true}
	data := strings.ReplaceAll(tChatToolsSSE(), `\"q\":`, `\"input\":`)
	// 第一把工具是 custom，第二把仍是普通 function，不能互相污染。
	events, err := collectEvents(context.Background(), translateChatStream(context.Background(), io.NopCloser(strings.NewReader(data)), "test", custom))
	if err != nil {
		t.Fatal(err)
	}
	var item map[string]interface{}
	for _, event := range events {
		if event["type"] == "response.output_item.done" {
			if m := event["item"].(map[string]interface{}); m["type"] == "custom_tool_call" {
				item = m
			}
		}
	}
	if item == nil || item["name"] != "lookup" || item["input"] != "hello" {
		t.Fatal("chat custom function result not unwrapped to custom_tool_call")
	}
	for _, reason := range []string{"length", "content_filter"} {
		input := fmt.Sprintf("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"},\"finish_reason\":%q}]}\n\ndata: [DONE]\n\n", reason)
		events, err := collectEvents(context.Background(), translateChatStream(context.Background(), io.NopCloser(strings.NewReader(input)), "test"))
		if err != nil || events[len(events)-1]["type"] != "response.incomplete" {
			t.Fatal("length/filter reported as completed")
		}
	}
}

func TestChatStreamCloseAndActivity(t *testing.T) {
	reader, writer := io.Pipe()
	defer writer.Close()
	adapter := translateChatStream(context.Background(), reader, "test")
	done := make(chan error, 1)
	go func() { _, err := adapter.Read(make([]byte, 1024)); done <- err }()
	_ = adapter.Close()
	select {
	case err := <-done:
		if err == nil {
			t.Fatal("Close failed to interrupt read")
		}
	case <-time.After(time.Second):
		t.Fatal("chat stream read leaked after Close")
	}

	reader, writer = io.Pipe()
	defer reader.Close()
	defer writer.Close()
	adapter = translateChatStream(context.Background(), reader, "test")
	first := "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call\",\"function\":{\"name\":\"test\",\"arguments\":\"{\"}}]}}]}\n\n"
	writeDone := make(chan error, 1)
	go func() { _, err := io.WriteString(writer, first); writeDone <- err }()
	buffer := make([]byte, 8192)
	if _, err := adapter.Read(buffer); err != nil {
		t.Fatal(err)
	}
	if err := <-writeDone; err != nil {
		t.Fatal(err)
	}
	go func() {
		_, err := io.WriteString(writer, "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"}\"}}]}}]}\n\n")
		writeDone <- err
	}()
	readDone := make(chan string, 1)
	go func() { n, _ := adapter.Read(buffer); readDone <- string(buffer[:n]) }()
	select {
	case activity := <-readDone:
		if !strings.Contains(activity, ": upstream") {
			t.Fatal("buffered tool chunk failed to signal activity")
		}
	case <-time.After(time.Second):
		_ = adapter.Close()
		t.Fatal("tool-only chunk blocked instead of signaling activity")
	}
	if err := <-writeDone; err != nil {
		t.Fatal(err)
	}
	_ = adapter.Close()
}

func TestChatStreamBoundaries(t *testing.T) {
	// 网络包可在任意 UTF-8 字节处拆开；SSE data 多行、CRLF 与注释都不能改正文。
	reader, writer := io.Pipe()
	data := ": ping\r\n\r\ndata: {\"choices\":\r\ndata: [{\"index\":0,\"delta\":{\"content\":\"你好\"},\"finish_reason\":\"stop\"}]}\r\n\r\ndata: [DONE]\r\n\r\n"
	writeDone := make(chan error, 1)
	go func() {
		defer writer.Close()
		for _, b := range []byte(data) {
			if _, err := writer.Write([]byte{b}); err != nil {
				writeDone <- err
				return
			}
		}
		writeDone <- nil
	}()
	events, err := collectEvents(context.Background(), translateChatStream(context.Background(), reader, "test"))
	if err != nil {
		t.Fatal(err)
	}
	if err := <-writeDone; err != nil {
		t.Fatal(err)
	}
	text := ""
	for _, event := range events {
		if event["type"] == "response.output_text.delta" {
			text += event["delta"].(string)
		}
	}
	if text != "你好" {
		t.Fatalf("fragmented UTF-8 lost: %q", text)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := translateChatStream(ctx, io.NopCloser(strings.NewReader(tChatSSE)), "test").Read(make([]byte, 1)); !errors.Is(err, context.Canceled) {
		t.Fatal("cancelled adapter kept reading")
	}
}

func TestProviderMissingInvalidAndLegacyKeys(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer test-legacy" {
			t.Error("provider borrowed legacy GPT/Claude keys")
		}
		_, _ = io.WriteString(w, tPoolSSE)
	}))
	defer upstream.Close()
	dir := t.TempDir()
	valid, invalid := filepath.Join(dir, "valid.json"), filepath.Join(dir, "invalid.json")
	if err := os.WriteFile(valid, []byte(`{"key":" test-legacy ","keys":["test-legacy"," "]}`), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(invalid, []byte(`{"test-private-fragment":`), 0600); err != nil {
		t.Fatal(err)
	}
	cfg := defaultConfig()
	for _, path := range []string{filepath.Join(dir, "missing.json"), invalid, valid} {
		pc := tProviderConfig(fmt.Sprintf("test-%d", len(cfg.Providers)), upstream.URL, "responses", false, "shared")
		pc.KeyJSONFile = path
		cfg.Providers = append(cfg.Providers, pc)
	}
	s := &server{cfg: cfg, apiKeys: newKeyPool([]string{"test-gpt"}, 0), httpClient: upstream.Client(), windows: map[string]*sessionWindow{}}
	logs := tCaptureKeyLogs(t, s.initProviders)
	if strings.Contains(logs, "test-private-fragment") || strings.Contains(logs, "test-legacy") {
		t.Fatal("provider loader logged JSON/key contents")
	}
	if len(s.providerModels["shared"].candidates) != 1 {
		t.Fatal("missing/invalid provider credentials were not excluded")
	}
	if result := tKeyPoolRequest(s, "/v1/responses", "shared", false); result.Code != 200 {
		t.Fatal(result.Body.String())
	}
}

func TestProviderCooldownAndRecovery(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { _, _ = io.WriteString(w, tPoolSSE) }))
	defer upstream.Close()
	cfg := defaultConfig()
	cfg.Providers = []providerConfig{tProviderConfig("a", upstream.URL, "responses", false, "shared", "alias"), tProviderConfig("b", upstream.URL, "responses", false, "shared")}
	s := tProviderServer(t, cfg, [][]string{{"test-a"}, {"test-b"}})
	s.providers[0].keys.failed(0)
	if s.routeFor("shared").provider().cfg.Name != "b" {
		t.Fatal("cooling key was not skipped")
	}
	s.providers[1].keys.failed(0)
	if result := tKeyPoolRequest(s, "/v1/responses", "alias", false); result.Code != http.StatusServiceUnavailable {
		t.Fatal("all-cooling pool must stop retrying cooled keys")
	}
	if s.providers[0].keys.cooldownUntil[0].IsZero() {
		t.Fatal("cooled key unexpectedly retried")
	}
	s.providers[0].keys.mu.Lock()
	s.providers[0].keys.cooldownUntil[0] = time.Now().Add(-time.Second)
	s.providers[0].keys.mu.Unlock()
	if s.routeFor("shared").provider().cfg.Name != "a" {
		t.Fatal("expired key did not rejoin")
	}
	cfg.KeyCooldownSeconds = 0
	s = tProviderServer(t, cfg, [][]string{{"test-a"}, {"test-b"}})
	s.providers[0].keys.failed(0)
	if s.routeFor("shared").provider().cfg.Name != "a" {
		t.Fatal("zero cooldown suppressed key")
	}
}

func TestProviderCrossStyleFailover(t *testing.T) {
	for _, firstChat := range []bool{false, true} {
		t.Run(fmt.Sprint(firstChat), func(t *testing.T) {
			firstStyle, secondStyle := "responses", "chat"
			if firstChat {
				firstStyle, secondStyle = secondStyle, firstStyle
			}
			var calls atomic.Int32
			makeUpstream := func(style, model string, fail bool) *httptest.Server {
				return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					calls.Add(1)
					var payload map[string]interface{}
					_ = json.NewDecoder(r.Body).Decode(&payload)
					if payload["model"] != model || (payload["messages"] != nil) != (style == "chat") || r.URL.Path != strings.TrimPrefix(providerURL("https://example.invalid/v1", style), "https://example.invalid") {
						t.Error("candidate URL/style/model was not rebuilt on failover")
					}
					if fail {
						w.WriteHeader(429)
						_, _ = io.WriteString(w, "test quota")
						return
					}
					if style == "chat" {
						_, _ = io.WriteString(w, tChatSSE)
					} else {
						_, _ = io.WriteString(w, tPoolSSE)
					}
				}))
			}
			first, second := makeUpstream(firstStyle, "test-model-a", true), makeUpstream(secondStyle, "test-model-b", false)
			defer first.Close()
			defer second.Close()
			cfg := defaultConfig()
			cfg.Providers = []providerConfig{tProviderConfig("a", first.URL, firstStyle, false, "shared"), tProviderConfig("b", second.URL+"/v1", secondStyle, false, "shared")}
			cfg.Providers[0].UpstreamModel, cfg.Providers[1].UpstreamModel = "test-model-a", "test-model-b"
			s := tProviderServer(t, cfg, [][]string{{"test-a"}, {"test-b"}})
			result := httptest.NewRecorder()
			s.ServeHTTP(result, httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{"model":"shared","input":"hello"}`)))
			if result.Code != 200 || !strings.Contains(result.Body.String(), `"model":"shared"`) || calls.Load() != 2 {
				t.Fatal("cross-style failover failed")
			}
		})
	}
}

func TestChatProviderOptionalUsage(t *testing.T) {
	for _, mode := range []string{"unsupported", "always-unsupported", "quota", "other-error", "missing-usage"} {
		t.Run(mode, func(t *testing.T) {
			var calls atomic.Int32
			var requests []map[string]interface{}
			var auth []string
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				n := calls.Add(1)
				var request map[string]interface{}
				_ = json.NewDecoder(r.Body).Decode(&request)
				requests = append(requests, request)
				auth = append(auth, r.Header.Get("Authorization"))
				switch {
				case mode == "quota":
					w.WriteHeader(429)
					_, _ = io.WriteString(w, "stream_options unsupported; rate limit")
				case mode == "other-error":
					w.WriteHeader(400)
					_, _ = io.WriteString(w, "test invalid messages")
				case mode == "always-unsupported" || mode == "unsupported" && n == 1:
					w.WriteHeader(400)
					_, _ = io.WriteString(w, `{"error":{"message":"Unsupported parameter: stream_options"}}`)
				default:
					_, _ = io.WriteString(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
				}
			}))
			defer upstream.Close()
			cfg := defaultConfig()
			cfg.Providers = []providerConfig{tProviderConfig("chat", upstream.URL, "chat", false, "test-chat")}
			s := tProviderServer(t, cfg, [][]string{{"test-a", "test-b"}})
			result := tKeyPoolRequest(s, "/v1/responses", "test-chat", false)
			switch mode {
			case "unsupported":
				if result.Code != 200 || calls.Load() != 2 || auth[0] != auth[1] || requests[0]["stream_options"] == nil || requests[1]["stream_options"] != nil {
					t.Fatalf("optional usage fallback failed: %d %d", result.Code, calls.Load())
				}
				delete(requests[0], "stream_options")
				if !reflect.DeepEqual(requests[0], requests[1]) {
					t.Fatal("capability retry changed other request fields")
				}
			case "always-unsupported":
				if result.Code != 400 || calls.Load() != 2 || auth[0] != auth[1] {
					t.Fatal("optional usage retry must be bounded")
				}
			case "quota":
				if result.Code != 429 || calls.Load() != 1 || len(auth) != 1 {
					t.Fatal("site rate limit must stop further same-site retries")
				}
			case "other-error":
				if result.Code != 400 || calls.Load() != 1 || !strings.Contains(result.Body.String(), "test invalid messages") {
					t.Fatal("unrelated 400 was retried")
				}
			case "missing-usage":
				if result.Code != 200 || calls.Load() != 1 {
					t.Fatal("missing usage must not be fatal")
				}
			}
		})
	}
}

func TestChatProviderCustomToolRequest(t *testing.T) {
	var received map[string]interface{}
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&received)
		_, _ = io.WriteString(w, tChatSSE)
	}))
	defer upstream.Close()
	cfg := defaultConfig()
	cfg.Providers = []providerConfig{tProviderConfig("chat", upstream.URL, "chat", false, "test-chat")}
	s := tProviderServer(t, cfg, [][]string{{"test-chat"}})
	payload := map[string]interface{}{"model": "test-chat", "input": []interface{}{
		map[string]interface{}{"type": "custom_tool_call", "call_id": "test-call", "name": "shell", "input": "test command\nsecond line"},
		map[string]interface{}{"type": "custom_tool_call_output", "call_id": "test-call", "output": []interface{}{map[string]interface{}{"type": "text", "text": "encrypted_content: preserved"}}},
	}, "tools": []interface{}{map[string]interface{}{"type": "custom", "name": "shell", "description": "test custom"}}, "tool_choice": map[string]interface{}{"type": "custom", "name": "shell"}}
	data, _ := json.Marshal(payload)
	w := httptest.NewRecorder()
	s.ServeHTTP(w, httptest.NewRequest("POST", "/v1/responses", bytes.NewReader(data)))
	if w.Code != 200 {
		t.Fatal(w.Body.String())
	}
	messages := received["messages"].([]interface{})
	call := messages[1].(map[string]interface{})["tool_calls"].([]interface{})[0].(map[string]interface{})
	var args map[string]interface{}
	if err := json.Unmarshal([]byte(call["function"].(map[string]interface{})["arguments"].(string)), &args); err != nil || args["input"] != "test command\nsecond line" {
		t.Fatal("custom tool input not wrapped losslessly")
	}
	if messages[2].(map[string]interface{})["tool_call_id"] != "test-call" || !strings.Contains(messages[2].(map[string]interface{})["content"].(string), "encrypted_content: preserved") {
		t.Fatal("custom output lost")
	}
	function := received["tools"].([]interface{})[0].(map[string]interface{})["function"].(map[string]interface{})
	if function["name"] != "shell" || function["parameters"].(map[string]interface{})["properties"].(map[string]interface{})["input"] == nil {
		t.Fatal("custom tool not adapted to a chat function")
	}
}

func TestProviderLimitedRecoveryKeepsCandidate(t *testing.T) {
	for _, kind := range []string{"session_limit", "session_turn_limit_exceeded", "invalid_encrypted_content"} {
		for _, event := range []bool{false, true} {
			for _, stream := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/event=%t/stream=%t", kind, event, stream), func(t *testing.T) {
					var calls atomic.Int32
					var auth, windows []string
					var payloads []map[string]interface{}
					upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						n := calls.Add(1)
						auth, windows = append(auth, r.Header.Get("Authorization")), append(windows, r.Header.Get("X-Session-Id"))
						var payload map[string]interface{}
						_ = json.NewDecoder(r.Body).Decode(&payload)
						payloads = append(payloads, payload)
						if n == 1 {
							if event {
								_, _ = fmt.Fprintf(w, "data: {\"type\":\"error\",\"error\":{\"message\":%q}}\n\n", kind)
							} else {
								w.WriteHeader(400)
								_, _ = io.WriteString(w, kind)
							}
							return
						}
						_, _ = io.WriteString(w, tPoolSSE)
					}))
					defer upstream.Close()
					cfg := defaultConfig()
					cfg.ProactiveMergeRuns, cfg.ProactiveMergeItems = 0, 0
					cfg.StripEncryptedOutputs = false // 保留最小剥离重试的前置密文。
					cfg.Providers = []providerConfig{tProviderConfig("limited", upstream.URL, "responses", true, "test-limited")}
					s := tProviderServer(t, cfg, [][]string{{"test-a", "test-b"}})
					payload := map[string]interface{}{"model": "test-limited", "stream": stream, "input": tProviderHistory()}
					data, _ := json.Marshal(payload)
					w := httptest.NewRecorder()
					s.ServeHTTP(w, httptest.NewRequest("POST", "/v1/responses", bytes.NewReader(data)))
					if w.Code != 200 || calls.Load() != 2 || !strings.Contains(w.Body.String(), "ok") || auth[0] != auth[1] || windows[0] == "" || windows[0] == windows[1] {
						t.Fatalf("limited recovery failed: %d %d %v %v", w.Code, calls.Load(), auth, windows)
					}
					if payloads[1]["prompt_cache_key"] != windows[1] {
						t.Fatal("retry used stale prompt cache key")
					}
					if kind == "session_turn_limit_exceeded" && len(payloads[1]["input"].([]interface{})) >= len(payloads[0]["input"].([]interface{})) {
						t.Fatal("turn retry did not merge history")
					}
				})
			}
		}
	}
}

func TestProviderErrorsAndLogs(t *testing.T) {
	for _, style := range []string{"chat", "responses"} {
		for _, mode := range []string{"network", "read", "quota", "session", "server"} {
			t.Run(style+"/"+mode, func(t *testing.T) {
				cfg := defaultConfig()
				cfg.Providers = []providerConfig{tProviderConfig("a", "https://example.invalid", style, false, "test-model"), tProviderConfig("b", "https://other.invalid/v1", style, false, "test-model")}
				var s *server
				var calls, closes int
				var result *httptest.ResponseRecorder
				logs := tCaptureKeyLogs(t, func() {
					s = tProviderServer(t, cfg, [][]string{{"test-private-a"}, {"test-private-b"}})
					s.httpClient.Transport = tRoundTripper(func(r *http.Request) (*http.Response, error) {
						calls++
						if mode == "network" {
							return nil, errors.New("test network error")
						}
						status, body := 500, "test server error"
						if mode == "session" {
							status, body = 403, "session_limit"
						}
						if mode == "quota" {
							status, body = 401, "test-private-fragment "+r.Header.Get("Authorization")
						}
						reader := io.Reader(strings.NewReader(body))
						if mode == "read" {
							reader = &tFailingKeyBody{}
						}
						return &http.Response{StatusCode: status, Header: http.Header{}, Body: &tProviderBody{Reader: reader, close: func() { closes++ }}}, nil
					})
					result = tKeyPoolRequest(s, "/v1/responses", "test-model", false)
				})
				wantCalls, wantCode := 2, 500
				if mode == "quota" {
					wantCalls, wantCode = 2, 401
				}
				if mode == "network" || mode == "read" {
					wantCode = 502
				}
				if mode == "session" {
					wantCalls, wantCode = 1, 403
				}
				if calls != wantCalls || result.Code != wantCode || mode != "network" && closes != wantCalls {
					t.Fatalf("error path: calls=%d close=%d code=%d", calls, closes, result.Code)
				}
				if mode != "quota" && !s.providers[0].keys.cooldownUntil[0].IsZero() {
					t.Fatal("non-key error cooled down a key")
				}
				for _, fragment := range []string{"test-private-a", "test-private-b", "private-a", "private-b", "test-private-fragment"} {
					if strings.Contains(logs, fragment) {
						t.Fatal("logs leaked a test credential or echo")
					}
				}
			})
		}
	}
}

func TestChatProviderStreamErrorEntrypoints(t *testing.T) {
	for _, limited := range []bool{false, true} {
		for _, stream := range []bool{false, true} {
			for _, path := range []string{"/v1/responses", "/v1/chat/completions", "/v1/messages"} {
				t.Run(fmt.Sprintf("limited=%t/stream=%t%s", limited, stream, path), func(t *testing.T) {
					var calls atomic.Int32
					upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						calls.Add(1)
						_, _ = io.WriteString(w, "data: {\"error\":{\"message\":\"test-stream-error\",\"code\":\"test\"}}\n\n")
					}))
					defer upstream.Close()
					cfg := defaultConfig()
					cfg.Providers = []providerConfig{tProviderConfig("chat", upstream.URL, "chat", limited, "test-chat")}
					s := tProviderServer(t, cfg, [][]string{{"test-a", "test-b"}})
					result := tKeyPoolRequest(s, path, "test-chat", stream)
					if !strings.Contains(result.Body.String(), "test-stream-error") || calls.Load() != 1 || !s.providers[0].keys.cooldownUntil[0].IsZero() {
						t.Fatal("HTTP 200 stream error hidden, retried, or treated as key failure")
					}
					if !stream && result.Code != 502 {
						t.Fatal("collected stream error returned success")
					}
					if strings.Contains(result.Body.String(), "response.completed") || strings.Contains(result.Body.String(), `"finish_reason":"stop"`) || strings.Contains(result.Body.String(), "message_stop") {
						t.Fatal("stream error acquired successful terminal event")
					}
				})
			}
		}
	}
}

type tProviderBody struct {
	io.Reader
	close func()
}

func (b *tProviderBody) Close() error { b.close(); return nil }

func TestParseKeyJSON(t *testing.T) {
	cases := []struct {
		name string
		data string
		want []string
	}{
		{"legacy", `{"key":" test-a "}`, []string{"test-a"}},
		{"array", `{"keys":[" test-a ","test-b"," ",""]}`, []string{"test-a", "test-b"}},
		{"merged", `{"key":"test-a","keys":["test-b"," test-a ","test-b","test-c"]}`, []string{"test-a", "test-b", "test-c"}},
		{"empty", `{"keys":[]}`, nil},
		{"blank", `{"key":" ","keys":[" ",""]}`, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := parseKeyJSON([]byte(tc.data))
			if err != nil || !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("parseKeyJSON = %v, %v; want %v", got, err, tc.want)
			}
		})
	}
	for _, data := range []string{`{"keys":"test-a"}`, `{"keys":[1]}`, `{"key":123}`, `{"keys":[`} {
		if _, err := parseKeyJSON([]byte(data)); err == nil {
			t.Errorf("invalid key JSON was accepted: %s", data)
		}
	}
}

func TestLoadKeyPools(t *testing.T) {
	dir := t.TempDir()
	cfg := defaultConfig()
	cfg.KeyJSONFile = filepath.Join(dir, "gpt.json")
	cfg.ClaudeKeyJSONFile = filepath.Join(dir, "claude.json")
	cfg.KeyFile = filepath.Join(dir, "key.txt")
	cfg.Key = " test-inline "
	write := func(path, data string) {
		t.Helper()
		if err := os.WriteFile(path, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
	}
	write(cfg.KeyJSONFile, `{"key":"test-gpt-a","keys":["test-gpt-a","test-gpt-b"]}`)
	write(cfg.ClaudeKeyJSONFile, `{"keys":["test-claude-a","test-claude-b"]}`)
	write(cfg.KeyFile, " test-txt \n")
	check := func(flag string, want []string, source string) {
		t.Helper()
		keys, gotSource, err := loadKeys(cfg, flag)
		if err != nil || !reflect.DeepEqual(keys, want) || !strings.Contains(gotSource, source) {
			t.Fatalf("loadKeys: keys=%v source=%q err=%v", keys, gotSource, err)
		}
	}
	check("test-flag", []string{"test-flag"}, "--key")
	check("", []string{"test-gpt-a", "test-gpt-b"}, cfg.KeyJSONFile)
	claude, source := loadClaudeKeys(cfg)
	if !reflect.DeepEqual(claude, []string{"test-claude-a", "test-claude-b"}) || !strings.Contains(source, cfg.ClaudeKeyJSONFile) {
		t.Fatalf("Claude pool or source incorrect: %v %q", claude, source)
	}
	for _, empty := range []string{`{"keys":[]}`, `{"key":" ","keys":[" "]}`, `{"keys":"invalid"}`} {
		write(cfg.KeyJSONFile, empty)
		check("", []string{"test-txt"}, cfg.KeyFile)
		write(cfg.ClaudeKeyJSONFile, empty)
		if keys, _ := loadClaudeKeys(cfg); len(keys) != 0 {
			t.Fatal("empty or invalid Claude JSON must disable its channel")
		}
	}
	if err := os.Remove(cfg.KeyJSONFile); err != nil {
		t.Fatal(err)
	}
	check("", []string{"test-txt"}, cfg.KeyFile)
	write(cfg.KeyFile, " \n")
	check("", []string{"test-inline"}, "config.yaml")
	cfg.Key = " "
	if _, _, err := loadKeys(cfg, ""); err == nil {
		t.Fatal("missing GPT credentials must remain a startup error")
	}
	if err := os.Remove(cfg.ClaudeKeyJSONFile); err != nil {
		t.Fatal(err)
	}
	if keys, _ := loadClaudeKeys(cfg); len(keys) != 0 {
		t.Fatal("missing Claude JSON must disable its channel")
	}
	write(cfg.ClaudeKeyJSONFile, `{"key":" test-claude-legacy "}`)
	if keys, _ := loadClaudeKeys(cfg); !reflect.DeepEqual(keys, []string{"test-claude-legacy"}) {
		t.Fatal("legacy Claude key must remain supported")
	}
}

func TestKeyCooldownConfig(t *testing.T) {
	if got := defaultConfig().KeyCooldownSeconds; got != 60 {
		t.Fatalf("default cooldown = %d; want 60", got)
	}
	for _, seconds := range []int{0, 7, 60} {
		cfg := defaultConfig()
		if err := parseYAMLConfig([]byte(fmt.Sprintf("key_cooldown_seconds: %d\n", seconds)), cfg); err != nil || cfg.KeyCooldownSeconds != seconds {
			t.Fatalf("cooldown %d: got %d, err=%v", seconds, cfg.KeyCooldownSeconds, err)
		}
	}
	for _, value := range []string{"-1", "true", "\"60\"", "abc"} {
		if err := parseYAMLConfig([]byte("key_cooldown_seconds: "+value), defaultConfig()); err == nil {
			t.Errorf("invalid cooldown accepted: %s", value)
		}
	}
}

func TestKeyPoolRoundRobin(t *testing.T) {
	pool := newKeyPool([]string{"test-a", "test-b", "test-c"}, 0)
	for i := 0; i < 30; i++ {
		if got := pool.next(nil); got != i%3 {
			t.Fatalf("selection %d = %d; want %d", i, got, i%3)
		}
	}
	const requests = 600
	var counts [3]atomic.Int32
	var wg sync.WaitGroup
	start := make(chan struct{})
	for i := 0; i < requests; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			counts[pool.next(nil)].Add(1)
		}()
	}
	close(start)
	wg.Wait()
	for i := range counts {
		if got := counts[i].Load(); got != requests/3 {
			t.Errorf("concurrent selection count[%d] = %d; want %d", i, got, requests/3)
		}
	}
	if pool.next([]bool{true, true, true}) != -1 || newKeyPool(nil, 0).next(nil) != -1 {
		t.Fatal("exhausted or empty pool must not return a key")
	}
}

func TestKeyPoolCooldown(t *testing.T) {
	rotating := newKeyPool([]string{"test-a", "test-b", "test-c"}, time.Minute)
	rotating.failed(0)
	for i := 0; i < 8; i++ {
		if got := rotating.next(nil); got != 1+i%2 {
			t.Fatalf("available keys must alternate while a key cools down: selection %d = %d", i, got)
		}
	}
	pool := newKeyPool([]string{"test-a", "test-b"}, time.Minute)
	pool.failed(0)
	for i := 0; i < 4; i++ {
		if got := pool.next(nil); got != 1 {
			t.Fatalf("cooling key was not skipped: %d", got)
		}
	}
	pool.failed(1)
	if got := pool.next(nil); got != 0 {
		t.Fatalf("all-cooling pool must still probe one key: %d", got)
	}
	pool.succeeded(0)
	if got := pool.next(nil); got != 0 {
		t.Fatalf("success must clear cooldown: %d", got)
	}
	pool.failed(0)
	pool.mu.Lock()
	pool.cooldownUntil[0] = time.Now().Add(-time.Second)
	pool.mu.Unlock()
	if got := pool.next(nil); got != 0 {
		t.Fatalf("expired cooldown must rejoin rotation: %d", got)
	}
	noCooldown := newKeyPool([]string{"test-a", "test-b"}, 0)
	noCooldown.failed(0)
	if got := noCooldown.next(nil); got != 0 {
		t.Fatal("zero cooldown must not suppress a failed key")
	}
	var wg sync.WaitGroup
	for i := 0; i < 100; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			i := pool.next(nil)
			pool.failed(i)
			pool.succeeded(i)
		}()
	}
	wg.Wait()
}

func TestHTTPStatusLooksKeyFailure(t *testing.T) {
	cases := []struct {
		status int
		body   string
		want   bool
	}{
		{401, "unauthorized", true}, {403, "forbidden", true}, {402, "payment required", true},
		{429, "busy", true}, {400, "quota_exceeded", true}, {500, "account has been exhausted", true},
		{400, "Rate limit exceeded", true}, {400, "insufficient balance", true}, {400, "余额不足，额度耗尽", true},
		{400, "session_limit: quota_exceeded", false}, {403, "session_turn_limit_exceeded", false},
		{403, "invalid_encrypted_content: insufficient quota", false},
		{400, "insufficient context", false}, {500, "worker exhausted resources", false},
		{400, "token limit exceeded", false}, {500, "internal server error", false}, {200, "quota_exceeded", false},
		// 明确取舍：429 本身表示密钥限流，优先于会话文案；其他状态优先保护原恢复逻辑。
		{429, "session_limit", true}, {403, "session_limit", false},
	}
	for _, tc := range cases {
		if got := httpStatusLooksKeyFailure(tc.status, tc.body); got != tc.want {
			t.Errorf("status=%d body=%q: got %v; want %v", tc.status, tc.body, got, tc.want)
		}
	}
}

const tPoolSSE = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\n" +
	"data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp-test\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"ok\"}]}]}}\n\n"

func tKeyPoolServer(t *testing.T, handler http.HandlerFunc, gpt, claude []string) *server {
	t.Helper()
	upstream := httptest.NewServer(handler)
	t.Cleanup(upstream.Close)
	cfg := defaultConfig()
	cfg.Upstream = upstream.URL
	return &server{cfg: cfg, apiKeys: newKeyPool(gpt, time.Minute), claudeKeys: newKeyPool(claude, time.Minute),
		windows: map[string]*sessionWindow{}, httpClient: upstream.Client()}
}

func tKeyPoolRequest(s *server, path, model string, stream bool) *httptest.ResponseRecorder {
	data := fmt.Sprintf(`{"model":%q,"input":"hello","messages":[{"role":"user","content":"hello"}],"stream":%t}`, model, stream)
	w := httptest.NewRecorder()
	s.ServeHTTP(w, httptest.NewRequest(http.MethodPost, path, strings.NewReader(data)))
	return w
}

func tCallKeyPool(s *server, route upstreamRoute) (int, string, error) {
	reply, err := s.callUpstreamOnceWithWindow(context.Background(),
		map[string]interface{}{"model": route.model, "input": "hello"}, nil, "test-window", "", route)
	if body := reply.body; body != nil {
		_, rerr := io.Copy(io.Discard, body)
		_ = body.Close()
		if err == nil {
			err = rerr
		}
	}
	return reply.status, reply.errBody, err
}

func TestKeyPoolFailover(t *testing.T) {
	for _, path := range []string{"/v1/responses", "/v1/chat/completions", "/v1/messages"} {
		for _, stream := range []bool{false, true} {
			for _, claude := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/stream=%t/claude=%t", path, stream, claude), func(t *testing.T) {
					keys, model := []string{"test-gpt-a", "test-gpt-b"}, "gpt-test"
					if claude {
						keys, model = []string{"test-claude-a", "test-claude-b"}, "claude-test"
					}
					var mu sync.Mutex
					var auth []string
					var bodies [][]byte
					var headers []http.Header
					s := tKeyPoolServer(t, func(w http.ResponseWriter, r *http.Request) {
						body, _ := io.ReadAll(r.Body)
						mu.Lock()
						auth = append(auth, r.Header.Get("Authorization"))
						bodies = append(bodies, body)
						headers = append(headers, r.Header.Clone())
						mu.Unlock()
						if r.Header.Get("Authorization") == "Bearer "+keys[0] {
							w.WriteHeader(http.StatusTooManyRequests)
							_, _ = io.WriteString(w, `{"error":"rate limit exceeded"}`)
							return
						}
						w.Header().Set("Content-Type", "text/event-stream")
						_, _ = io.WriteString(w, tPoolSSE)
					}, []string{"test-gpt-a", "test-gpt-b"}, []string{"test-claude-a", "test-claude-b"})
					result := tKeyPoolRequest(s, path, model, stream)
					if result.Code != http.StatusOK || !strings.Contains(result.Body.String(), "ok") {
						t.Fatalf("caller did not receive success: %d %s", result.Code, result.Body.String())
					}
					pool := s.apiKeys
					if claude {
						pool = s.claudeKeys
					}
					if pool.next(nil) != 1 {
						t.Fatal("HTTP key failure must cool down the failed key")
					}
					mu.Lock()
					defer mu.Unlock()
					if !reflect.DeepEqual(auth, []string{"Bearer " + keys[0], "Bearer " + keys[1]}) {
						t.Fatalf("unexpected failover sequence: %v", auth)
					}
					if !bytes.Equal(bodies[0], bodies[1]) {
						t.Fatal("key failover changed request body or window")
					}
					for i := range headers {
						headers[i].Del("Authorization")
					}
					if !reflect.DeepEqual(headers[0], headers[1]) {
						t.Fatal("key failover changed fingerprint or session headers")
					}
					if (headers[0].Get("X-Session-Id") == "") != claude {
						t.Fatal("GPT/Claude window header behavior changed")
					}
					if claude && !bytes.Contains(bodies[1], []byte(ccIdentitySentence)) {
						t.Fatal("Claude identity must remain present")
					}
				})
			}
		}
	}
}

func TestKeyPoolAllKeysFail(t *testing.T) {
	for _, message := range []string{"quota exhausted", "session_limit"} {
		t.Run(message, func(t *testing.T) {
			var calls atomic.Int32
			s := tKeyPoolServer(t, func(w http.ResponseWriter, r *http.Request) {
				n := calls.Add(1)
				if r.Header.Get("Authorization") != fmt.Sprintf("Bearer test-%d", n) {
					t.Error("a failed key was tried more than once")
				}
				w.WriteHeader(http.StatusTooManyRequests)
				_, _ = fmt.Fprintf(w, "%s final-%d", message, n)
			}, []string{"test-1", "test-2", "test-3"}, nil)
			result := tKeyPoolRequest(s, "/v1/responses", "gpt-test", false)
			if calls.Load() != 3 || result.Code != 429 || !strings.Contains(result.Body.String(), "final-3") {
				t.Fatalf("must return last failure after three distinct keys: calls=%d status=%d body=%s", calls.Load(), result.Code, result.Body.String())
			}
		})
	}
}

func TestKeyPoolRecoveryErrorsDoNotSwitch(t *testing.T) {
	for _, body := range []string{"session_limit: quota_exceeded", "session_turn_limit_exceeded", "invalid_encrypted_content", "insufficient context"} {
		t.Run(body, func(t *testing.T) {
			var calls atomic.Int32
			s := tKeyPoolServer(t, func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				w.WriteHeader(400)
				_, _ = io.WriteString(w, body)
			}, []string{"test-a", "test-b"}, nil)
			status, errBody, err := tCallKeyPool(s, s.routeFor("gpt-test"))
			if err != nil || status != 400 || errBody != body || calls.Load() != 1 {
				t.Fatalf("non-key failure triggered failover: %d %q %v calls=%d", status, errBody, err, calls.Load())
			}
		})
	}
}

func TestSessionRecoveryKeepsSelectedKey(t *testing.T) {
	var mu sync.Mutex
	var auth, windows []string
	s := tKeyPoolServer(t, func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		auth = append(auth, r.Header.Get("Authorization"))
		windows = append(windows, r.Header.Get("X-Session-Id"))
		n := len(auth)
		mu.Unlock()
		if n == 1 {
			w.WriteHeader(400)
			_, _ = io.WriteString(w, "session_limit: quota_exceeded")
			return
		}
		_, _ = io.WriteString(w, tPoolSSE)
	}, []string{"test-a", "test-b"}, nil)
	result := tKeyPoolRequest(s, "/v1/responses", "gpt-test", false)
	mu.Lock()
	defer mu.Unlock()
	if result.Code != 200 || len(auth) != 2 || auth[0] != auth[1] || windows[0] == windows[1] {
		t.Fatalf("session recovery must rotate only its window: status=%d auth=%v windows=%v", result.Code, auth, windows)
	}
}

type tRoundTripper func(*http.Request) (*http.Response, error)

func (f tRoundTripper) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestKeyPoolNetworkErrorsDoNotSwitch(t *testing.T) {
	for _, cause := range []error{errors.New("test connection failure"), context.DeadlineExceeded} {
		var calls atomic.Int32
		s := &server{cfg: defaultConfig(), apiKeys: newKeyPool([]string{"test-a", "test-b"}, time.Minute),
			httpClient: &http.Client{Transport: tRoundTripper(func(*http.Request) (*http.Response, error) {
				calls.Add(1)
				return nil, cause
			})}}
		_, _, err := tCallKeyPool(s, s.routeFor("gpt-test"))
		if !errors.Is(err, cause) || calls.Load() != 1 {
			t.Fatalf("network error triggered failover: %v, calls=%d", err, calls.Load())
		}
		// 下一轮从 a 开始，证明网络错误没有给 a 加冷却。
		_ = s.apiKeys.next(nil)
		if s.apiKeys.next(nil) != 0 {
			t.Fatal("network error must not cool the selected key")
		}
	}
}

type tFailingKeyBody struct{ closed bool }

func (*tFailingKeyBody) Read([]byte) (int, error) { return 0, io.ErrUnexpectedEOF }
func (b *tFailingKeyBody) Close() error           { b.closed = true; return nil }

func TestKeyPoolBodyReadErrorDoesNotSwitch(t *testing.T) {
	var calls int
	body := &tFailingKeyBody{}
	s := &server{cfg: defaultConfig(), apiKeys: newKeyPool([]string{"test-a", "test-b"}, time.Minute),
		httpClient: &http.Client{Transport: tRoundTripper(func(*http.Request) (*http.Response, error) {
			calls++
			return &http.Response{StatusCode: 429, Body: body, Header: make(http.Header)}, nil
		})}}
	status, _, err := tCallKeyPool(s, s.routeFor("gpt-test"))
	if status != 429 || !errors.Is(err, io.ErrUnexpectedEOF) || calls != 1 || !body.closed {
		t.Fatalf("read error must close the response and stop: status=%d err=%v calls=%d closed=%t", status, err, calls, body.closed)
	}
}

func TestKeyPoolSSEErrorDoesNotReplay(t *testing.T) {
	var calls atomic.Int32
	s := tKeyPoolServer(t, func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n\n"+
			"data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"insufficient_quota\",\"message\":\"quota exhausted\"}}}\n\n")
	}, []string{"test-a", "test-b"}, nil)
	result := tKeyPoolRequest(s, "/v1/responses", "gpt-test", true)
	if calls.Load() != 1 || result.Code != 200 || !strings.Contains(result.Body.String(), "partial") || !strings.Contains(result.Body.String(), "response.failed") {
		t.Fatalf("SSE errors must retain existing handling: calls=%d status=%d body=%s", calls.Load(), result.Code, result.Body.String())
	}
}

func tCaptureKeyLogs(t *testing.T, run func()) string {
	t.Helper()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	defer w.Close()
	original := os.Stderr
	os.Stderr = w
	defer func() { os.Stderr = original }()
	run()
	_ = w.Close()
	output, err := io.ReadAll(r)
	if err != nil {
		t.Fatal(err)
	}
	return string(output)
}

func TestKeyPoolLogs(t *testing.T) {
	for _, claude := range []bool{false, true} {
		var calls atomic.Int32
		s := tKeyPoolServer(t, func(w http.ResponseWriter, r *http.Request) {
			if calls.Add(1) == 1 {
				w.WriteHeader(429)
				return
			}
			_, _ = io.WriteString(w, tPoolSSE)
		}, []string{"test-gpt-a", "test-gpt-b"}, []string{"test-claude-a", "test-claude-b"})
		channel, model := "GPT", "gpt-test"
		if claude {
			channel, model = "Claude", "claude-test"
		}
		logs := tCaptureKeyLogs(t, func() {
			s.logKeyPools("JSON 文件 config/key.json", "JSON 文件 config/key-claude.json")
			if status, _, err := tCallKeyPool(s, s.routeFor(model)); status != 200 || err != nil {
				t.Errorf("failover failed: %d %v", status, err)
			}
		})
		for _, want := range []string{"GPT 密钥池：2 把", "Claude 密钥池：2 把", "config/key.json", "config/key-claude.json", "通道 " + channel, "试第 2 把/共 2 把", "状态码 429"} {
			if !strings.Contains(logs, want) {
				t.Errorf("missing log metadata %q", want)
			}
		}
		for _, value := range append(append([]string{}, s.apiKeys.keys...), s.claudeKeys.keys...) {
			if strings.Contains(logs, value) || strings.Contains(logs, strings.TrimPrefix(value, "test-")) {
				t.Fatal("logs contain a credential or its identifying fragment")
			}
		}
		// JSON 解析错误里可能含用户可控内容：这里只允许报路径和失败类型。
		cfg := defaultConfig()
		cfg.KeyJSONFile = filepath.Join(t.TempDir(), "invalid.json")
		cfg.KeyFile, cfg.Key = "", "test-fallback"
		if err := os.WriteFile(cfg.KeyJSONFile, []byte(`{"test-private-fragment":`), 0600); err != nil {
			t.Fatal(err)
		}
		logs = tCaptureKeyLogs(t, func() { _, _, _ = loadKeys(cfg, "") })
		if strings.Contains(logs, "test-private-fragment") || strings.Contains(logs, cfg.Key) {
			t.Fatal("invalid key JSON leaked user content to logs")
		}
	}
}

func TestKeyPoolTerminalErrorLogs(t *testing.T) {
	// 上游可能在鉴权错误中回显密钥或片段；最后失败也不能经旧原文日志泄露。
	const echoed = "test-private-fragment"
	s := tKeyPoolServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(401)
		_, _ = io.WriteString(w, "invalid key: "+echoed)
	}, []string{"test-a", "test-b"}, nil)
	var result *httptest.ResponseRecorder
	logs := tCaptureKeyLogs(t, func() {
		result = tKeyPoolRequest(s, "/v1/responses", "gpt-test", false)
	})
	if result.Code != 401 || !strings.Contains(result.Body.String(), echoed) {
		t.Fatal("caller must still receive the original terminal error")
	}
	if strings.Contains(logs, echoed) {
		t.Fatal("terminal key error leaked upstream credential echo to logs")
	}
}

func TestKeyPoolChannelsAndCooldown(t *testing.T) {
	var mu sync.Mutex
	var auth []string
	s := tKeyPoolServer(t, func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		auth = append(auth, r.Header.Get("Authorization"))
		mu.Unlock()
		_, _ = io.WriteString(w, tPoolSSE)
	}, []string{"test-gpt-a", "test-gpt-b"}, []string{"test-claude-a", "test-claude-b"})
	s.apiKeys.failed(0)
	for _, model := range []string{"gpt-test", "claude-test", "gpt-test", "claude-test"} {
		if status, _, err := tCallKeyPool(s, s.routeFor(model)); status != 200 || err != nil {
			t.Fatalf("pool request failed: %d %v", status, err)
		}
	}
	mu.Lock()
	if !reflect.DeepEqual(auth, []string{"Bearer test-gpt-b", "Bearer test-claude-a", "Bearer test-gpt-b", "Bearer test-claude-b"}) {
		t.Errorf("channel rotation/cooldowns were shared: %v", auth)
	}
	mu.Unlock()
	s.claudeKeys.failed(0)
	s.claudeKeys.failed(1)
	if !s.claudeEnabled() {
		t.Fatal("cooling keys must not disable Claude")
	}
	if status, _, err := tCallKeyPool(s, s.routeFor("claude-test")); status != 200 || err != nil {
		t.Fatalf("all-cooling pool must still make an upstream attempt: %d %v", status, err)
	}
	// 探测成功清掉 a 的冷却；下一轮应跳过仍冷却的 b，再用 a。
	if got := s.claudeKeys.next(nil); got != 0 {
		t.Fatalf("HTTP success did not clear cooldown: %d", got)
	}
	var calls atomic.Int32
	disabled := tKeyPoolServer(t, func(http.ResponseWriter, *http.Request) { calls.Add(1) }, []string{"test-gpt"}, nil)
	for _, path := range []string{"/v1/responses", "/v1/chat/completions", "/v1/messages"} {
		if result := tKeyPoolRequest(disabled, path, "claude-test", false); result.Code != 503 {
			t.Errorf("empty Claude pool must return 503: %s -> %d", path, result.Code)
		}
	}
	if disabled.claudeEnabled() || calls.Load() != 0 {
		t.Fatal("disabled Claude channel must never call the upstream")
	}
	models := httptest.NewRecorder()
	disabled.ServeHTTP(models, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if strings.Contains(models.Body.String(), disabled.cfg.ClaudeModels[0]) {
		t.Fatal("disabled Claude models must remain hidden")
	}
}

// ---------- 构造器 ----------

func tMsg(role, text string) map[string]interface{} {
	return map[string]interface{}{
		"type": "message", "role": role,
		"content": []interface{}{map[string]interface{}{"type": "input_text", "text": text}},
	}
}

func tFC(id string) map[string]interface{} {
	return map[string]interface{}{"type": "function_call", "call_id": id, "name": "exec", "arguments": "{}"}
}

func tFCO(id string) map[string]interface{} {
	return map[string]interface{}{"type": "function_call_output", "call_id": id, "output": "ok"}
}

func tCTC(id string) map[string]interface{} {
	return map[string]interface{}{"type": "custom_tool_call", "call_id": id, "name": "shell", "input": "{}"}
}

func tCCTO(id string) map[string]interface{} {
	return map[string]interface{}{"type": "custom_tool_call_output", "call_id": id, "output": "ok"}
}

func tReasoning(id string) map[string]interface{} {
	return map[string]interface{}{"type": "reasoning", "id": id,
		"summary": []interface{}{map[string]interface{}{"type": "summary_text", "text": "thinking"}}}
}

func tAgentMsg() map[string]interface{} {
	return map[string]interface{}{"type": "agent_message", "author": "/root", "recipient": "/root/worker",
		"content": []interface{}{map[string]interface{}{"type": "input_text", "text": "task"}}}
}

// ---------- countRuns：100.txt 事实二判定矩阵 ----------

func TestCountRunsMatrix(t *testing.T) {
	// 交替 assistant/user，每对 = 1 段（assistant 项开段，user 项打断）。
	// 从 assistant 开始，与 run-counter-check.py 的构造一致。
	alt := func(n int) []interface{} {
		var items []interface{}
		for i := 0; i < n; i++ {
			if i%2 == 0 {
				items = append(items, tMsg("assistant", fmt.Sprintf("a%d", i)))
			} else {
				items = append(items, tMsg("user", fmt.Sprintf("u%d", i)))
			}
		}
		return items
	}
	// 每轮 1 段：assistant 文本 + function_call + function_call_output。
	toolRounds := func(n int) []interface{} {
		var items []interface{}
		for i := 0; i < n; i++ {
			items = append(items, tMsg("assistant", fmt.Sprintf("a%d", i)))
			items = append(items, tFC(fmt.Sprintf("c%d", i)))
			items = append(items, tFCO(fmt.Sprintf("c%d", i)))
		}
		return items
	}
	cases := []struct {
		name  string
		items []interface{}
		want  int
	}{
		{"99段x1条", alt(99*2 - 1), 99},      // 197 项：99 段，每段 1 条 assistant
		{"100段x1条", alt(100 * 2), 100},     // 200 项：100 段
		{"100轮tool", toolRounds(100), 100}, // 100 轮工具调用 = 100 段
		{"50轮tool", toolRounds(50), 50},    // 50 轮 = 50 段
		{"101条纯user", func() []interface{} { // 101 条纯 user = 0 段
			var items []interface{}
			for i := 0; i < 101; i++ {
				items = append(items, tMsg("user", fmt.Sprintf("u%d", i)))
			}
			return items
		}(), 0},
		{"空assistant开段", []interface{}{tMsg("assistant", ""), tMsg("user", "x")}, 1},
		{"reasoning开段", []interface{}{tReasoning("r1"), tMsg("user", "x")}, 1},
		{"一段内混排", []interface{}{ // assistant 文本 + function_call + reasoning = 1 段
			tMsg("assistant", "a"), tFC("c1"), tReasoning("r1"), tMsg("user", "x"),
		}, 1},
		{"custom_tool_call开段", []interface{}{tCTC("cc1"), tMsg("user", "x")}, 1},
		{"custom_tool_call_output打断", []interface{}{tCTC("cc1"), tCCTO("cc1"), tMsg("assistant", "a")}, 2},
		{"agent_message不改变段状态", []interface{}{tMsg("assistant", "a"), tAgentMsg(), tFC("c1"), tMsg("user", "x")}, 1},
		{"agent_message夹在两段之间", []interface{}{tMsg("assistant", "a"), tMsg("user", "x"), tAgentMsg(), tMsg("assistant", "b")}, 2},
		{"字符串项按user打断", []interface{}{tMsg("assistant", "a"), "hello", tMsg("assistant", "b")}, 2},
		{"system打断", []interface{}{tMsg("assistant", "a"), tMsg("system", "s"), tMsg("assistant", "b")}, 2},
		{"function_call_output单放打断", []interface{}{tMsg("assistant", "a"), tFCO("c1"), tMsg("assistant", "b")}, 2},
	}
	for _, tc := range cases {
		if got := countRuns(tc.items); got != tc.want {
			t.Errorf("%s：countRuns=%d，期望 %d（%d 项）", tc.name, got, tc.want, len(tc.items))
		}
	}
}

// “99段x10条”与“单段300条”用的 alt 构造有歧义（alt 交替 user/assistant，
// 每段其实只有 1 条 assistant），这里补两个真正“一段多条”的构造，
// 与 run-counter-check.py 的判定矩阵逐项对齐。
func TestCountRunsLongRuns(t *testing.T) {
	// 99 段 × 每段 10 条 assistant 连续项 = 990 项：段与段之间用 1 条 user 隔开。
	var items99 []interface{}
	for r := 0; r < 99; r++ {
		for k := 0; k < 10; k++ {
			items99 = append(items99, tMsg("assistant", fmt.Sprintf("r%dk%d", r, k)))
		}
		if r < 98 {
			items99 = append(items99, tMsg("user", fmt.Sprintf("u%d", r)))
		}
	}
	if got := countRuns(items99); got != 99 {
		t.Errorf("99段x10条：countRuns=%d，期望 99（%d 项）", got, len(items99))
	}
	// 100 段 × 每段 10 条 = 1000 项。
	var items100 []interface{}
	for r := 0; r < 100; r++ {
		for k := 0; k < 10; k++ {
			items100 = append(items100, tMsg("assistant", fmt.Sprintf("r%dk%d", r, k)))
		}
		if r < 99 {
			items100 = append(items100, tMsg("user", fmt.Sprintf("u%d", r)))
		}
	}
	if got := countRuns(items100); got != 100 {
		t.Errorf("100段x10条：countRuns=%d，期望 100（%d 项）", got, len(items100))
	}
	// 单段连续 300 条 assistant = 1 段。
	var items300 []interface{}
	for i := 0; i < 300; i++ {
		items300 = append(items300, tMsg("assistant", fmt.Sprintf("a%d", i)))
	}
	if got := countRuns(items300); got != 1 {
		t.Errorf("单段300条：countRuns=%d，期望 1", got)
	}
}

// ---------- tailStartByRuns ----------

func TestTailStartByRuns(t *testing.T) {
	// 95 段交替对话：尾部最后 30 段应从第 66 段开始。
	var items []interface{}
	for i := 0; i < 190; i++ {
		if i%2 == 0 {
			items = append(items, tMsg("user", fmt.Sprintf("u%d", i)))
		} else {
			items = append(items, tMsg("assistant", fmt.Sprintf("a%d", i)))
		}
	}
	if got := countRuns(items); got != 95 {
		t.Fatalf("前置：95 段对话 countRuns=%d", got)
	}
	start := tailStartByRuns(items, 30)
	tail := items[start:]
	if countRuns(tail) != 30 {
		t.Errorf("尾部段数=%d，期望 30（切点 %d）", countRuns(tail), start)
	}
	// 切点落在段首：尾部第一项必须是 assistant（开段项）。
	if m, ok := tail[0].(map[string]interface{}); !ok || m["role"] != "assistant" {
		t.Errorf("尾部第一项不是 assistant，段首切点不对：%v", tail[0])
	}
	// 段数 ≤ 30 时返回 0（整个 input 都在尾部）。
	if got := tailStartByRuns(items[:60], 30); got != 0 {
		t.Errorf("30 段 input 的 tailStart=%d，期望 0", got)
	}
}

// ---------- splitHeadIntoBlocks ----------

func TestSplitHeadIntoBlocks(t *testing.T) {
	// 65 段交替对话当 head：应切成 4 块（20+20+20+5），每块 ≤ 20 段。
	var head []interface{}
	for i := 0; i < 130; i++ {
		if i%2 == 0 {
			head = append(head, tMsg("user", fmt.Sprintf("u%d", i)))
		} else {
			head = append(head, tMsg("assistant", fmt.Sprintf("a%d", i)))
		}
	}
	blocks := splitHeadIntoBlocks(head, 20)
	if len(blocks) != 4 {
		t.Fatalf("块数=%d，期望 4", len(blocks))
	}
	for i, b := range blocks {
		if r := countRuns(b); r > 20 {
			t.Errorf("块 %d 有 %d 段，超过 20", i+1, r)
		}
	}
	// 块拼起来 = 原 head（顺序、内容一字不差）。
	var joined []interface{}
	for _, b := range blocks {
		joined = append(joined, b...)
	}
	if len(joined) != len(head) {
		t.Fatalf("拼回 %d 项，期望 %d", len(joined), len(head))
	}
	for i := range head {
		a, _ := json.Marshal(head[i])
		b, _ := json.Marshal(joined[i])
		if string(a) != string(b) {
			t.Fatalf("第 %d 项拼回后不一致", i)
		}
	}
}

// 块边界不能把一对调用/结果切散：构造 40 轮工具调用（每轮 assistant +
// function_call + function_call_output = 1 段），head 含 40 段，切块后
// 每一对的 call 与 output 必须在同一块里。
func TestSplitHeadIntoBlocksPairSafety(t *testing.T) {
	var head []interface{}
	for i := 0; i < 40; i++ {
		head = append(head, tMsg("assistant", fmt.Sprintf("a%d", i)))
		head = append(head, tFC(fmt.Sprintf("c%d", i)))
		head = append(head, tFCO(fmt.Sprintf("c%d", i)))
	}
	blocks := splitHeadIntoBlocks(head, 20)
	if len(blocks) != 2 {
		t.Fatalf("块数=%d，期望 2（40 段 / 每块 20 段）", len(blocks))
	}
	for bi, b := range blocks {
		// 块内每一对：call 后紧跟同 call_id 的 output。
		for j := 0; j < len(b); j++ {
			m, ok := b[j].(map[string]interface{})
			if !ok {
				continue
			}
			if m["type"] == "function_call" {
				if j+1 >= len(b) {
					t.Errorf("块 %d：第 %d 项 function_call %v 的 output 被切到下一块了", bi+1, j, m["call_id"])
					continue
				}
				nm, ok := b[j+1].(map[string]interface{})
				if !ok || nm["type"] != "function_call_output" || nm["call_id"] != m["call_id"] {
					t.Errorf("块 %d：第 %d 项 function_call %v 后面不是同 call_id 的 output：%v", bi+1, j, m["call_id"], b[j+1])
				}
			}
		}
	}
	// custom_tool_call / custom_tool_call_output 同理。
	var head2 []interface{}
	for i := 0; i < 40; i++ {
		head2 = append(head2, tMsg("assistant", fmt.Sprintf("a%d", i)))
		head2 = append(head2, tCTC(fmt.Sprintf("cc%d", i)))
		head2 = append(head2, tCCTO(fmt.Sprintf("cc%d", i)))
	}
	for bi, b := range splitHeadIntoBlocks(head2, 20) {
		for j := 0; j < len(b); j++ {
			m, ok := b[j].(map[string]interface{})
			if !ok || m["type"] != "custom_tool_call" {
				continue
			}
			if j+1 >= len(b) {
				t.Errorf("custom 块 %d：第 %d 项 custom_tool_call 的 output 被切散了", bi+1, j)
				continue
			}
			nm, ok := b[j+1].(map[string]interface{})
			if !ok || nm["type"] != "custom_tool_call_output" || nm["call_id"] != m["call_id"] {
				t.Errorf("custom 块 %d：第 %d 项后不是同 call_id 的 output", bi+1, j)
			}
		}
	}
}

// 密封稳定性：head 追加新内容后，已密封块的字节必须一字不变。
func TestSplitHeadIntoBlocksSealed(t *testing.T) {
	mk := func(runs int) []interface{} {
		var items []interface{}
		for r := 0; r < runs; r++ {
			items = append(items, tMsg("assistant", fmt.Sprintf("a%d", r)))
			items = append(items, tMsg("user", fmt.Sprintf("u%d", r)))
		}
		return items
	}
	head1 := mk(45) // 45 段 → 3 块（20+20+5）
	b1 := splitHeadIntoBlocks(head1, 20)
	head2 := mk(60) // 再追加 15 段 → 3 块（20+20+20）
	b2 := splitHeadIntoBlocks(head2, 20)
	if len(b1) != 3 || len(b2) != 3 {
		t.Fatalf("块数：第一次 %d、第二次 %d，期望都是 3", len(b1), len(b2))
	}
	for i := 0; i < 2; i++ { // 前两块已密封，字节必须一字不变
		a, _ := json.Marshal(b1[i])
		b, _ := json.Marshal(b2[i])
		if string(a) != string(b) {
			t.Errorf("第 %d 块追加后变了（密封失效）", i+1)
		}
	}
	// 块头只写序号：同一块在两次切分里文本相同（不含总数）。
	_ = strings.Contains
}

// ---------- mergeHistory 端到端（用 server 的默认配置） ----------

func TestMergeHistoryBlocksAndTail(t *testing.T) {
	srv := &server{cfg: defaultConfig()}
	// 300 段交替对话（600 项）：提前合并应触发（300 段 > 90）。
	var items []interface{}
	for i := 0; i < 600; i++ {
		if i%2 == 0 {
			items = append(items, tMsg("user", fmt.Sprintf("u%d", i)))
		} else {
			items = append(items, tMsg("assistant", fmt.Sprintf("a%d", i)))
		}
	}
	payload := map[string]interface{}{"input": items}
	if !srv.mergeHistory(payload, "test") {
		t.Fatal("mergeHistory 返回 false，期望合并")
	}
	merged, _ := payload["input"].([]interface{})
	// tail = 最后 30 段 = 59 项（第 271 段从第 542 项 assistant 开始）；
	// head = 270 段 → 14 块（20×13 + 10）。合计 14 + 59 = 73 项。
	if len(merged) != 73 {
		t.Fatalf("合并后 %d 项，期望 73（14 块 + 59 项尾部）", len(merged))
	}
	if got := countRuns(merged); got != 30 {
		t.Errorf("合并后段数=%d，期望 30", got)
	}
	// 前 14 项是历史块（user 消息，文本含“[历史块 N]”）。
	for i := 0; i < 14; i++ {
		m, ok := merged[i].(map[string]interface{})
		if !ok || m["role"] != "user" {
			t.Fatalf("第 %d 项不是历史块 user 消息：%v", i, merged[i])
		}
		c, _ := m["content"].([]interface{})
		txt, _ := c[0].(map[string]interface{})["text"].(string)
		if !strings.Contains(txt, "[历史块 "+fmt.Sprint(i+1)+"]") {
			t.Errorf("第 %d 块文本里没有“[历史块 %d]”", i+1, i+1)
		}
	}
	// 尾部是最后 30 段原样：第一项是原 input 的第 542 项（assistant a541）。
	tailFirst, _ := merged[14].(map[string]interface{})
	c, _ := tailFirst["content"].([]interface{})
	txt, _ := c[0].(map[string]interface{})["text"].(string)
	if txt != "a541" {
		t.Errorf("尾部第一项文本=%q，期望 a541（最后 30 段从第 542 项开始）", txt)
	}
}

// ---------- v3：加密内容报错判定与最小剥离 ----------

const tOpaque = "gAAAAABabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnop" // 98 字符不透明串：≥32 但 <256，v3.2 起在文本里必须原样保留（路径/编号量级）

// tCipher 是未标记长串的合成样本，只有显式字段或块才表示加密内容。
const tCipher = "gAAAAAB" + "k9Xf2Qz7Lp4Wd8Rt6Yu3Io1Ps5As0Dj" +
	"k9Xf2Qz7Lp4Wd8Rt6Yu3Io1Ps5As0Dj" + "k9Xf2Qz7Lp4Wd8Rt6Yu3Io1Ps5As0Dj" +
	"k9Xf2Qz7Lp4Wd8Rt6Yu3Io1Ps5As0Dj" + "k9Xf2Qz7Lp4Wd8Rt6Yu3Io1Ps5As0Dj" +
	"k9Xf2Qz7Lp4Wd8Rt6Yu3Io1Ps5As0Dj" + "k9Xf2Qz7Lp4Wd8Rt6Yu3Io1Ps5As0Dj" +
	"k9Xf2Qz7Lp4Wd8Rt6Yu3Io1Ps5As0Dj" + "k9Xf2Qz7Lp4Wd8Rt6Yu3Io1Ps5As0Dj"

func TestTextLooksEncryptedContent(t *testing.T) {
	realErr := `{"error":{"code":"invalid_encrypted_content","message":"Encrypted function output content could not be decrypted or decoded.","type":"invalid_request_error"}}`
	if !textLooksEncryptedContent(realErr) {
		t.Errorf("实测错误原文应命中加密内容判定")
	}
	variant := `{"error":{"code":"invalid_encrypted_content","message":"Encrypted content is invalid for this conversation."}}`
	if !textLooksEncryptedContent(variant) {
		t.Errorf("同 code 的变体 message 应命中")
	}
	if textLooksEncryptedContent("This session has reached the limit of 100 requests. Please start a new session to continue.") {
		t.Errorf("会话已满的原文不应命中加密内容判定")
	}
	if textLooksEncryptedContent("当前会话模型已回复 105 轮，达到上限。session_turn_limit_exceeded") {
		t.Errorf("轮数已满的原文不应命中加密内容判定")
	}
	if !httpStatusLooksEncryptedContent(400, realErr) {
		t.Errorf("HTTP 400 + 实测原文应命中")
	}
	if httpStatusLooksEncryptedContent(200, realErr) {
		t.Errorf("HTTP 200 不应命中（状态门槛）")
	}
}

func TestEventIsEncryptedContent(t *testing.T) {
	failed := map[string]interface{}{
		"type": "response.failed",
		"response": map[string]interface{}{
			"error": map[string]interface{}{
				"code":    "invalid_encrypted_content",
				"message": "Encrypted function output content could not be decrypted or decoded.",
			},
		},
	}
	if !eventIsEncryptedContent(failed) {
		t.Errorf("response.failed + invalid_encrypted_content 应命中")
	}
	// 正常完成事件里即使出现同样的词，也不是错误事件，不得命中
	// （2026-11-26 SSE 误判修复的门：只对真正的错误事件判定）。
	completed := map[string]interface{}{
		"type": "response.completed",
		"response": map[string]interface{}{
			"error": nil,
			"output": []interface{}{map[string]interface{}{
				"type": "message",
				"content": []interface{}{map[string]interface{}{
					"type": "output_text",
					"text": "the error was: Encrypted function output content could not be decrypted or decoded.",
				}},
			}},
		},
	}
	if eventIsEncryptedContent(completed) {
		t.Errorf("正常完成事件不得命中加密内容判定")
	}
	if findEncryptedContentEvent([]map[string]interface{}{completed, failed}) == nil {
		t.Errorf("findEncryptedContentEvent 应找到 failed 事件")
	}
	if findEncryptedContentEvent([]map[string]interface{}{completed}) != nil {
		t.Errorf("只有正常事件时 findEncryptedContentEvent 应返回 nil")
	}
}

func TestSanitizeInputForEncryptedRetry(t *testing.T) {
	// 1) 干净 input：一项都不改。
	clean := map[string]interface{}{"input": []interface{}{
		tMsg("user", "hello"),
		tFCO("c1"),
		tReasoning("r1"),
	}}
	if n := sanitizeInputForEncryptedRetry(clean); n != 0 {
		t.Fatalf("干净 input 改动数=%d，期望 0", n)
	}

	for _, output := range []string{tCipher, tOpaque, "读取完成，校验值 " + tCipher + " 后续还有明文结尾"} {
		payload := map[string]interface{}{"input": []interface{}{
			map[string]interface{}{"type": "function_call_output", "call_id": "c2", "output": output},
		}}
		if n := sanitizeInputForEncryptedRetry(payload); n != 0 || payload["input"].([]interface{})[0].(map[string]interface{})["output"] != output {
			t.Fatal("未标记长串不应被清理或引发重试")
		}
	}

	// 4) reasoning：只删 encrypted_content 字段，summary 保留。
	rs := tReasoning("r9")
	rs["encrypted_content"] = tOpaque
	rp := map[string]interface{}{"input": []interface{}{rs}}
	if n := sanitizeInputForEncryptedRetry(rp); n != 1 {
		t.Fatalf("reasoning 改动数=%d，期望 1", n)
	}
	gotR := rp["input"].([]interface{})[0].(map[string]interface{})
	if _, present := gotR["encrypted_content"]; present {
		t.Errorf("reasoning.encrypted_content 应被删掉")
	}
	if _, present := gotR["summary"]; !present {
		t.Errorf("reasoning.summary 应保留")
	}

	// 5) v3.2：function_call 参数一律不动（模型写的明文命令，路径在
	// 里面；即使含 ≥256 长串也不抠）。
	fc := tFC("c5")
	fcArgs := `{"path":"a.txt","blob":"` + tCipher + `"}`
	fc["arguments"] = fcArgs
	fp := map[string]interface{}{"input": []interface{}{fc}}
	if n := sanitizeInputForEncryptedRetry(fp); n != 0 {
		t.Fatalf("参数改动数=%d，期望 0（v3.2 起参数豁免）", n)
	}
	if args := fp["input"].([]interface{})[0].(map[string]interface{})["arguments"].(string); args != fcArgs {
		t.Errorf("参数应原样保留，实际=%q", args)
	}

	// 6) message 项：不在处理范围内，原样不动（即使文本里有长串）。
	mp := map[string]interface{}{"input": []interface{}{tMsg("user", "看这段 "+tOpaque)}}
	if n := sanitizeInputForEncryptedRetry(mp); n != 0 {
		t.Errorf("message 项不应被改动，改动数=%d", n)
	}

	// 7) 数组型工具返回：文本块原样保留，encrypted_content 块换短注块。
	arrOut := []interface{}{
		map[string]interface{}{"type": "input_text", "text": "前文 " + tCipher + " 后文"},
		map[string]interface{}{"type": "encrypted_content", "encrypted_content": tOpaque},
	}
	ap := map[string]interface{}{"input": []interface{}{
		map[string]interface{}{"type": "custom_tool_call_output", "call_id": "c7", "output": arrOut},
	}}
	if n := sanitizeInputForEncryptedRetry(ap); n != 1 {
		t.Fatalf("数组工具返回改动数=%d，期望 1", n)
	}
	blocks := ap["input"].([]interface{})[0].(map[string]interface{})["output"].([]interface{})
	b0 := blocks[0].(map[string]interface{})
	if txt, _ := b0["text"].(string); txt != "前文 "+tCipher+" 后文" {
		t.Errorf("文本块应逐字保留，实际=%q", txt)
	}
	b1 := blocks[1].(map[string]interface{})
	if b1["type"] != "input_text" || b1["text"] != encryptedOutputNote {
		t.Errorf("encrypted_content 块应换成文本短注块，实际=%v", b1)
	}
}

func TestStripInputToolOutputsEncrypted(t *testing.T) {
	// 低于合并门槛时，仅清理显式块和字段。
	fcoStr := map[string]interface{}{"type": "function_call_output", "call_id": "v1", "output": tCipher}
	fcoBlock := map[string]interface{}{"type": "custom_tool_call_output", "call_id": "v2", "output": []interface{}{
		map[string]interface{}{"type": "input_text", "text": "正常明文块"},
		map[string]interface{}{"type": "encrypted_content", "encrypted_content": tOpaque},
	}}
	fcoField := map[string]interface{}{"type": "function_call_output", "call_id": "v3",
		"output": "明文结果保留", "encrypted_content": tCipher}
	fcoMap := map[string]interface{}{"type": "function_call_output", "call_id": "v4",
		"output": map[string]interface{}{"encrypted_content": tCipher}}
	payload := map[string]interface{}{"input": []interface{}{
		tMsg("user", "继续"), fcoStr, fcoBlock, fcoField, fcoMap,
	}}
	if n := stripInputToolOutputsEncrypted(payload); n != 3 {
		t.Fatalf("常开剥离改动数=%d，期望 3", n)
	}
	items := payload["input"].([]interface{})
	if got := items[1].(map[string]interface{})["output"]; got != tCipher {
		t.Errorf("无标记字符串应保留，实际=%v", got)
	}
	blocks := items[2].(map[string]interface{})["output"].([]interface{})
	if txt := blocks[0].(map[string]interface{})["text"]; txt != "正常明文块" {
		t.Errorf("同数组里的明文块应保留，实际=%v", txt)
	}
	b1 := blocks[1].(map[string]interface{})
	if b1["type"] != "input_text" || b1["text"] != encryptedOutputNote {
		t.Errorf("encrypted_content 块应换文本短注块，实际=%v", b1)
	}
	it3 := items[3].(map[string]interface{})
	if _, present := it3["encrypted_content"]; present {
		t.Errorf("项级 encrypted_content 字段应被删掉")
	}
	if got := it3["output"]; got != "明文结果保留" {
		t.Errorf("删字段后明文 output 应保留，实际=%v", got)
	}
	if got := items[4].(map[string]interface{})["output"]; got != encryptedOutputNote {
		t.Errorf("字段形式的 output 应整段换短注，实际=%v", got)
	}

	// 2) reasoning 的 encrypted_content 原样保留（常开剥离绝不碰思考）。
	rs := tReasoning("rv")
	rs["encrypted_content"] = tCipher
	rp := map[string]interface{}{"input": []interface{}{rs}}
	if n := stripInputToolOutputsEncrypted(rp); n != 0 {
		t.Fatalf("reasoning 改动数=%d，期望 0", n)
	}
	if got := rp["input"].([]interface{})[0].(map[string]interface{})["encrypted_content"]; got != tCipher {
		t.Errorf("reasoning.encrypted_content 应原样保留，实际=%v", got)
	}

	// 3) agent_message 不在范围内：带 encrypted_content 块也不动
	// （它由合并/重试路径处理）。
	am := tAgentMsg()
	am["content"] = []interface{}{
		map[string]interface{}{"type": "encrypted_content", "encrypted_content": tCipher},
	}
	ap := map[string]interface{}{"input": []interface{}{am}}
	if n := stripInputToolOutputsEncrypted(ap); n != 0 {
		t.Fatalf("agent_message 改动数=%d，期望 0", n)
	}

	// 4) 明文工具输出原样保留：普通文本、带路径的文本、纯明文块数组。
	plainOut := "编译成功，输出文件 C:\\Users\\hlmid\\Desktop\\StarNote\\app.apk，大小 12 MB"
	plain := map[string]interface{}{"input": []interface{}{
		tFCO("p1"),
		map[string]interface{}{"type": "function_call_output", "call_id": "p2", "output": plainOut},
		map[string]interface{}{"type": "custom_tool_call_output", "call_id": "p3", "output": []interface{}{
			map[string]interface{}{"type": "input_text", "text": "第一块明文"},
			map[string]interface{}{"type": "input_text", "text": "第二块明文"},
		}},
	}}
	if n := stripInputToolOutputsEncrypted(plain); n != 0 {
		t.Fatalf("明文工具输出改动数=%d，期望 0", n)
	}
	if got := plain["input"].([]interface{})[1].(map[string]interface{})["output"]; got != plainOut {
		t.Errorf("明文 output 应原样保留，实际=%v", got)
	}

	// 6) 字符串 input（非数组）不处理。
	sp := map[string]interface{}{"input": "hello"}
	if n := stripInputToolOutputsEncrypted(sp); n != 0 {
		t.Fatalf("字符串 input 改动数=%d，期望 0", n)
	}
}

func TestEventCarriesModelContent(t *testing.T) {
	cases := []struct {
		name string
		evt  map[string]interface{}
		want bool
	}{
		{"created 不算", map[string]interface{}{"type": "response.created"}, false},
		{"in_progress 不算", map[string]interface{}{"type": "response.in_progress"}, false},
		{"reasoning added 不算", map[string]interface{}{"type": "response.output_item.added", "item": map[string]interface{}{"type": "reasoning"}}, false},
		{"reasoning summary delta 不算", map[string]interface{}{"type": "response.reasoning_summary_text.delta"}, false},
		{"reasoning done 不算", map[string]interface{}{"type": "response.output_item.done", "item": map[string]interface{}{"type": "reasoning"}}, false},
		{"正文 delta 算", map[string]interface{}{"type": "response.output_text.delta"}, true},
		{"函数参数 delta 算", map[string]interface{}{"type": "response.function_call_arguments.delta"}, true},
		{"custom 工具输入 delta 算", map[string]interface{}{"type": "response.custom_tool_call_input.delta"}, true},
		{"function_call done 算", map[string]interface{}{"type": "response.output_item.done", "item": map[string]interface{}{"type": "function_call"}}, true},
		{"message done 算", map[string]interface{}{"type": "response.output_item.done", "item": map[string]interface{}{"type": "message"}}, true},
		{"completed 算", map[string]interface{}{"type": "response.completed"}, true},
		{"failed 不算", map[string]interface{}{"type": "response.failed"}, false},
	}
	for _, c := range cases {
		if got := eventCarriesModelContent(c.evt); got != c.want {
			t.Errorf("%s：eventCarriesModelContent = %v，期望 %v", c.name, got, c.want)
		}
	}
}

func TestEncryptedContentRetryConfig(t *testing.T) {
	if !defaultConfig().EncryptedContentRetry {
		t.Errorf("encrypted_content_retry 默认应为 true")
	}
	cfg := defaultConfig()
	if err := parseYAMLConfig([]byte("encrypted_content_retry: false\n"), cfg); err != nil {
		t.Fatalf("解析 encrypted_content_retry 出错: %v", err)
	}
	if cfg.EncryptedContentRetry {
		t.Errorf("配置 false 后应关闭")
	}
}

func postPayload(t *testing.T, s *server, path string, payload map[string]interface{}) *httptest.ResponseRecorder {
	t.Helper()
	body, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, path, bytes.NewReader(body))
	req.Header.Set("originator", "test-client")
	w := httptest.NewRecorder()
	s.ServeHTTP(w, req)
	return w
}

// 捕获 JSON 数据而非仅断言清理函数的返回值，包括大整数的十进制表示。
func capturePayloads(t *testing.T) (*server, <-chan map[string]interface{}) {
	t.Helper()
	received := make(chan map[string]interface{}, 4)
	s := tKeyPoolServer(t, func(w http.ResponseWriter, r *http.Request) {
		dec := json.NewDecoder(r.Body)
		dec.UseNumber()
		var req map[string]interface{}
		if err := dec.Decode(&req); err != nil {
			t.Error(err)
		}
		received <- req
		_, _ = io.WriteString(w, tPoolSSE)
	}, []string{"test-main"}, nil)
	return s, received
}

func TestToolOutputFidelity(t *testing.T) {
	hash := strings.Repeat("a", 64)
	build := "构建失败\n" + hash + "\n退出码 7"
	path := "/home/user/path/to/build/results/wonderful.out"
	jsonText := "{\"status\":\"FAIL\", \"sha256\":\"" + hash + "\"}"
	business := map[string]interface{}{"status": "FAIL", "sha256": hash, "job": json.Number("9007199254740993"), "amount": json.Number("1.2300")}
	var outputs = []interface{}{
		"开头 " + strings.Repeat("a", 31) + " 尾部",
		"开头 " + strings.Repeat("a", 32) + " 尾部",
		"开头 " + strings.Repeat("a", 255) + " 尾部",
		"开头 " + strings.Repeat("a", 256) + " 尾部",
		"开头\n" + strings.Repeat("a", 256) + "\n尾部",
		build, jsonText, path, "artifact=" + path,
		"uuid=94cb92a7-199a-40cf-95bb-a02f4fcd88d9", tCipher, "encrypted_content: " + tCipher,
		business, []interface{}{map[string]interface{}{"text": hash, "value": "business json"}},
		"", []interface{}{}, nil,
		[]interface{}{map[string]interface{}{"type": "input_text", "text": build}},
		[]interface{}{map[string]interface{}{"type": "input_text", "text": ""}, map[string]interface{}{"type": "input_text", "text": tCipher}, map[string]interface{}{"type": "input_image", "image_url": "data:image/png;base64," + tCipher}},
	}
	s, received := capturePayloads(t)
	for i, output := range outputs {
		t.Run(strconv.Itoa(i), func(t *testing.T) {
			old, recent := tFCO("old"), tCCTO("recent")
			old["output"], recent["output"] = output, output
			input := []interface{}{tFC("old"), old}
			w := postPayload(t, s, apiResponses, map[string]interface{}{"input": input})
			if w.Code != 200 {
				t.Fatalf("short request failed: %d", w.Code)
			}
			got := (<-received)["input"].([]interface{})
			if !reflect.DeepEqual(input, got) {
				t.Fatalf("ordinary output changed: %v", got)
			}
			for j := 0; j < 89; j++ {
				input = append(input, tMsg("user", "u"), tMsg("assistant", "a"))
			}
			input = append(input, tMsg("user", "next"), tCTC("recent"), recent)
			w = postPayload(t, s, apiResponses, map[string]interface{}{"input": input})
			if w.Code != 200 {
				t.Fatalf("long request failed: %d", w.Code)
			}
			got = (<-received)["input"].([]interface{})
			if len(got) != 64 || !reflect.DeepEqual(got[len(got)-2:], input[len(input)-2:]) {
				t.Fatalf("merged tail changed, len=%d", len(got))
			}
			head := textOf(got[0].(map[string]interface{})["content"])
			if strings.Count(head, "call_id=old") != 2 || strings.Contains(head, "可重新读取") || strings.Contains(head, encryptedOutputNote) {
				t.Fatalf("bad history: %s", head)
			}
			want := ""
			switch v := output.(type) {
			case string:
				want = v
			case []interface{}:
				switch len(v) {
				case 0:
					want = "[]"
				case 1:
					if v[0].(map[string]interface{})["type"] == "input_text" {
						want = build
					} else {
						raw, _ := json.Marshal(v)
						want = string(raw)
					}
				default:
					want = "\n" + tCipher + "\n[非文本块 input_image 未传送：合并历史仅支持文本]"
				}
			default:
				raw, _ := json.Marshal(output)
				want = string(raw)
			}
			if !strings.Contains(head, "工具结果（call_id=old）]\n"+want+"\n") {
				t.Errorf("missing exact merged output: %q", want)
			}
		})
	}
}

func TestToolOutputExplicitMarkers(t *testing.T) {
	image := map[string]interface{}{"type": "input_image", "image_url": "data:image/png;base64," + tCipher}
	plain := map[string]interface{}{"type": "input_text", "text": "build\n" + tCipher}
	mixed := copyItemMap(plain)
	mixed["encrypted_content"] = "short"
	note := map[string]interface{}{"type": "input_text", "text": encryptedOutputNote}
	for _, tc := range []struct {
		name        string
		input, want interface{}
	}{
		{"same-block", mixed, plain},
		{"same-map", map[string]interface{}{"status": "FAIL", "digest": tOpaque, "encrypted_content": "short"}, map[string]interface{}{"status": "FAIL", "digest": tOpaque}},
		{"encrypted-object", map[string]interface{}{"encrypted_content": "short"}, encryptedOutputNote},
		{"marked", map[string]interface{}{"type": "encrypted", "data": "short"}, encryptedOutputNote},
		{"blocks", []interface{}{mixed, image, map[string]interface{}{"type": "encrypted", "text": "short"}, map[string]interface{}{"type": "encrypted_content", "encrypted_content": "short"}, plain}, []interface{}{plain, image, note, note, plain}},
		{"only-block", []interface{}{map[string]interface{}{"encrypted_content": "short"}}, []interface{}{note}},
		{"no-output", nil, encryptedOutputNote},
		{"empty-string", "", ""},
		{"empty-array", []interface{}{}, []interface{}{}},
		{"ok", "ok", "ok"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			item := tCCTO("test")
			item["encrypted_content"] = strings.Repeat("x", 36)
			item["output"] = tc.input
			if tc.input == nil {
				delete(item, "output")
			}
			before, _ := json.Marshal(item)
			want := tCCTO("test")
			want["output"] = tc.want
			for _, clean := range []func(map[string]interface{}) int{stripInputToolOutputsEncrypted, sanitizeInputForEncryptedRetry} {
				payload := map[string]interface{}{"input": []interface{}{item}}
				if clean(payload) != 1 || clean(payload) != 0 || !reflect.DeepEqual(payload["input"], []interface{}{want}) {
					t.Fatalf("unexpected cleanup: %#v", payload["input"])
				}
			}
			if !reflect.DeepEqual(sanitizeTailItem(item, true), want) || !reflect.DeepEqual(sanitizeTailItem(item, false), item) {
				t.Fatal("tail policy differs")
			}
			var head strings.Builder
			renderHistoryItem(item, 1, &head, true)
			if strings.Contains(head.String(), "short") || strings.Contains(head.String(), "可重新读取") || strings.Contains(head.String(), "encrypted_content") {
				t.Fatalf("head leaked encrypted content: %s", head.String())
			}
			if tc.name == "blocks" && (strings.Count(head.String(), tCipher) != 2 || !strings.Contains(head.String(), "input_image")) {
				t.Fatal("merged head lost text or image notice")
			}
			after, _ := json.Marshal(item)
			if !bytes.Equal(before, after) {
				t.Fatal("cleanup mutated source")
			}
		})
	}
}

func TestParallelToolPairing(t *testing.T) {
	s, received := capturePayloads(t)
	calls := func(prefix string) []interface{} {
		a, b := tFC(prefix+"1"), tFC(prefix+"2")
		a["arguments"], b["arguments"] = "arg-1-"+tCipher, "arg-2-"+tCipher
		ra, rb := tFCO(prefix+"1"), tFCO(prefix+"2")
		ra["output"], rb["output"] = "result-1-"+tCipher, "result-2-"+tCipher
		return []interface{}{a, b, rb, ra}
	}
	input := calls("old")
	for i := 0; i < 89; i++ {
		input = append(input, tMsg("user", "u"), tMsg("assistant", "a"))
	}
	input = append(input, tMsg("user", "next"))
	input = append(input, calls("new")...)
	if w := postPayload(t, s, apiResponses, map[string]interface{}{"input": input}); w.Code != 200 {
		t.Fatal(w.Code)
	}
	got := (<-received)["input"].([]interface{})
	if !reflect.DeepEqual(got[len(got)-4:], calls("new")) {
		t.Fatal("reversed same-name results lost their call_id")
	}
	head := textOf(got[0].(map[string]interface{})["content"])
	for _, id := range []string{"1", "2"} {
		for _, prefix := range []string{"arg-", "result-"} {
			if !strings.Contains(head, "call_id=old"+id+"）]\n"+prefix+id+"-"+tCipher+"\n") {
				t.Fatalf("old call pairing changed (%s%s)", prefix, id)
			}
		}
	}
}

// 在任一入口，失败都必须以 HTTP 错误或唯一的 SSE error 结束。
// 禁止尾随成功事件、正常结束标记和可被当作回复保存的聚合结果。
func checkGenerationFailure(t *testing.T, w *httptest.ResponseRecorder, streamed bool, status int, message string) {
	t.Helper()
	var obj map[string]interface{}
	body := w.Body.String()
	if streamed {
		if w.Code != 200 || !strings.HasPrefix(w.Header().Get("Content-Type"), "text/event-stream") || strings.Count(body, "event: error\n") != 1 {
			t.Fatalf("expected one terminal SSE error, status=%d body=%s", w.Code, body)
		}
		events, err := collectEvents(context.Background(), io.NopCloser(strings.NewReader(body)))
		if err != nil || len(events) == 0 {
			t.Fatalf("invalid failure stream: %v", err)
		}
		obj = events[len(events)-1]
	} else {
		if w.Code != status || json.Unmarshal(w.Body.Bytes(), &obj) != nil {
			t.Fatalf("expected HTTP %d JSON error, status=%d body=%s", status, w.Code, body)
		}
		for _, key := range []string{"choices", "content", "output", "response"} {
			if _, ok := obj[key]; ok {
				t.Fatalf("failure includes aggregated %s", key)
			}
		}
	}
	detail, _ := obj["error"].(map[string]interface{})
	msg, _ := detail["message"].(string)
	if obj["type"] != "error" || obj["status"] != float64(status) || msg == "" || !strings.Contains(msg, message) {
		t.Fatalf("expected status=%d message containing %q, got %s", status, message, body)
	}
	for _, flag := range []string{"response.completed", "[DONE]", "message_stop", "\"finish_reason\":\"stop\"", "\"finish_reason\":\"tool_calls\"", "\"stop_reason\":\"end_turn\"", "\"stop_reason\":\"tool_use\"", "\"status\":\"completed\""} {
		if strings.Contains(body, flag) {
			t.Fatalf("success marker %q on failure: %s", flag, body)
		}
	}
}

func TestUpstreamFailureMatrix(t *testing.T) {
	const partial = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n\n"
	const created = "event: response.created\r\ndata: {\"response\":{\"status\":\"in_progress\"}}\r\n\r\n"
	const failed = "data: {\"type\":\"response.failed\",\"response\":{\"status\":\"failed\",\"error\":{\"message\":\"generation failed\",\"code\":\"model_error\"}}}\n\n"
	const incomplete = "data: {\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"}}}\n\n"
	for _, tc := range []struct {
		name       string
		httpStatus int
		body       string
		want       int
		msg        string
	}{
		{"http-json", 422, "{\"error\":{\"code\":\"invalid_input\",\"message\":\"reject\"}}", 422, "reject"},
		{"http-unavailable", 503, "upstream down", 503, "upstream down"},
		{"http-redirect", 307, "wrong endpoint", 307, "wrong endpoint"},
		{"sse-error", 200, "data: {\"type\":\"error\",\"message\":\"bad input\",\"code\":\"invalid_request\",\"status_code\":422}\n\n" + tPoolSSE, 422, "bad input"},
		{"sse-error-name", 200, "event: error\r\ndata: {\"message\":\"name only\"}\r\n\r\n" + tPoolSSE, 502, "name only"},
		{"sse-error-text", 200, "event: error\ndata: provider failed\n\n" + tPoolSSE, 502, "provider failed"},
		{"sse-failed", 200, created + failed + tPoolSSE, 502, "generation failed"},
		{"sse-incomplete", 200, partial + incomplete + tPoolSSE, 502, "max_output_tokens"},
		{"embedded-failure", 200, "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"failed\",\"error\":{\"message\":\"inner failure\"}}}\n\n", 502, "inner failure"},
		{"nested-error", 200, "data: {\"type\":\"response.in_progress\",\"response\":{\"error\":{\"message\":\"nested error\",\"status\":429}}}\n\n" + tPoolSSE, 429, "nested error"},
		{"midstream-error", 200, partial + failed + tPoolSSE, 502, "generation failed"},
		{"midstream-turn-limit", 200, partial + "data: {\"type\":\"error\",\"message\":\"session_turn_limit_exceeded\"}\n\n", 502, "session_turn_limit_exceeded"},
		{"midstream-session-full", 200, partial + "data: {\"type\":\"error\",\"message\":\"session_limit\"}\n\n", 502, "session_limit"},
		{"unexpected-disconnect", 200, partial, 502, "unexpected EOF"},
		{"empty", 204, "", 502, "EOF"},
		{"only-created", 200, created, 502, "EOF"},
		{"missing-terminal", 200, partial, 502, "EOF"},
		{"done-alone", 200, partial + "data: [DONE]\n\n" + tPoolSSE, 502, "EOF"},
		{"invalid-json", 200, partial + "data: {broken}\n\n" + tPoolSSE, 502, "JSON"},
		{"invalid-last-frame", 200, partial + "data: {", 502, "JSON"},
		{"empty-event", 200, "data: {}\n\n" + tPoolSSE, 502, "event type"},
		{"malformed-delta", 200, "data: {\"type\":\"response.output_text.delta\",\"delta\":4}\n\n" + tPoolSSE, 502, "delta"},
		{"malformed-completed", 200, "data: {\"type\":\"response.completed\",\"response\":false}\n\n", 502, "response object"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			s := tKeyPoolServer(t, func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				if tc.name == "http-redirect" {
					w.Header().Set("Location", "/should-not-follow")
				}
				if tc.name == "unexpected-disconnect" {
					w.Header().Set("Content-Length", strconv.Itoa(len(tc.body)+100))
				}
				w.WriteHeader(tc.httpStatus)
				_, _ = io.WriteString(w, tc.body)
			}, []string{"test-main"}, []string{"test-claude"})
			for _, path := range []string{apiResponses, apiChat, apiMessages} {
				for _, stream := range []bool{false, true} {
					for _, model := range []string{"gpt-test", "claude-test"} {
						t.Run(fmt.Sprintf("%s%s/stream=%t", model, path, stream), func(t *testing.T) {
							before := calls.Load()
							w := tKeyPoolRequest(s, path, model, stream)
							checkGenerationFailure(t, w, stream && successfulStatus(tc.httpStatus), tc.want, tc.msg)
							if calls.Load() != before+1 {
								t.Fatal("unexpected replay")
							}
							if stream && strings.HasPrefix(tc.body, partial) && !strings.Contains(w.Body.String(), "partial") {
								t.Fatal("lost an already received delta")
							}
						})
					}
				}
			}
		})
	}
}

func TestRetryHTTPErrorAfterSSEHeaders(t *testing.T) {
	for _, path := range []string{apiResponses, apiChat, apiMessages} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%t", path, stream), func(t *testing.T) {
				var calls atomic.Int32
				s := tKeyPoolServer(t, func(w http.ResponseWriter, r *http.Request) {
					if calls.Add(1) == 1 {
						_, _ = io.WriteString(w, "data: {\"type\":\"response.created\",\"response\":{\"id\":\"discard-first\"}}\n\ndata: {\"type\":\"error\",\"message\":\"session_full\"}\n\n")
						return
					}
					w.WriteHeader(503)
					_, _ = io.WriteString(w, "retry refused")
				}, []string{"test-main"}, nil)
				w := tKeyPoolRequest(s, path, "gpt-test", stream)
				checkGenerationFailure(t, w, stream, 503, "retry refused")
				if calls.Load() != 2 || strings.Contains(w.Body.String(), "discard-first") {
					t.Fatal("incorrect retry state")
				}
			})
		}
	}
}

func TestUpstreamTimeouts(t *testing.T) {
	for _, path := range []string{apiResponses, apiChat, apiMessages} {
		for _, stream := range []bool{false, true} {
			for _, sentHeaders := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/stream=%t/headers=%t", path, stream, sentHeaders), func(t *testing.T) {
					t.Parallel()
					s := tKeyPoolServer(t, func(w http.ResponseWriter, r *http.Request) {
						_, _ = io.Copy(io.Discard, r.Body)
						if sentHeaders {
							_, _ = io.WriteString(w, "data: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n\n")
							w.(http.Flusher).Flush()
						}
						select {
						case <-r.Context().Done():
						case <-time.After(5 * time.Second):
							t.Error("upstream request did not time out")
						}
					}, []string{"test-main"}, nil)
					s.cfg.UpstreamTimeoutSeconds = 1
					w := tKeyPoolRequest(s, path, "gpt-test", stream)
					checkGenerationFailure(t, w, stream && sentHeaders, 504, "deadline exceeded")
				})
			}
		}
	}
}

func TestCompactForwarding(t *testing.T) {
	const compact = " {\"object\":\"response.compaction\",\"output\":[{\"type\":\"compaction\",\"encrypted_content\":\"sealed-result\"}]}\n"
	const unsupported = " \n{\"error\":{\"message\":\"compact unsupported\",\"code\":\"not_supported\"}}\n"
	for _, tc := range []struct {
		name, model, style   string
		limited, replacement bool
		status               int
	}{
		{"main", "gpt-test", "", true, false, 200},
		{"main-error", "gpt-test", "", true, false, 404},
		{"claude", "claude-test", "", false, false, 201},
		{"claude-replacement", "claude-test", "", false, true, 200},
		{"provider", "alias", "responses", true, false, 200},
		{"provider-replacement", "alias", "responses", true, true, 200},
		{"provider-chat", "alias", "chat", false, false, 501},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := compact
			if tc.status >= 400 {
				body = unsupported
			}
			var calls atomic.Int32
			request := map[string]interface{}{
				"model": tc.model, "input": tProviderHistory(), "instructions": "compact these items",
				"previous_response_id": "prev", "metadata": map[string]interface{}{"batch": "a"},
			}
			want := copyItemMap(request)
			if tc.style != "" {
				want["model"] = "upstream-name"
			}
			mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				if r.Method != http.MethodPost || r.URL.Path != "/v1/responses/compact" || r.Header.Get("Accept") != "application/json" || r.Header.Get("Content-Type") != "application/json" {
					t.Error("compact did not use the JSON compact endpoint")
				}
				var got map[string]interface{}
				if err := json.NewDecoder(r.Body).Decode(&got); err != nil || !reflect.DeepEqual(got, want) {
					t.Error("compact payload was merged, stripped or given generation parameters")
				}
				if (r.Header.Get("X-Session-Id") != "") != tc.limited || r.Header.Get("X-Session-Id") != r.Header.Get("X-Client-Request-Id") {
					t.Error("incorrect window headers")
				}
				switch {
				case tc.style != "":
					if r.Header.Get("Authorization") != "Bearer test-provider" || r.Header.Get("originator") != "provider-override" {
						t.Error("provider routing or header precedence lost")
					}
				case tc.model == "claude-test":
					if r.Header.Get("Authorization") != "Bearer test-claude" {
						t.Error("wrong Claude pool")
					}
					if tc.replacement && (r.Header.Get("originator") != "" || r.Header.Get("anthropic-version") == "") {
						t.Error("Claude replacement policy lost")
					}
				default:
					if r.Header.Get("Authorization") != "Bearer test-gpt" {
						t.Error("wrong main pool")
					}
				}
				if !tc.replacement && tc.style == "" && r.Header.Get("originator") != "test-client" {
					t.Error("client header lost")
				}
				w.Header().Set("Content-Type", "application/json; charset=utf-8")
				w.Header().Set("X-Request-Id", "upstream-request")
				w.WriteHeader(tc.status)
				_, _ = io.WriteString(w, body)
			}))
			defer mock.Close()
			cfg := defaultConfig()
			cfg.HeaderReplacement = tc.replacement
			cfg.Upstream = mock.URL + "/v1/"
			var pools [][]string
			if tc.style != "" {
				cfg.Upstream = "https://example.invalid"
				pc := tProviderConfig("compact", mock.URL+"/v1/", tc.style, tc.limited, tc.model)
				pc.UpstreamModel = "upstream-name"
				pc.Headers = map[string]string{"originator": "provider-override"}
				cfg.Providers = []providerConfig{pc}
				pools = [][]string{{"test-provider"}}
			}
			s := tProviderServer(t, cfg, pools)
			w := postPayload(t, s, apiCompact, request)
			if calls.Load() != 1 || w.Code != tc.status || w.Body.String() != body || w.Header().Get("Content-Type") != "application/json; charset=utf-8" || w.Header().Get("X-Request-Id") != "upstream-request" {
				t.Fatalf("compact response changed: calls=%d status=%d", calls.Load(), w.Code)
			}
		})
	}
}

func TestCompactFailoverAndReadError(t *testing.T) {
	for _, provider := range []bool{false, true} {
		t.Run(fmt.Sprint(provider), func(t *testing.T) {
			var calls atomic.Int32
			mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				n := calls.Add(1)
				if r.URL.Path != apiCompact || r.Header.Get("Authorization") != fmt.Sprintf("Bearer test-%d", n) {
					t.Error("wrong endpoint or repeated candidate")
				}
				if n == 1 {
					w.WriteHeader(429)
					return
				}
				w.Header().Set("Retry-After", "10")
				w.WriteHeader(405)
				_, _ = io.WriteString(w, "compact unavailable")
			}))
			defer mock.Close()
			cfg := defaultConfig()
			cfg.Upstream = mock.URL
			var pools [][]string
			if provider {
				cfg.Providers = []providerConfig{tProviderConfig("compact", mock.URL, "chat", false, "gpt-test")}
				pools = [][]string{{"test-1", "test-2"}}
			}
			s := tProviderServer(t, cfg, pools)
			s.apiKeys = newKeyPool([]string{"test-1", "test-2"}, 0)
			w := postPayload(t, s, apiCompact, map[string]interface{}{"model": "gpt-test", "input": "hello"})
			if calls.Load() != 2 || w.Code != 405 || w.Body.String() != "compact unavailable" || w.Header().Get("Retry-After") != "10" {
				t.Fatalf("final upstream error lost, status=%d", w.Code)
			}
		})
	}
	s := tKeyPoolServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", "100")
		_, _ = io.WriteString(w, "{")
	}, []string{"test"}, nil)
	if w := postPayload(t, s, apiCompact, map[string]interface{}{"input": "hello"}); w.Code != 502 || !strings.Contains(w.Body.String(), "EOF") {
		t.Fatal("compact read error reported as a complete response")
	}
	if w := postPayload(t, s, apiCompact, map[string]interface{}{"model": "claude-test"}); w.Code != 503 {
		t.Fatal("missing pool was ignored")
	}
}

func TestEncryptedRecoveryOnlyExplicit(t *testing.T) {
	for _, tc := range []struct {
		name                 string
		marked, strip, retry bool
		wantCalls            int32
	}{
		{"no-target", false, false, true, 1},
		{"disabled", true, false, false, 1},
		{"already-cleaned", true, true, true, 1},
		{"minimal-retry", true, false, true, 2},
	} {
		for _, event := range []bool{false, true} {
			for _, stream := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/event=%t/stream=%t", tc.name, event, stream), func(t *testing.T) {
					var calls atomic.Int32
					plain := "构建失败\n" + tCipher + "\n退出码 7"
					item := tFCO("job")
					item["output"] = plain
					if tc.marked {
						item["encrypted_content"] = "short"
					}
					s := tKeyPoolServer(t, func(w http.ResponseWriter, r *http.Request) {
						n := calls.Add(1)
						var req map[string]interface{}
						if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
							t.Error(err)
							return
						}
						want := copyItemMap(item)
						if n == 2 || tc.strip {
							delete(want, "encrypted_content")
						}
						if !reflect.DeepEqual(req["input"], []interface{}{tFC("job"), want, tMsg("user", "keep")}) {
							t.Error("unexpected history modification")
						}
						if n == 1 {
							if event {
								_, _ = io.WriteString(w, "data: {\"type\":\"response.created\",\"response\":{\"id\":\"first-attempt\"}}\n\ndata: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"invalid_encrypted_content\",\"message\":\"decryption refused\"}}}\n\n")
							} else {
								w.WriteHeader(400)
								_, _ = io.WriteString(w, "invalid_encrypted_content")
							}
							return
						}
						_, _ = io.WriteString(w, tPoolSSE)
					}, []string{"test"}, nil)
					s.cfg.StripEncryptedOutputs = tc.strip
					s.cfg.EncryptedContentRetry = tc.retry
					w := postPayload(t, s, apiResponses, map[string]interface{}{"input": []interface{}{tFC("job"), item, tMsg("user", "keep")}, "stream": stream})
					if calls.Load() != tc.wantCalls {
						t.Fatalf("attempts=%d want=%d", calls.Load(), tc.wantCalls)
					}
					if tc.wantCalls == 2 {
						if w.Code != 200 || !strings.Contains(w.Body.String(), "ok") || strings.Contains(w.Body.String(), "first-attempt") {
							t.Fatal("retry lifecycle leaked or did not finish")
						}
					} else if event {
						checkGenerationFailure(t, w, stream, 502, "decryption refused")
					} else {
						checkGenerationFailure(t, w, false, 400, "invalid_encrypted_content")
					}
				})
			}
		}
	}
}

func TestChatProviderFailureMatrix(t *testing.T) {
	for _, tc := range []struct{ name, data, reason string }{
		{"length", "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n", "max_output_tokens"},
		{"filter", "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"},\"finish_reason\":\"content_filter\"}]}\n\n", "content_filter"},
		{"no-finish", "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\ndata: [DONE]\n\n", "EOF"},
		{"malformed", "data: not-json\n\n" + tChatSSE, "JSON"},
		{"bad-delta", "data: {\"choices\":[{\"delta\":false,\"finish_reason\":\"stop\"}]}\n\n", "delta"},
		{"named-error", "event: error\ndata: {\"message\":\"named failure\"}\n\n" + tChatSSE, "named failure"},
		{"failed-finish", "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"error\"}]}\n\n", "finish_reason=error"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { _, _ = io.WriteString(w, tc.data) }))
			defer upstream.Close()
			cfg := defaultConfig()
			cfg.Providers = []providerConfig{tProviderConfig("chat", upstream.URL, "chat", false, "alias")}
			s := tProviderServer(t, cfg, [][]string{{"test"}})
			for _, path := range []string{apiResponses, apiChat, apiMessages} {
				for _, stream := range []bool{false, true} {
					w := tKeyPoolRequest(s, path, "alias", stream)
					checkGenerationFailure(t, w, stream, 502, tc.reason)
				}
			}
		})
	}
}

func TestConvertedToolResultBlocks(t *testing.T) {
	s, received := capturePayloads(t)
	for _, path := range []string{apiChat, apiMessages} {
		t.Run(path, func(t *testing.T) {
			out := []interface{}{
				map[string]interface{}{"type": "text", "text": tCipher, "encrypted_content": "short"},
				map[string]interface{}{"type": "encrypted", "data": "short"},
				map[string]interface{}{"type": "image_url", "image_url": map[string]interface{}{"url": "data:image/png;base64," + tOpaque}},
				map[string]interface{}{"type": "text", "text": "退出码 7"},
			}
			message := map[string]interface{}{"role": "tool", "tool_call_id": "one", "content": out}
			if path == apiMessages {
				out[2] = map[string]interface{}{"type": "image", "source": map[string]interface{}{"type": "base64", "media_type": "image/png", "data": tOpaque}}
				message = map[string]interface{}{"role": "user", "content": []interface{}{map[string]interface{}{"type": "tool_result", "tool_use_id": "one", "content": out}}}
			}
			w := postPayload(t, s, path, map[string]interface{}{"messages": []interface{}{message}})
			if w.Code != 200 {
				t.Fatalf("conversion failed: %d", w.Code)
			}
			input := (<-received)["input"].([]interface{})
			expected := tFCO("one")
			expected["output"] = []interface{}{
				map[string]interface{}{"type": "input_text", "text": tCipher},
				map[string]interface{}{"type": "input_text", "text": encryptedOutputNote},
				map[string]interface{}{"type": "input_image", "image_url": "data:image/png;base64," + tOpaque},
				map[string]interface{}{"type": "input_text", "text": "退出码 7"},
			}
			if !reflect.DeepEqual(input, []interface{}{expected}) {
				t.Fatalf("conversion lost a block: %v", input)
			}
		})
	}
}
