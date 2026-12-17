package main

import (
	"context"
	"crypto/sha256"
	"fmt"
	"net/http"
	"os"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// A single admission decision reserves all three slots, including across
// reloads and model aliases. The gate never holds a lock during network I/O.
type providerGate struct {
	mu           sync.Mutex
	total, limit int
	sites        map[string]int
	keys         map[[sha256.Size]byte]int
	changed      chan struct{}
}

func (g *providerGate) signal() {
	if g.changed != nil {
		close(g.changed)
	}
	g.changed = make(chan struct{})
}

func (g *providerGate) available(c providerCandidate) bool {
	p := c.provider
	return (g.limit == 0 || g.total < g.limit) &&
		(p.cfg.MaxConcurrentTotal == 0 || g.sites[p.cfg.Name] < p.cfg.MaxConcurrentTotal) &&
		(p.keyLimits[c.key] == 0 || g.keys[p.keyIDs[c.key]] < p.keyLimits[c.key])
}

func (c providerCandidate) cooling(now time.Time) bool {
	p := c.provider
	if p.siteCooldownUntil.Load() > now.UnixNano() {
		return true
	}
	p.keys.mu.Lock()
	defer p.keys.mu.Unlock()
	return now.Before(p.keys.cooldownUntil[c.key])
}

func (pool *providerModelPool) next(tried []bool) int {
	pool.gate.mu.Lock()
	defer pool.gate.mu.Unlock()
	return pool.pick(tried, false)
}

// Candidates for each site are contiguous. With site balancing each site
// gets one turn, then rotates its own keys. Caller holds gate.mu.
func (pool *providerModelPool) pick(tried []bool, requireSlot bool) int {
	n := len(pool.candidates)
	now := time.Now()
	best, cursor := -1, 0
	for off := 0; off < n; {
		i := (pool.nextIndex + off) % n
		p := pool.candidates[i].provider
		width, start := 1, 0
		if pool.nextKey != nil {
			width = p.keys.size()
			start = pool.nextKey[p]
		}
		off += width
		if best >= 0 && p.cfg.Priority >= pool.candidates[best].provider.cfg.Priority {
			continue
		}
		for k := 0; k < width; k++ {
			j := i + (start+k)%width
			c := pool.candidates[j]
			if (tried != nil && tried[j]) || c.cooling(now) || (requireSlot && !pool.gate.available(c)) {
				continue
			}
			best, cursor = j, (i+width)%n
			break
		}
	}
	if best >= 0 {
		pool.nextIndex = cursor
		c := pool.candidates[best]
		if pool.nextKey != nil {
			pool.nextKey[c.provider] = (c.key + 1) % c.provider.keys.size()
		}
	}
	return best
}

func (choice *providerSelection) reserve(ctx context.Context) (func(), error) {
	pool := choice.pool
	g := pool.gate
	for {
		g.mu.Lock()
		if err := ctx.Err(); err != nil {
			g.mu.Unlock()
			return nil, err
		}
		if pool.retired {
			g.mu.Unlock()
			return nil, nil
		}
		c := pool.candidates[choice.index]
		if c.cooling(time.Now()) || !g.available(c) {
			idx := pool.pick(choice.failed, true)
			if idx < 0 {
				// All remaining candidates are either cooling (fail fast) or busy.
				busy := false
				for i, x := range pool.candidates {
					if !choice.failed[i] && !x.cooling(time.Now()) {
						busy = true
						break
					}
				}
				wait := g.changed
				g.mu.Unlock()
				if !busy {
					return nil, nil
				}
				select {
				case <-ctx.Done():
					return nil, ctx.Err()
				case <-wait:
					continue
				}
			}
			choice.index = idx
			c = pool.candidates[idx]
		}
		name, key := c.provider.cfg.Name, c.provider.keyIDs[c.key]
		g.total++
		g.sites[name]++
		g.keys[key]++
		g.mu.Unlock()
		return sync.OnceFunc(func() {
			g.mu.Lock()
			g.total--
			g.sites[name]--
			g.keys[key]--
			if g.sites[name] == 0 {
				delete(g.sites, name)
			}
			if g.keys[key] == 0 {
				delete(g.keys, key)
			}
			g.signal()
			g.mu.Unlock()
		}), nil
	}
}

// Hash the same bytes that will be parsed. A change during a reload is
// picked up by the next poll instead of being marked applied by mistake.
type providerFiles struct {
	data map[string][]byte
	hash [sha256.Size]byte
}

func readProviderFiles(cfg *config) (providerFiles, error) {
	f := providerFiles{data: map[string][]byte{}}
	h := sha256.New()
	h.Write(cfg.configDigest[:])
	for _, pc := range cfg.Providers {
		if pc.Disabled {
			continue
		}
		path := resolveRelative(execDir(), pc.KeyJSONFile)
		if _, ok := f.data[path]; ok {
			continue
		}
		b, err := os.ReadFile(path)
		if err != nil && !os.IsNotExist(err) {
			return f, fmt.Errorf("provider 密钥文件不可读")
		}
		f.data[path] = b
		fmt.Fprintf(h, "%q:%t:%x", path, err == nil, sha256.Sum256(b))
	}
	copy(f.hash[:], h.Sum(nil))
	return f, nil
}

func (s *server) buildProviderSnapshot(cfg *config, files providerFiles, previous *providerSnapshot) (*providerSnapshot, error) {
	snapshot := &providerSnapshot{auth: &config{APIKeyGroups: cfg.APIKeyGroups}, models: map[string]*providerModelPool{}, entries: cfg.Models,
		fallbackEnabled: cfg.FallbackEnabled, forcedModel: cfg.ForcedModel, disabled: map[string]bool{}}
	oldByName := map[string]*provider{}
	if previous != nil {
		for _, p := range previous.providers {
			oldByName[p.cfg.Name] = p
		}
	}
	disabledSites := map[string]bool{}
	for _, m := range cfg.Models {
		if m.Disabled {
			snapshot.disabled[m.ID] = true
		}
	}
	for _, pc := range cfg.Providers {
		if pc.Disabled {
			for _, model := range pc.Models {
				disabledSites[model] = true
			}
			continue
		}
		if pc.SiteCooldownSeconds == 0 && !pc.SiteCooldownConfigured {
			pc.SiteCooldownSeconds = 30
		}
		path := resolveRelative(execDir(), pc.KeyJSONFile)
		var entries []providerKeyConfig
		if data := files.data[path]; data != nil {
			var err error
			entries, err = parseProviderKeyJSON(data, pc.MaxConcurrent)
			if err != nil {
				if previous != nil {
					return nil, fmt.Errorf("provider 密钥文件无效")
				}
				logf("Provider %s 密钥文件格式无效，本站暂停", pc.Name)
				entries = nil
			}
		}
		p := &provider{cfg: pc, source: path, siteCooldownUntil: &atomic.Int64{}}
		var keys []string
		for _, e := range entries {
			keys = append(keys, e.Key)
			p.keyLimits = append(p.keyLimits, e.MaxConcurrent)
			p.keyIDs = append(p.keyIDs, sha256.Sum256([]byte(e.Key)))
		}
		cooldown := time.Duration(cfg.KeyCooldownSeconds) * time.Second
		p.keys = newKeyPool(keys, cooldown)
		if old := oldByName[pc.Name]; old != nil && old.cfg.Upstream == pc.Upstream {
			p.siteCooldownUntil = old.siteCooldownUntil
			if old.keys.cooldown == cooldown && slices.Equal(old.keyIDs, p.keyIDs) {
				p.keys = old.keys
			} else {
				old.keys.mu.Lock()
				until := map[[sha256.Size]byte]time.Time{}
				for i, id := range old.keyIDs {
					until[id] = old.keys.cooldownUntil[i]
				}
				for i, id := range p.keyIDs {
					p.keys.cooldownUntil[i] = until[id]
				}
				old.keys.mu.Unlock()
			}
		}
		for _, model := range pc.Models {
			if snapshot.disabled[model] {
				continue
			}
			pool := snapshot.models[model]
			if pool == nil {
				pool = &providerModelPool{gate: &s.gate}
				if cfg.BalanceBySite {
					pool.nextKey = map[*provider]int{}
				}
				snapshot.models[model] = pool
			}
			for i := range keys {
				pool.candidates = append(pool.candidates, providerCandidate{provider: p, key: i})
			}
		}
		snapshot.providers = append(snapshot.providers, p)
	}
	for id := range disabledSites {
		if snapshot.models[id] == nil {
			snapshot.disabled[id] = true
		}
	}
	for _, pool := range snapshot.models {
		sort.SliceStable(pool.candidates, func(i, j int) bool {
			return pool.candidates[i].provider.cfg.Priority < pool.candidates[j].provider.cfg.Priority
		})
	}
	return snapshot, nil
}

func (s *server) installProviders(cfg *config, files providerFiles) error {
	old := s.providerRuntime.Load()
	next, err := s.buildProviderSnapshot(cfg, files, old)
	if err != nil {
		return err
	}
	g := &s.gate
	g.mu.Lock()
	if old == nil {
		g.sites = map[string]int{}
		g.keys = map[[sha256.Size]byte]int{}
	} else {
		for _, pool := range old.models {
			pool.retired = true
		}
	}
	g.limit = cfg.MaxConcurrentTotal
	s.providerRuntime.Store(next)
	s.providerReloadHash = files.hash
	s.lastReloadErrorHash = [sha256.Size]byte{}
	g.signal()
	g.mu.Unlock()
	for _, p := range next.providers {
		logf("Provider %s：%d 把密钥，优先级=%d，turn_limit=%t，并发/密钥=%d，站点并发=%d", p.cfg.Name, p.keys.size(), p.cfg.Priority, p.cfg.TurnLimit, p.cfg.MaxConcurrent, p.cfg.MaxConcurrentTotal)
	}
	return nil
}

func (s *server) initProvidersChecked() error {
	files, err := readProviderFiles(s.cfg)
	if err != nil {
		return err
	}
	if err = s.installProviders(s.cfg, files); err != nil {
		return err
	}
	snapshot := s.providerRuntime.Load()
	s.providerModels, s.providers = snapshot.models, snapshot.providers
	return nil
}

func (s *server) reloadProvidersIfChanged() {
	if s.configPath == "" {
		return
	}
	cfg, err := loadConfig(s.configPath)
	var files providerFiles
	if err == nil {
		files, err = readProviderFiles(cfg)
		if err == nil && files.hash == s.providerReloadHash {
			return
		}
		if err == nil && len(s.currentProviderSnapshot().auth.APIKeyGroups) > 0 && len(cfg.APIKeyGroups) == 0 {
			err = fmt.Errorf("禁止热加载关闭入站鉴权")
		}
		if err == nil && !cfg.fallbackExplicit && !s.currentProviderSnapshot().fallbackEnabled {
			err = fmt.Errorf("重新启用旧通道需要显式配置")
		}
		if err == nil {
			err = s.installProviders(cfg, files)
		}
	}
	if err != nil {
		bad := files.hash
		if bad == ([sha256.Size]byte{}) {
			data, _ := os.ReadFile(s.configPath)
			bad = sha256.Sum256(data)
		}
		if bad != s.lastReloadErrorHash {
			logf("配置热加载失败，继续使用上一份配置")
			s.lastReloadErrorHash = bad
		}
		return
	}
	logf("配置热加载完成，旧版通道启用=%t，总并发=%d", cfg.FallbackEnabled, cfg.MaxConcurrentTotal)
}

func providerShouldRetry(statuses []int, status int, body string) bool {
	if status != 429 && (textLooksSessionFull(body) || textLooksTurnLimit(body) || textLooksEncryptedContent(body)) {
		return false
	}
	if statuses != nil {
		for _, code := range statuses {
			if status == code {
				return true
			}
		}
		return false
	}
	switch status {
	case http.StatusForbidden:
		// Do not retry access barriers or change client identity. A site
		// that explicitly excludes this client/model is not a candidate.
		msg := strings.ToLower(body)
		return strings.Contains(msg, "client_not_allowed") || strings.Contains(msg, "model_not_allowed")
	case http.StatusBadRequest, http.StatusNotFound:
		return providerModelUnavailable(body) || httpStatusLooksKeyFailure(status, body)
	case 408, 500, 502, 503, 504:
		return true
	}
	return httpStatusLooksKeyFailure(status, body)
}

func providerModelUnavailable(body string) bool {
	msg := strings.ToLower(body)
	for _, term := range []string{"model_not_found", "model not supported", "model not found", "model is no longer", "model has been retired", "模型不存在", "模型已下架"} {
		if strings.Contains(msg, term) {
			return true
		}
	}
	return strings.Contains(msg, "codex") && strings.Contains(msg, "model") && strings.Contains(msg, "please use")
}

func (choice *providerSelection) failover(status int, compact bool, body string) bool {
	c := choice.pool.candidates[choice.index]
	p := c.provider
	modelRejected := (status == 400 || status == 404) && providerModelUnavailable(body)
	if !modelRejected && (status == 401 || status == 402 || status == 429 || httpStatusLooksKeyFailure(status, body) && status != 403) {
		p.keys.failed(c.key)
	}
	if !(compact && status == 429) && (status == 0 || status == 403 || status == 408 || status == 429 || status >= 500) && p.cfg.SiteCooldownSeconds > 0 {
		p.siteCooldownUntil.Store(time.Now().Add(time.Duration(p.cfg.SiteCooldownSeconds) * time.Second).UnixNano())
	}
	choice.failed[choice.index] = true
	if modelRejected || status == 404 || status == 0 || status >= 500 || status == 408 || status == 403 {
		for i, other := range choice.pool.candidates {
			if other.provider == p {
				choice.failed[i] = true
			}
		}
	}

	next := choice.pool.next(choice.failed)
	if next < 0 {
		return false
	}
	choice.index = next
	logf("Provider 故障切换：%s → %s，状态码 %d", p.cfg.Name, choice.pool.candidates[next].provider.cfg.Name, status)
	return true
}

// Limit only the wait for headers. Cancel the child context on Close so
// a healthy stream can outlive the connection timeout.
func (s *server) providerRequest(req *http.Request, timeout time.Duration) (*http.Response, error) {
	if timeout <= 0 {
		return s.doUpstream(req)
	}
	ctx, cancel := context.WithCancel(req.Context())
	timer := time.AfterFunc(timeout, cancel)
	resp, err := s.doUpstream(req.WithContext(ctx))
	if !timer.Stop() {
		if resp != nil {
			resp.Body.Close()
		}
		cancel()
		return nil, context.DeadlineExceeded
	}
	if err != nil {
		cancel()
		return nil, err
	}
	resp.Body = &releaseOnCloseReadCloser{ReadCloser: resp.Body, release: cancel}
	return resp, nil
}
