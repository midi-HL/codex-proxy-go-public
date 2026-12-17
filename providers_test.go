package main

import (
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
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestFiveSiteConfig(t *testing.T) {
	cfg, err := loadConfig("config.example.yaml")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.FallbackEnabled || !cfg.BalanceBySite || cfg.MaxConcurrentTotal != 10 || len(cfg.Providers) != 5 {
		t.Fatal("incorrect routing defaults")
	}
	for _, p := range cfg.Providers {
		if p.TurnLimit || p.MaxConcurrent != 5 {
			t.Fatal("unexpected provider policy")
		}
	}
	s := tProviderServer(t, cfg, [][]string{{"a1", "a2"}, {"b"}, {"c1", "c2"}, {"d"}, {"e"}})
	var calls []string
	var busy bool
	s.httpClient.Transport = tRoundTripper(func(r *http.Request) (*http.Response, error) {
		calls = append(calls, r.Header.Get("Authorization"))
		var payload map[string]interface{}
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Fatal(err)
		}
		if payload["model"] != "gpt-6.3-astra" || payload["reasoning"].(map[string]interface{})["effort"] != "xhigh" || r.Header.Get("X-Session-Id") != "" {
			t.Fatal("alias policy")
		}
		status, body := 200, tPoolSSE
		if busy && r.URL.Host != "sub.omniai.cc" {
			status, body = 503, "overloaded"
		}
		return &http.Response{StatusCode: status, Body: io.NopCloser(strings.NewReader(body))}, nil
	})
	call := func() {
		res := tKeyPoolRequest(s, apiResponses, "gpt-6.3-astra-xhigh", false)
		if res.Code != 200 || !strings.Contains(res.Body.String(), "gpt-6.3-astra-xhigh") {
			t.Fatalf("unexpected alias response %d", res.Code)
		}
	}
	for range 6 {
		call()
	}
	if !reflect.DeepEqual(calls, []string{"Bearer a1", "Bearer b", "Bearer c1", "Bearer a2", "Bearer b", "Bearer c2"}) {
		t.Fatalf("uneven site rotation %v", calls)
	}
	calls = nil
	busy = true
	call()
	if !reflect.DeepEqual(calls, []string{"Bearer a1", "Bearer b", "Bearer c1", "Bearer d", "Bearer e"}) {
		t.Fatalf("wrong failover order %v", calls)
	}
	if len(s.windows) != 0 {
		t.Fatal("unlimited site used a window")
	}
}

func TestLegacyRoutesPaused(t *testing.T) {
	cfg := defaultConfig()
	cfg.FallbackEnabled = false
	s := tProviderServer(t, cfg, nil)
	s.httpClient.Transport = tRoundTripper(func(*http.Request) (*http.Response, error) {
		t.Fatal("paused legacy route received traffic")
		return nil, nil
	})
	for _, path := range []string{apiResponses, apiChat, apiMessages, apiCompact} {
		for _, model := range []string{"", "gpt-unknown", "claude-test", "other"} {
			if w := tKeyPoolRequest(s, path, model, false); w.Code != 503 {
				t.Fatalf("%s %s = %d", path, model, w.Code)
			}
		}
	}
	w := httptest.NewRecorder()
	s.handleModels(w, nil, nil)
	if !strings.Contains(w.Body.String(), `"data":[]`) {
		t.Fatal("paused models advertised")
	}
	cfg.FallbackEnabled = true
	cfg.Models = []modelEntry{{ID: "gpt-disabled", Disabled: true}, {ID: "claude-disabled", Disabled: true}}
	cfg.Providers = []providerConfig{{Name: "paused", Disabled: true, Models: []string{"gpt-only-paused"}}}
	s = tProviderServer(t, cfg, [][]string{nil})
	for _, model := range []string{"gpt-disabled", "claude-disabled", "gpt-only-paused"} {
		if !s.routeFor(model).disabled {
			t.Fatal("disabled model escaped into legacy channel")
		}
	}
}

func TestProviderSlotLifetimeAndSaturation(t *testing.T) {
	cfg := defaultConfig()
	cfg.MaxConcurrentTotal = 3
	cfg.Providers = []providerConfig{
		{Name: "a", Upstream: "https://one.invalid", Models: []string{"m", "alias"}, MaxConcurrent: 1, MaxConcurrentTotal: 2},
		{Name: "b", Upstream: "https://two.invalid", Models: []string{"m", "alias"}, Priority: 10},
	}
	s := tProviderServer(t, cfg, [][]string{{"a1", "a2", "a3"}, {"b"}})
	s.httpClient.Transport = tRoundTripper(func(r *http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(tPoolSSE)), Header: http.Header{"Site": {r.URL.Host}}}, nil
	})
	var replies []upstreamReply
	for i, m := range []string{"m", "alias", "m"} {
		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		reply, err := s.callProvider(ctx, map[string]interface{}{}, s.routeFor(m))
		if err != nil || reply.body == nil || (reply.header.Get("Site") == "two.invalid") != (i == 2) {
			t.Fatalf("unexpected saturation choice %d: %v", i, err)
		}
		replies = append(replies, reply)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	if _, err := s.callProvider(ctx, map[string]interface{}{}, s.routeFor("alias")); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal("global limit not enforced")
	}
	for _, r := range replies {
		r.body.Close()
		r.body.Close()
	}
	if s.gate.total != 0 || len(s.gate.keys) != 0 || len(s.gate.sites) != 0 {
		t.Fatal("slot leak")
	}
}

func TestProviderReloadTransaction(t *testing.T) {
	dir := t.TempDir()
	path, k := filepath.Join(dir, "config.yaml"), filepath.Join(dir, "keys.json")
	write := func(name, data string) {
		t.Helper()
		if err := os.WriteFile(name, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
	}
	raw := "fallback_enabled: false\nproviders:\n  - name: a\n    upstream: https://a.invalid\n    key_json_file: " + k + "\n    max_concurrent: 1\n    models: m\n"
	write(path, raw)
	write(k, `{"key":"a"}`)
	cfg, err := loadConfig(path)
	if err != nil {
		t.Fatal(err)
	}
	s := &server{cfg: cfg, configPath: path}
	if err := s.initProvidersChecked(); err != nil {
		t.Fatal(err)
	}
	old := s.currentProviderSnapshot()
	stale := s.routeFor("m").providers
	release, err := s.routeFor("m").providers.reserve(context.Background())
	if err != nil || release == nil {
		t.Fatal("first request failed")
	}
	defer release()
	for _, bad := range []string{"", "fallback_enabled: maybe", "providers:", "models:\n  - id: a\n  - id: a\n"} {
		write(path, bad)
		s.reloadProvidersIfChanged()
		if s.currentProviderSnapshot() != old {
			t.Fatal("invalid config replaced last good snapshot")
		}
	}
	write(path, raw)
	for _, bad := range []string{`{broken`, `{}`, `{"keys":[{"key":"a","enabld":false}]}`} {
		write(k, bad)
		s.reloadProvidersIfChanged()
		if s.currentProviderSnapshot() != old {
			t.Fatal("invalid key file replaced last good snapshot")
		}
	}
	write(k, `{"keys":["a",{"key":"b","enabled":false}]}`)
	s.reloadProvidersIfChanged()
	if fn, _ := stale.reserve(context.Background()); fn != nil {
		t.Fatal("stale route dispatched after reload")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	if _, err := s.routeFor("m").providers.reserve(ctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal("reload lost active count")
	}
	write(k, `{"keys":[{"key":"a","enabled":false},"b"]}`)
	s.reloadProvidersIfChanged()
	if keys := s.routeFor("m").provider().keys.keys; len(keys) != 1 || keys[0] != "b" {
		t.Fatal("key-only reload failed")
	}
	s.routeFor("m").provider().keys.failed(0)
	write(path, strings.Replace(raw, "models: m", "models: m, alias", 1))
	s.reloadProvidersIfChanged()
	if s.routeFor("alias").provider() != nil {
		t.Fatal("reload cancelled key cooldown")
	}
	write(path, raw+"    enabled: false\n")
	s.reloadProvidersIfChanged()
	if !s.routeFor("m").disabled {
		t.Fatal("disabled provider active")
	}
	write(path, "fallback_enabled: false\n")
	s.reloadProvidersIfChanged()
	if len(s.currentProviderSnapshot().providers) != 0 {
		t.Fatal("provider removal failed")
	}
	write(path, raw)
	write(k, `{"keys":["c"]}`)
	s.reloadProvidersIfChanged()
	if s.routeFor("m").provider() == nil {
		t.Fatal("provider not restored")
	}
}

func TestProviderConcurrentReload(t *testing.T) {
	cfg := defaultConfig()
	cfg.Providers = []providerConfig{tProviderConfig("a", "https://mock.invalid", "responses", false, "model")}
	s := tProviderServer(t, cfg, [][]string{{"a"}})
	s.configPath = filepath.Join(t.TempDir(), "config.yaml")
	var wg sync.WaitGroup
	for range 6 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 300 {
				r := s.routeFor("model")
				if r.providers != nil && r.providers.index >= 0 {
					fn, err := r.providers.reserve(context.Background())
					if err != nil {
						t.Error(err)
					}
					if fn != nil {
						fn()
					}
				}
				s.handleModels(httptest.NewRecorder(), nil, nil)
			}
		}()
	}
	for i := range 30 {
		raw := fmt.Sprintf("fallback_enabled: false\nproviders:\n  - name: a\n    upstream: https://mock.invalid\n    key_json_file: %s\n    enabled: %t\n    models: model\n", cfg.Providers[0].KeyJSONFile, i%2 == 0)
		if err := os.WriteFile(s.configPath, []byte(raw), 0600); err != nil {
			t.Fatal(err)
		}
		s.reloadProvidersIfChanged()
	}
	wg.Wait()
	if s.gate.total != 0 {
		t.Fatal("leaked slots")
	}
}

func TestProviderEarlyFailure(t *testing.T) {
	for _, mode := range []string{"network", "502", "early", "unavailable", "content", "malformed", "cancelled"} {
		t.Run(mode, func(t *testing.T) {
			cfg := defaultConfig()
			cfg.Providers = []providerConfig{tProviderConfig("a", "https://one.invalid", "responses", false, "m"), tProviderConfig("b", "https://two.invalid", "responses", false, "m")}
			s := tProviderServer(t, cfg, [][]string{{"a"}, {"b"}})
			var n atomic.Int32
			s.httpClient.Transport = tRoundTripper(func(r *http.Request) (*http.Response, error) {
				status, body := 200, tPoolSSE
				if n.Add(1) == 1 {
					switch mode {
					case "network":
						return nil, errors.New("connection lost")
					case "502":
						status = 502
					case "unavailable":
						body = "data: {\"type\":\"error\",\"error\":{\"code\":\"upstream_unavailable\",\"message\":\"upstream unavailable\"}}\n\n"
					case "early", "content":
						body = "data: {\"type\":\"error\",\"status\":503}\n\n"
						if mode == "content" {
							body = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"first\"}\n\n" + body
						}
					case "malformed":
						body = "data: {bad\n\n"
					case "cancelled":
						status = 400
					}
				}
				return &http.Response{StatusCode: status, Body: io.NopCloser(strings.NewReader(body))}, nil
			})
			res := tKeyPoolRequest(s, apiResponses, "m", false)
			wantRetry := mode == "network" || mode == "502" || mode == "early" || mode == "unavailable"
			if (n.Load() == 2) != wantRetry || (res.Code == 200) != wantRetry {
				t.Fatalf("unexpected replay: calls=%d status=%d", n.Load(), res.Code)
			}
		})
	}
}

func TestProviderRetryConfig(t *testing.T) {
	cfg := defaultConfig()
	if err := parseYAMLConfig([]byte("providers:\n  - name: a\n    upstream: https://a.invalid\n    key_json_file: a.json\n    models: shared\n    retry_statuses: 502,504\n"), cfg); err != nil {
		t.Fatal(err)
	}
	p := cfg.Providers[0]
	if p.MaxConcurrent != 5 || p.MaxConcurrentTotal != 10 || !providerShouldRetry(p.RetryStatuses, 504, "") || providerShouldRetry(p.RetryStatuses, 429, "") || providerShouldRetry(nil, 403, "denied") || !providerShouldRetry(nil, 403, `{"code":"client_not_allowed"}`) {
		t.Fatal("incorrect defaults or retry_statuses ignored")
	}
}

func TestProviderHeaderTimeout(t *testing.T) {
	cfg := defaultConfig()
	cfg.Providers = []providerConfig{tProviderConfig("a", "https://one.invalid", "responses", false, "m"), tProviderConfig("b", "https://two.invalid", "responses", false, "m")}
	cfg.Providers[0].HeaderTimeoutSeconds = 1
	s := tProviderServer(t, cfg, [][]string{{"a"}, {"b"}})
	s.httpClient.Transport = tRoundTripper(func(r *http.Request) (*http.Response, error) {
		if r.URL.Host == "one.invalid" {
			select {
			case <-r.Context().Done():
				return nil, r.Context().Err()
			case <-time.After(2 * time.Second):
				t.Error("header timeout missing")
			}
		}
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(tPoolSSE))}, nil
	})
	if w := tKeyPoolRequest(s, apiResponses, "m", true); w.Code != 200 || !strings.Contains(w.Body.String(), "response.completed") || s.gate.total != 0 {
		t.Fatal("timeout didn't fail over cleanly")
	}
}

func TestModelRejectionSkipsSiteOnlyForThisRequest(t *testing.T) {
	cfg := defaultConfig()
	cfg.Providers = []providerConfig{tProviderConfig("a", "https://a.invalid", "responses", false, "m", "safe"), tProviderConfig("b", "https://b.invalid", "responses", false, "m")}
	s := tProviderServer(t, cfg, [][]string{{"a1", "a2"}, {"b"}})
	var calls []string
	s.httpClient.Transport = tRoundTripper(func(r *http.Request) (*http.Response, error) {
		calls = append(calls, r.URL.Host)
		code, body := 200, tPoolSSE
		if r.URL.Host == "a.invalid" {
			code, body = 400, `{"error":{"message":"Codex model 'm' is unavailable. Please use a different model."}}`
		}
		return &http.Response{StatusCode: code, Body: io.NopCloser(strings.NewReader(body))}, nil
	})
	if w := tKeyPoolRequest(s, apiResponses, "m", false); w.Code != 200 || !reflect.DeepEqual(calls, []string{"a.invalid", "b.invalid"}) {
		t.Fatalf("model-specific failover failed %v", calls)
	}
	if r := s.routeFor("safe"); r.provider() == nil || r.providers.index != 0 {
		t.Fatal("model error affected another model")
	}
}
