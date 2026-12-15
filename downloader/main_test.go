package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
)

func TestCandidates(t *testing.T) {
	var m mapping
	if err := json.Unmarshal([]byte(`{"mappings":{"anilist_id":154587,"thetvdb_id":424536},"images":[
 {"coverType":"Fanart","url":"https://artworks.thetvdb.com/banners/v4/series/424536/backgrounds/a.jpg"},
 {"coverType":"Banner","url":"https://artworks.thetvdb.com/banners/v4/series/424536/banners/b.jpg"},
 {"coverType":"Poster","url":"https://artworks.thetvdb.com/banners/v4/series/1/posters/b.jpg"},
 {"coverType":"Poster","url":"https://example.org/banners/v4/series/424536/posters/b.jpg"}]}`), &m); err != nil {
		t.Fatal(err)
	}
	jobs := candidates(154587, m)
	if len(jobs) != 1 || jobs[0].Kind != "banners" || len(candidates(1, m)) != 0 {
		t.Fatal(jobs)
	}
}
func TestFetch(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write([]byte("abc")) }))
	defer srv.Close()
	path := t.TempDir() + "/file"
	ok := func(path string) error { _, e := os.Stat(path); return e }
	if fetch(srv.URL, path, 2, ok) == nil || ok(path) == nil {
		t.Fatal("oversize published")
	}
	if fetch(srv.URL, path, 3, imageFile) == nil || ok(path) == nil {
		t.Fatal("invalid image published")
	}
	if fetch(srv.URL, path, 3, ok) != nil || fetch("invalid", path, 3, ok) != nil {
		t.Fatal("cache failed")
	}
}

func TestOfflineMiss(t *testing.T) {
	*offline = true
	defer func() { *offline = false }()
	err := fetch("invalid", t.TempDir()+"/missing", 1, imageFile)
	if err == nil || !strings.Contains(err.Error(), "missing or invalid cached file") {
		t.Fatal(err)
	}
}
