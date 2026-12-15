package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

type mapping struct {
	Mappings struct {
		ID int64 `json:"anilist_id"`
		TV int64 `json:"thetvdb_id"`
	}
	Images []struct{ CoverType, URL string }
}
type job struct {
	ID        int64
	Kind, URL string
}

func candidates(id int64, m mapping) []job {
	if m.Mappings.ID != id || m.Mappings.TV <= 0 {
		return nil
	}
	var jobs []job
	seen := map[string]bool{}
	for _, im := range m.Images {
		kind := map[string]string{"Poster": "posters", "Fanart": "banners", "Clearlogo": "logos"}[im.CoverType]
		folder := map[string]string{"posters": "posters", "banners": "backgrounds", "logos": "clearlogo"}[kind]
		u, e := url.Parse(im.URL)
		base := fmt.Sprintf("/banners/v4/series/%d/%s/", m.Mappings.TV, folder)
		if kind == "" || seen[im.URL] || e != nil || u.Scheme != "https" || u.Host != "artworks.thetvdb.com" || u.User != nil || u.RawQuery != "" || u.Fragment != "" || u.EscapedPath() != u.Path || u.Path != base+filepath.Base(u.Path) {
			continue
		}
		switch filepath.Ext(u.Path) {
		case ".png", ".jpg", ".webp":
		default:
			continue
		}
		jobs = append(jobs, job{id, kind, im.URL})
		seen[im.URL] = true
	}
	return jobs
}

var offline = flag.Bool("offline", false, "convert cached originals without network access")
var download = flag.Bool("download", false, "cache originals without converting")
var client = &http.Client{Timeout: 30 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}

func fetch(raw, path string, limit int64, validate func(string) error) error {
	if validate(path) == nil {
		return nil
	}
	if *offline {
		return fmt.Errorf("missing or invalid cached file: %s", path)
	}
	if e := os.MkdirAll(filepath.Dir(path), 0755); e != nil {
		return e
	}
	for attempt := 0; attempt < 3; attempt++ {
		r, e := client.Get(raw)
		if e != nil {
			return e
		}
		if r.StatusCode == 429 || r.StatusCode >= 500 {
			r.Body.Close()
			delay := time.Second << (attempt + 2)
			h := r.Header.Get("Retry-After")
			if n, e := strconv.Atoi(h); e == nil && n > 0 {
				if n > 3600 {
					return fmt.Errorf("retry after %d seconds", n)
				}
				delay = time.Duration(n) * time.Second
			} else if t, e := http.ParseTime(h); e == nil && time.Until(t) > delay {
				delay = time.Until(t)
			}
			time.Sleep(delay)
			continue
		}
		defer r.Body.Close()
		if r.StatusCode != 200 {
			return fmt.Errorf("%s: %s", raw, r.Status)
		}
		f, e := os.CreateTemp(filepath.Dir(path), "partial-")
		if e != nil {
			return e
		}
		defer os.Remove(f.Name())
		n, e := io.Copy(f, io.LimitReader(r.Body, limit+1))
		ce := f.Close()
		if e != nil {
			return e
		}
		if ce != nil {
			return ce
		}
		if n > limit {
			return fmt.Errorf("oversized response")
		}
		if e = validate(f.Name()); e != nil {
			return e
		}
		return os.Rename(f.Name(), path)
	}
	return fmt.Errorf("retry limit: %s", raw)
}
func discover(id int64) ([]job, error) {
	var jobs []job
	e := fetch(fmt.Sprintf("https://api.ani.zip/mappings?anilist_id=%d", id), fmt.Sprintf("sources/anizip/%d.json", id), 16<<20, func(path string) error {
		data, e := os.ReadFile(path)
		if e != nil {
			return e
		}
		var m mapping
		if e = json.Unmarshal(data, &m); e != nil {
			return e
		}
		jobs = candidates(id, m)
		if len(jobs) == 0 {
			return fmt.Errorf("no matching series artwork for %d", id)
		}
		return nil
	})
	return jobs, e
}
func imageFile(path string) error {
	f, e := os.Open(path)
	if e != nil {
		return e
	}
	defer f.Close()
	b := make([]byte, 512)
	n, e := f.Read(b)
	if e != nil {
		return e
	}
	switch http.DetectContentType(b[:n]) {
	case "image/jpeg", "image/png", "image/webp":
		return nil
	}
	return fmt.Errorf("unsupported image")
}
func (j job) path() string {
	return "sources/tvdb/" + strings.TrimPrefix(j.URL, "https://artworks.thetvdb.com/banners/v4/series/")
}
func main() {
	flag.Parse()
	if *offline && *download {
		flag.Usage()
		os.Exit(2)
	}
	ids := []int64{}
	seen := map[int64]bool{}
	for _, a := range flag.Args() {
		id, e := strconv.ParseInt(a, 10, 32)
		if e != nil || id <= 0 {
			panic("expected positive AniList IDs")
		}
		if !seen[id] {
			ids = append(ids, id)
			seen[id] = true
		}
	}
	if len(ids) == 0 {
		fmt.Fprintln(os.Stderr, "usage: yozora-media ANILIST_ID ...")
		os.Exit(2)
	}
	if *pack != 0 {
		if err := buildPack(ids, *pack); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}
	downloads := make(chan []job, 4)
	ready := make(chan []job, 2)
	errs := make(chan error)
	go func() {
		defer close(downloads)
		for i, id := range ids {
			if i > 0 && !*offline {
				time.Sleep(5 * time.Second)
			}
			jobs, e := discover(id)
			if e != nil {
				errs <- e
				continue
			}
			for _, kind := range []string{"posters", "banners", "logos"} {
				var group []job
				for _, j := range jobs {
					if j.Kind == kind {
						group = append(group, j)
					}
				}
				if len(group) > 0 {
					downloads <- group
				}
			}
		}
	}()
	var wg sync.WaitGroup
	for range 2 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for group := range downloads {
				var valid []job
				for _, j := range group {
					if e := fetch(j.URL, j.path(), 25<<20, imageFile); e != nil {
						fmt.Fprintln(os.Stderr, e)
						continue
					}
					valid = append(valid, j)
				}
				if len(valid) == 0 {
					errs <- fmt.Errorf("no downloads for %d %s", group[0].ID, group[0].Kind)
					continue
				}
				ready <- valid
			}
		}()
	}
	go func() { wg.Wait(); close(ready) }()
	go func() {
		defer close(errs)
		for group := range ready {
			j := group[0]
			paths := make([]string, len(group))
			for i, item := range group {
				paths[i] = item.path()
			}
			sort.Strings(paths)
			if *download {
				json.NewEncoder(os.Stdout).Encode(map[string]any{"id": j.ID, "kind": j.Kind, "paths": paths})
				continue
			}
			args := []string{"convert.mjs", j.Kind, strconv.FormatInt(j.ID, 10), paths[0], "anizip"}
			cmd := exec.Command("bun", append(args, paths[1:]...)...)
			cmd.Stdout = os.Stdout
			cmd.Stderr = os.Stderr
			if e := cmd.Run(); e != nil {
				errs <- e
			}
		}
	}()
	failed := false
	for e := range errs {
		fmt.Fprintln(os.Stderr, e)
		failed = true
	}
	if failed {
		os.Exit(1)
	}
}
