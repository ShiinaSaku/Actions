package main

import (
	"crypto/sha256"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"os"
	"time"
)

var pack = flag.Int("pack", 0, "build a validated original artwork pack (up to 5000 files)")

func inspect(path, kind string) ([32]byte, error) {
	b, e := os.ReadFile(path)
	if e != nil {
		return [32]byte{}, e
	}
	h := sha256.Sum256(b)
	f, e := os.Open(path)
	if e != nil {
		return h, e
	}
	defer f.Close()
	m, _, e := image.DecodeConfig(f)
	if e != nil {
		return h, e
	}
	if m.Width*m.Height > 40000000 || m.Width < 1 || m.Height < 1 || kind == "posters" && m.Width >= m.Height || kind == "banners" && float64(m.Width) < 1.3*float64(m.Height) {
		return h, fmt.Errorf("invalid dimensions")
	}
	if _, e = f.Seek(0, 0); e != nil {
		return h, e
	}
	_, _, e = image.Decode(f)
	return h, e
}
func buildPack(ids []int64, target int) error {
	if target < 1 || target > 5000 {
		return fmt.Errorf("invalid target")
	}
	seen := map[[32]byte]bool{}
	paths := map[string]bool{}
	end := time.Now().Add(300 * time.Minute)
	for i, id := range ids {
		if time.Now().After(end) {
			break
		}
		if i > 0 {
			time.Sleep(2 * time.Second)
		}
		jobs, e := discover(id)
		if e != nil {
			continue
		}
		var selected []job
		for _, j := range jobs {
			if len(seen) == target {
				break
			}
			p := j.path()
			if paths[p] {
				continue
			}
			paths[p] = true
			if e := fetch(j.URL, p, 25<<20, imageFile); e != nil {
				continue
			}
			h, e := inspect(p, j.Kind)
			if e != nil || seen[h] {
				os.Remove(p)
				continue
			}
			seen[h] = true
			selected = append(selected, j)
		}
		// Only include the downloadable subset and omit unrelated episode metadata.
		meta := fmt.Sprintf("sources/anizip/%d.json", id)
		if len(selected) == 0 {
			os.Remove(meta)
			continue
		}
		var m mapping
		data, e := os.ReadFile(meta)
		if e != nil {
			return e
		}
		if e = json.Unmarshal(data, &m); e != nil {
			return e
		}
		m.Images = nil
		for _, j := range selected {
			kind := map[string]string{"posters": "Poster", "banners": "Fanart", "logos": "Clearlogo"}[j.Kind]
			m.Images = append(m.Images, struct{ CoverType, URL string }{kind, j.URL})
		}
		data, e = json.Marshal(m)
		if e != nil {
			return e
		}
		if e = os.WriteFile(meta, data, 0600); e != nil {
			return e
		}
		for _, j := range selected {
			if e = json.NewEncoder(os.Stdout).Encode(map[string]any{"id": id, "kind": j.Kind, "paths": []string{j.path()}}); e != nil {
				return e
			}
		}
		fmt.Fprintf(os.Stderr, "Checked %d titles, packed %d/%d images\n", i+1, len(seen), target)
		if len(seen) == target {
			return nil
		}
	}
	return fmt.Errorf("partial pack: %d/%d images", len(seen), target)
}
