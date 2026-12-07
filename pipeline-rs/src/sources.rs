use crate::db::{CandidateRow, MediaUpdatePatch};
use crate::encode::probe_dimensions;
use chrono::{DateTime, NaiveDate, Utc};
use reqwest::Client;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::{Duration, SystemTime};

const USER_AGENT: &str = "YozoraPipelineRs/1.0 (+https://yozora.moe)";

#[derive(Clone, Debug)]
pub struct FribbTmdbRef {
    pub tmdb_id: String,
    pub tmdb_season: Option<i32>,
}

#[derive(Clone, Default)]
pub struct FribbMaps {
    pub by_anilist: HashMap<i32, FribbTmdbRef>,
    pub by_mal: HashMap<i32, FribbTmdbRef>,
    pub anilist_ids: Vec<i32>,
    pub mal_ids: Vec<i32>,
}

impl FribbMaps {
    pub fn lookup(&self, anilist_id: i32, mal_id: i32) -> Option<&FribbTmdbRef> {
        self.by_anilist
            .get(&anilist_id)
            .or_else(|| self.by_mal.get(&mal_id))
    }
}

#[derive(Deserialize)]
struct FribbSeason {
    tmdb: Option<i32>,
}

#[derive(Deserialize)]
struct FribbEntry {
    anilist_id: Option<i32>,
    mal_id: Option<i32>,
    themoviedb_id: Option<serde_json::Value>,
    season: Option<FribbSeason>,
}

fn extract_tmdb_num(val: &serde_json::Value) -> Option<i64> {
    if let Some(n) = val.as_i64().filter(|&v| v > 0) {
        return Some(n);
    }
    if let Some(arr) = val.as_array() {
        return arr.iter().find_map(|item| item.as_i64().filter(|&v| v > 0));
    }
    if let Some(s) = val.as_str() {
        return s.trim().parse::<i64>().ok().filter(|&v| v > 0);
    }
    None
}

fn parse_fribb_tmdb(val: &serde_json::Value) -> Option<String> {
    if let Some(obj) = val.as_object() {
        if let Some(tv_id) = obj.get("tv").and_then(extract_tmdb_num) {
            return Some(format!("tv:{tv_id}"));
        }
        if let Some(movie_id) = obj.get("movie").and_then(extract_tmdb_num) {
            return Some(format!("movie:{movie_id}"));
        }
        return None;
    }
    if let Some(n) = extract_tmdb_num(val) {
        return Some(n.to_string());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::parse_fribb_tmdb;
    use serde_json::json;

    #[test]
    fn parses_fribb_tmdb_variants() {
        assert_eq!(parse_fribb_tmdb(&json!({"tv": 26209})).as_deref(), Some("tv:26209"));
        assert_eq!(parse_fribb_tmdb(&json!({"movie": [128]})).as_deref(), Some("movie:128"));
        assert_eq!(parse_fribb_tmdb(&json!({"tv": [62913, 999]})).as_deref(), Some("tv:62913"));
        assert_eq!(parse_fribb_tmdb(&json!(12345)).as_deref(), Some("12345"));
        assert_eq!(parse_fribb_tmdb(&json!(null)), None);
    }
}

#[derive(Deserialize)]
struct TMDBImage {
    file_path: Option<String>,
    iso_639_1: Option<String>,
    vote_average: Option<f64>,
    width: Option<u32>,
}

#[derive(Deserialize)]
struct TMDBImagesPayload {
    posters: Option<Vec<TMDBImage>>,
    backdrops: Option<Vec<TMDBImage>>,
    logos: Option<Vec<TMDBImage>>,
}

#[derive(Deserialize)]
struct TMDBVideo {
    site: Option<String>,
    key: Option<String>,
    #[serde(rename = "type")]
    kind: Option<String>,
}

#[derive(Deserialize)]
struct TMDBVideosPayload {
    results: Option<Vec<TMDBVideo>>,
}

#[derive(Deserialize)]
struct TMDBGenre {
    name: Option<String>,
}

#[derive(Deserialize)]
struct TMDBNextEpisode {
    episode_number: Option<i32>,
    air_date: Option<String>,
}

#[derive(Deserialize)]
struct TMDBCombinedPayload {
    name: Option<String>,
    title: Option<String>,
    original_name: Option<String>,
    original_title: Option<String>,
    overview: Option<String>,
    backdrop_path: Option<String>,
    poster_path: Option<String>,
    vote_average: Option<f64>,
    genres: Option<Vec<TMDBGenre>>,
    next_episode_to_air: Option<TMDBNextEpisode>,
    images: Option<TMDBImagesPayload>,
    videos: Option<TMDBVideosPayload>,
    #[serde(flatten)]
    extra: HashMap<String, serde_json::Value>,
}

#[derive(Deserialize)]
struct KitsuMappingPayload {
    included: Option<Vec<KitsuIncludedNode>>,
}

#[derive(Deserialize)]
struct KitsuIncludedNode {
    id: Option<String>,
    #[serde(rename = "type")]
    kind: Option<String>,
    attributes: Option<KitsuIncludedAttr>,
}

#[derive(Deserialize)]
struct KitsuIncludedAttr {
    title: Option<String>,
}

#[derive(Deserialize)]
struct KitsuAnimeResponse {
    data: Option<KitsuAnimeData>,
    included: Option<Vec<KitsuIncludedNode>>,
}

#[derive(Deserialize)]
struct KitsuAnimeData {
    attributes: Option<KitsuAnimeAttributes>,
}

#[derive(Deserialize)]
struct KitsuTitles {
    en: Option<String>,
    en_jp: Option<String>,
    ja_jp: Option<String>,
}

#[derive(Deserialize)]
struct KitsuAnimeAttributes {
    synopsis: Option<String>,
    titles: Option<KitsuTitles>,
    #[serde(rename = "averageRating")]
    average_rating: Option<String>,
    #[serde(rename = "userCount")]
    user_count: Option<i32>,
    #[serde(rename = "favoritesCount")]
    favorites_count: Option<i32>,
    #[serde(rename = "episodeCount")]
    episode_count: Option<i32>,
    #[serde(rename = "episodeLength")]
    episode_length: Option<i32>,
    #[serde(rename = "youtubeVideoId")]
    youtube_video_id: Option<String>,
    #[serde(rename = "nextRelease")]
    next_release: Option<String>,
    #[serde(rename = "posterImage")]
    poster_image: Option<HashMap<String, serde_json::Value>>,
    #[serde(rename = "coverImage")]
    cover_image: Option<HashMap<String, serde_json::Value>>,
}

pub struct MasterDownload {
    pub bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub source: String,
}

pub struct FetchedCandidate {
    pub row: CandidateRow,
    pub patch: MediaUpdatePatch,
    pub cover: Option<MasterDownload>,
    pub banner: Option<MasterDownload>,
    pub clearlogo: Option<MasterDownload>,
}

pub async fn load_fribb_maps(client: &Client, cache_dir: &Path) -> FribbMaps {
    let cache_file = cache_dir.join("anime-list-mini.json");
    let mut raw: Option<String> = None;

    if let Ok(meta) = tokio::fs::metadata(&cache_file).await {
        if let Ok(modified) = meta.modified() {
            if SystemTime::now()
                .duration_since(modified)
                .unwrap_or(Duration::MAX)
                < Duration::from_secs(86_400)
            {
                raw = tokio::fs::read_to_string(&cache_file).await.ok();
            }
        }
    }

    if raw.is_none() {
        if let Ok(resp) = client
            .get("https://raw.githubusercontent.com/Fribb/anime-lists/master/anime-list-mini.json")
            .header("User-Agent", USER_AGENT)
            .timeout(Duration::from_secs(20))
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(text) = resp.text().await {
                    let _ = tokio::fs::create_dir_all(cache_dir).await;
                    let _ = tokio::fs::write(&cache_file, &text).await;
                    raw = Some(text);
                }
            }
        }
    }

    let mut maps = FribbMaps::default();
    if let Some(json) = raw {
        if let Ok(entries) = serde_json::from_str::<Vec<FribbEntry>>(&json) {
            for e in entries {
                if let Some(s) = e.themoviedb_id.as_ref().and_then(parse_fribb_tmdb) {
                    let meta = FribbTmdbRef {
                        tmdb_id: s,
                        tmdb_season: e.season.and_then(|sec| sec.tmdb).filter(|&v| v > 0),
                    };
                    if let Some(aid) = e.anilist_id.filter(|&v| v > 0) {
                        maps.by_anilist.insert(aid, meta.clone());
                    }
                    if let Some(mid) = e.mal_id.filter(|&v| v > 0) {
                        maps.by_mal.insert(mid, meta);
                    }
                }
            }
        }
    }

    maps.anilist_ids = maps.by_anilist.keys().copied().collect();
    maps.mal_ids = maps.by_mal.keys().copied().collect();
    maps
}

fn clean_text(raw: Option<String>) -> Option<String> {
    let s = raw?;
    let trimmed = s
        .replace("[Written by MAL Rewrite]", "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

fn parse_future_epoch(iso: Option<&str>) -> Option<i32> {
    let s = iso?.trim();
    if s.is_empty() {
        return None;
    }
    let now = Utc::now().timestamp();
    if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        let ts = dt.timestamp();
        return (ts > now).then_some(ts as i32);
    }
    if let Ok(date) = NaiveDate::parse_from_str(s, "%Y-%m-%d") {
        let ts = date.and_hms_opt(15, 0, 0)?.and_utc().timestamp();
        return (ts > now).then_some(ts as i32);
    }
    None
}

fn pick_tmdb_image(images: &[TMDBImage], prefer_textless: bool) -> Option<String> {
    let score_lang = |lang: Option<&str>| -> i32 {
        let norm = lang.unwrap_or("");
        if prefer_textless {
            match norm {
                "" => 3,
                "en" => 2,
                "ja" => 1,
                _ => 0,
            }
        } else {
            match norm {
                "en" => 3,
                "ja" => 2,
                "" => 1,
                _ => 0,
            }
        }
    };

    images
        .iter()
        .filter(|img| img.file_path.as_deref().is_some_and(|p| !p.is_empty()))
        .max_by(|a, b| {
            let l = score_lang(a.iso_639_1.as_deref())
                .cmp(&score_lang(b.iso_639_1.as_deref()));
            if l != std::cmp::Ordering::Equal {
                return l;
            }
            let a_hd = i32::from(a.width.unwrap_or(0) >= 1000);
            let b_hd = i32::from(b.width.unwrap_or(0) >= 1000);
            if a_hd != b_hd {
                return a_hd.cmp(&b_hd);
            }
            let va = a.vote_average.unwrap_or(0.0);
            let vb = b.vote_average.unwrap_or(0.0);
            va.partial_cmp(&vb)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.width.unwrap_or(0).cmp(&b.width.unwrap_or(0)))
        })
        .and_then(|img| img.file_path.clone())
}

fn is_anilist_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    lower.contains("anilist.co") || lower.contains("anilistcdn")
}

async fn download_best_master(
    client: &Client,
    candidates: &[(String, &'static str)],
    min_preferred_w: u32,
    min_acceptable_w: u32,
) -> Option<MasterDownload> {
    let mut seen = HashSet::new();
    let mut best: Option<MasterDownload> = None;

    for (raw_url, source) in candidates {
        let url = raw_url.trim();
        if url.is_empty() || !seen.insert(url.to_string()) {
            continue;
        }
        let Ok(resp) = client
            .get(url)
            .header("User-Agent", USER_AGENT)
            .timeout(Duration::from_secs(20))
            .send()
            .await
        else {
            continue;
        };
        if !resp.status().is_success() {
            continue;
        }
        let Ok(bytes_raw) = resp.bytes().await else {
            continue;
        };
        if bytes_raw.len() < 256 || bytes_raw.len() > (25 << 20) {
            continue;
        }
        let bytes = bytes_raw.to_vec();
        let Ok((w, h)) = probe_dimensions(&bytes) else {
            continue;
        };
        if w < min_acceptable_w {
            continue;
        }

        let candidate = MasterDownload {
            bytes,
            width: w,
            height: h,
            source: (*source).to_string(),
        };

        let better = best
            .as_ref()
            .is_none_or(|prev| u64::from(w) * u64::from(h) > u64::from(prev.width) * u64::from(prev.height));
        if better {
            best = Some(candidate);
        }

        if best.as_ref().is_some_and(|b| b.width >= min_preferred_w) {
            return best;
        }
    }

    best
}

pub async fn fetch_candidate(
    client: &Client,
    row: CandidateRow,
    tmdb_api_key: &str,
    fribb: &FribbMaps,
) -> FetchedCandidate {
    let mut patch = MediaUpdatePatch::default();
    let mut cover_candidates: Vec<(String, &'static str)> = Vec::new();
    let mut banner_candidates: Vec<(String, &'static str)> = Vec::new();
    let mut logo_candidates: Vec<(String, &'static str)> = Vec::new();

    // 1. TMDB Combined Call (Xref OR in-memory Fribb + optional season/{n}/images in 1 HTTP call)
    let fribb_ref = fribb.lookup(row.anilist_id, row.mal_id);
    let effective_tmdb_id = if !row.tmdb_id.is_empty() {
        Some(row.tmdb_id.as_str())
    } else {
        fribb_ref.map(|f| f.tmdb_id.as_str())
    };
    let tmdb_season = fribb_ref.and_then(|f| f.tmdb_season);

    let mut tmdb_checked = false;
    if let (false, Some(raw_tmdb)) = (tmdb_api_key.is_empty(), effective_tmdb_id) {
        tmdb_checked = true;
        let (kind, tmdb_num) = if let Some(rest) = raw_tmdb.strip_prefix("tv:") {
            ("tv", rest)
        } else if let Some(rest) = raw_tmdb.strip_prefix("movie:") {
            ("movie", rest)
        } else if row.format.eq_ignore_ascii_case("MOVIE") {
            ("movie", raw_tmdb)
        } else {
            ("tv", raw_tmdb)
        };
        let append = match (kind, tmdb_season) {
            ("tv", Some(sec)) if sec >= 1 => format!("images,videos,season/{sec}/images"),
            _ => "images,videos".to_string(),
        };
        let url = format!(
            "https://api.themoviedb.org/3/{kind}/{tmdb_num}?api_key={tmdb_api_key}&append_to_response={append}&include_image_language=en,ja,null",
        );
        if let Ok(resp) = client
            .get(&url)
            .header("User-Agent", USER_AGENT)
            .timeout(Duration::from_secs(12))
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(tmdb) = resp.json::<TMDBCombinedPayload>().await {
                    if row.existing_description.is_empty() {
                        patch.description = clean_text(tmdb.overview);
                    }
                    patch.title_english = tmdb.name.or(tmdb.title).and_then(|s| clean_text(Some(s)));
                    patch.title_native = tmdb
                        .original_name
                        .or(tmdb.original_title)
                        .and_then(|s| clean_text(Some(s)));
                    if let Some(genres) = tmdb.genres {
                        let list: Vec<String> = genres
                            .into_iter()
                            .filter_map(|g| clean_text(g.name))
                            .take(6)
                            .collect();
                        if !list.is_empty() {
                            patch.genres = Some(list);
                        }
                    }
                    if let Some(vote) = tmdb.vote_average.filter(|&v| v > 0.0) {
                        patch.average_score = Some((vote * 10.0).round() as i32);
                    }
                    if let Some(next_ep) = tmdb.next_episode_to_air {
                        patch.next_airing_episode = next_ep.episode_number.filter(|&n| n > 0);
                        patch.next_airing_at = parse_future_epoch(next_ep.air_date.as_deref());
                    }
                    if let Some(videos) = tmdb.videos.and_then(|v| v.results) {
                        if let Some(yt) = videos.into_iter().find(|v| {
                            v.site.as_deref().is_some_and(|s| s.eq_ignore_ascii_case("youtube"))
                                && v.kind.as_deref() == Some("Trailer")
                                && v.key.as_deref().is_some_and(|k| !k.is_empty())
                        }) {
                            if let Some(k) = yt.key {
                                patch.trailer_thumbnail = Some(format!("https://i.ytimg.com/vi/{k}/hqdefault.jpg"));
                                patch.trailer_site = Some("youtube".to_string());
                                patch.trailer_id = Some(k);
                            }
                        }
                    }

                    let season_poster = match (kind, tmdb_season) {
                        ("tv", Some(sec)) if sec >= 1 => tmdb
                            .extra
                            .get(&format!("season/{sec}/images"))
                            .and_then(|v| serde_json::from_value::<TMDBImagesPayload>(v.clone()).ok())
                            .and_then(|si| si.posters)
                            .and_then(|v| pick_tmdb_image(&v, false)),
                        _ => None,
                    };

                    if let Some(p) = season_poster {
                        let u = format!("https://image.tmdb.org/t/p/original{p}");
                        patch.cover_extra_large = Some(u.clone());
                        cover_candidates.push((u, "tmdb"));
                    }

                    if let Some(imgs) = tmdb.images {
                        if let Some(p) = imgs
                            .posters
                            .as_deref()
                            .and_then(|v| pick_tmdb_image(v, false))
                            .or(tmdb.poster_path)
                        {
                            let u = format!("https://image.tmdb.org/t/p/original{p}");
                            if patch.cover_extra_large.is_none() {
                                patch.cover_extra_large = Some(u.clone());
                            }
                            cover_candidates.push((u, "tmdb"));
                        }
                        if let Some(b) = imgs
                            .backdrops
                            .as_deref()
                            .and_then(|v| pick_tmdb_image(v, true))
                            .or(tmdb.backdrop_path)
                        {
                            let u = format!("https://image.tmdb.org/t/p/original{b}");
                            patch.banner_image = Some(u.clone());
                            banner_candidates.push((u, "tmdb"));
                        }
                        if let Some(l) = imgs
                            .logos
                            .as_deref()
                            .and_then(|v| pick_tmdb_image(v, false))
                        {
                            if l.to_ascii_lowercase().ends_with(".png") {
                                logo_candidates
                                    .push((format!("https://image.tmdb.org/t/p/original{l}"), "tmdb"));
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Kitsu Metadata + Original Posters / Wide Banners (always checked if needed)
    let mut kitsu_id = row.kitsu_id.clone();
    if kitsu_id.is_empty() && row.mal_id > 0 {
        let map_url = format!(
            "https://kitsu.io/api/edge/mappings?filter[externalSite]=myanimelist/anime&filter[externalId]={}&include=item&fields[anime]=id",
            row.mal_id
        );
        if let Ok(resp) = client
            .get(&map_url)
            .header("Accept", "application/vnd.api+json")
            .header("User-Agent", USER_AGENT)
            .timeout(Duration::from_secs(10))
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(m) = resp.json::<KitsuMappingPayload>().await {
                    if let Some(found) = m.included.and_then(|inc| {
                        inc.into_iter()
                            .find(|n| n.kind.as_deref() == Some("anime"))
                            .and_then(|n| n.id)
                    }) {
                        patch.discovered_kitsu_id = Some(found.clone());
                        kitsu_id = found;
                    }
                }
            }
        }
    }

    if !kitsu_id.is_empty() {
        let kurl = format!(
            "https://kitsu.io/api/edge/anime/{kitsu_id}?include=categories&fields[categories]=title"
        );
        if let Ok(resp) = client
            .get(&kurl)
            .header("Accept", "application/vnd.api+json")
            .header("User-Agent", USER_AGENT)
            .timeout(Duration::from_secs(12))
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(kitsu) = resp.json::<KitsuAnimeResponse>().await {
                    if let Some(attr) = kitsu.data.and_then(|d| d.attributes) {
                        if patch.description.is_none() && row.existing_description.is_empty() {
                            patch.description = clean_text(attr.synopsis);
                        }
                        if let Some(t) = attr.titles {
                            if patch.title_english.is_none() {
                                patch.title_english = clean_text(t.en);
                            }
                            patch.title_romaji = clean_text(t.en_jp);
                            if patch.title_native.is_none() {
                                patch.title_native = clean_text(t.ja_jp);
                            }
                        }
                        if patch.genres.is_none() {
                            if let Some(inc) = kitsu.included {
                                let cats: Vec<String> = inc
                                    .into_iter()
                                    .filter(|n| n.kind.as_deref() == Some("categories"))
                                    .filter_map(|n| clean_text(n.attributes.and_then(|a| a.title)))
                                    .take(6)
                                    .collect();
                                if !cats.is_empty() {
                                    patch.genres = Some(cats);
                                }
                            }
                        }
                        if patch.average_score.is_none() {
                            if let Some(s) = attr.average_rating.and_then(|v| v.parse::<f64>().ok())
                            {
                                if s > 0.0 {
                                    patch.average_score = Some(s.round() as i32);
                                }
                            }
                        }
                        patch.popularity = attr.user_count.filter(|&v| v > 0);
                        patch.favourites = attr.favorites_count.filter(|&v| v > 0);
                        patch.episodes = attr.episode_count.filter(|&v| v > 0);
                        patch.duration_seconds = attr.episode_length.filter(|&v| v > 0).map(|m| m * 60);
                        if patch.trailer_id.is_none() {
                            if let Some(yt) = attr.youtube_video_id.and_then(|v| clean_text(Some(v))) {
                                patch.trailer_thumbnail =
                                    Some(format!("https://i.ytimg.com/vi/{yt}/hqdefault.jpg"));
                                patch.trailer_site = Some("youtube".to_string());
                                patch.trailer_id = Some(yt);
                            }
                        }
                        if patch.next_airing_at.is_none() {
                            patch.next_airing_at = parse_future_epoch(attr.next_release.as_deref());
                        }
                        if let Some(posters) = attr.poster_image {
                            for k in ["original", "large", "medium"] {
                                if let Some(u) = posters.get(k).and_then(|v| v.as_str()) {
                                    if !u.trim().is_empty() {
                                        if patch.cover_large.is_none() {
                                            patch.cover_large = Some(u.trim().to_string());
                                        }
                                        cover_candidates.push((u.trim().to_string(), "kitsu"));
                                        break;
                                    }
                                }
                            }
                        }
                        if let Some(covers) = attr.cover_image {
                            for k in ["original", "large"] {
                                if let Some(u) = covers.get(k).and_then(|v| v.as_str()) {
                                    if !u.trim().is_empty() {
                                        if patch.banner_image.is_none() {
                                            patch.banner_image = Some(u.trim().to_string());
                                        }
                                        banner_candidates.push((u.trim().to_string(), "kitsu"));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Stored non-AniList image URLs as fallback (never call AniList!)
    if !row.existing_cover.is_empty() && !is_anilist_url(&row.existing_cover) {
        let src = if row.existing_cover.contains("myanimelist.net") {
            "mal"
        } else {
            "aodb"
        };
        cover_candidates.push((row.existing_cover.clone(), src));
    }
    if !row.existing_banner.is_empty() && !is_anilist_url(&row.existing_banner) {
        banner_candidates.push((row.existing_banner.clone(), "mirror"));
    }

    let need_artwork = row.existing_cover_key.is_empty()
        || !row.existing_cover_key.contains('~')
        || row.existing_asset_source == "anilist"
        || (tmdb_checked
            && matches!(
                row.existing_asset_source.as_str(),
                "kitsu" | "mal" | "aodb"
            ));

    let (cover, banner, clearlogo) = if need_artwork {
        tokio::join!(
            download_best_master(client, &cover_candidates, 800, 220),
            download_best_master(client, &banner_candidates, 1600, 900),
            download_best_master(client, &logo_candidates, 400, 120),
        )
    } else {
        (None, None, None)
    };

    if tmdb_checked
        && cover.as_ref().is_none_or(|c| c.source != "tmdb")
        && banner.as_ref().is_none_or(|b| b.source != "tmdb")
        && matches!(row.existing_asset_source.as_str(), "kitsu" | "mal" | "aodb")
    {
        // Mark TMDB checked so rows where TMDB lacks artwork don't re-queue infinitely.
        patch.asset_source = Some(format!("{}+tmdb", row.existing_asset_source));
    }

    FetchedCandidate {
        row,
        patch,
        cover,
        banner,
        clearlogo,
    }
}
