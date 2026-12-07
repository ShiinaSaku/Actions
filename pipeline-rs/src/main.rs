mod db;
mod encode;
mod r2;
mod sources;

use crate::db::{CandidateRow, MediaUpdatePatch, apply_media_update, connect_pool, load_candidates, seed_tmdb_xrefs};
use crate::encode::{EncodedAssetSet, encode_asset_set};
use crate::r2::R2Client;
use crate::sources::{FetchedCandidate, FribbMaps, fetch_candidate, load_fribb_maps};
use reqwest::Client;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, Semaphore, mpsc};

struct EncodedBundle {
    row: CandidateRow,
    patch: MediaUpdatePatch,
    cover_set: Option<EncodedAssetSet>,
    banner_set: Option<EncodedAssetSet>,
    logo_set: Option<EncodedAssetSet>,
    source_name: String,
}

fn active_cooldown(map: &mut HashMap<i64, Instant>) -> Vec<i64> {
    let now = Instant::now();
    map.retain(|_, &mut until| until > now);
    map.keys().copied().collect()
}

fn mark_cooldown(map: &mut HashMap<i64, Instant>, id: i64) {
    map.insert(id, Instant::now() + Duration::from_secs(6 * 3600));
}

#[tokio::main]
async fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let once = args.iter().any(|a| a == "--once");
    let skip_fribb = args.iter().any(|a| a == "--skip-fribb");

    let env_file = args
        .windows(2)
        .find(|w| w[0] == "--env-file")
        .map(|w| w[1].clone())
        .unwrap_or_else(|| ".env".to_string());
    let _ = dotenvy::from_filename(&env_file);

    let database_url = std::env::var("DATABASE_URL")
        .map_err(|_| "DATABASE_URL is required".to_string())?;
    let tmdb_api_key = std::env::var("TMDB_API_KEY").unwrap_or_default().trim().to_string();
    let r2_endpoint = std::env::var("R2_ENDPOINT").unwrap_or_default();
    let r2_bucket = std::env::var("R2_BUCKET").unwrap_or_else(|_| "yozora-media".to_string());
    let r2_access_key = std::env::var("R2_ACCESS_KEY_ID").unwrap_or_default();
    let r2_secret_key = std::env::var("R2_SECRET_ACCESS_KEY").unwrap_or_default();

    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let http_client = Client::builder()
        .pool_max_idle_per_host(32)
        .tcp_keepalive(Duration::from_secs(30))
        .connect_timeout(Duration::from_secs(10))
        .build()
        .map_err(|e| format!("http client build failed: {e}"))?;

    let r2 = Arc::new(R2Client::new(
        http_client.clone(),
        r2_endpoint,
        r2_bucket,
        r2_access_key,
        r2_secret_key,
    ));

    if !r2.is_configured() {
        return Err("R2 credentials (R2_ENDPOINT, R2_BUCKET, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY) are required".to_string());
    }

    let pool = connect_pool(&database_url).await?;

    let stopping = Arc::new(AtomicBool::new(false));
    {
        let stopping_flag = Arc::clone(&stopping);
        tokio::spawn(async move {
            let _ = tokio::signal::ctrl_c().await;
            eprintln!("[pipeline-rs] Shutdown signal received, draining in-flight batches...");
            stopping_flag.store(true, Ordering::SeqCst);
        });
    }

    println!(
        "[pipeline-rs] Started (cores={cpu_cores}, tmdb={}, once={once})",
        !tmdb_api_key.is_empty()
    );

    let mut fribb_maps = Arc::new(FribbMaps::default());
    if !skip_fribb {
        let cache_dir = PathBuf::from("tools/media-sync/.cache");
        let loaded = load_fribb_maps(&http_client, &cache_dir).await;
        println!(
            "[pipeline-rs] Fribb TMDB map loaded: {} anilist, {} mal",
            loaded.anilist_ids.len(),
            loaded.mal_ids.len()
        );
        if !loaded.by_anilist.is_empty() || !loaded.by_mal.is_empty() {
            match seed_tmdb_xrefs(&pool, &loaded).await {
                Ok(n) => println!("[pipeline-rs] Fribb TMDB xrefs seeded: {n}"),
                Err(e) => eprintln!("[pipeline-rs] Fribb seed warning: {e}"),
            }
        }
        fribb_maps = Arc::new(loaded);
    }

    let cooldown = Arc::new(Mutex::new(HashMap::<i64, Instant>::new()));
    let total_synced_all = Arc::new(AtomicUsize::new(0));
    let mut last_fribb_at = Instant::now();

    while !stopping.load(Ordering::SeqCst) {
        if !skip_fribb && last_fribb_at.elapsed() >= Duration::from_secs(24 * 3600) {
            let cache_dir = PathBuf::from("tools/media-sync/.cache");
            let loaded = load_fribb_maps(&http_client, &cache_dir).await;
            if let Ok(n) = seed_tmdb_xrefs(&pool, &loaded).await {
                println!("[pipeline-rs] Daily Fribb TMDB xrefs seeded: {n}");
            }
            fribb_maps = Arc::new(loaded);
            last_fribb_at = Instant::now();
        }

        let excluded = {
            let mut guard = cooldown.lock().await;
            active_cooldown(&mut guard)
        };
        let candidates = match load_candidates(
            &pool,
            160,
            !tmdb_api_key.is_empty(),
            &excluded,
            &fribb_maps.anilist_ids,
            &fribb_maps.mal_ids,
        )
        .await
        {
            Ok(rows) => rows,
            Err(e) => {
                eprintln!("[pipeline-rs] Candidate query error: {e}");
                if once {
                    return Err(e);
                }
                tokio::time::sleep(Duration::from_secs(15)).await;
                continue;
            }
        };

        if candidates.is_empty() {
            println!("[pipeline-rs] Queue caught up — sleeping 10m");
            if once {
                break;
            }
            for _ in 0..600 {
                if stopping.load(Ordering::SeqCst) {
                    break;
                }
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
            continue;
        }

        let batch_started = Instant::now();
        let batch_len = candidates.len();
        let cooldown_shared = Arc::clone(&cooldown);

        let (fetch_tx, fetch_rx) = mpsc::channel::<FetchedCandidate>(64);
        let (encode_tx, mut encode_rx) = mpsc::channel::<EncodedBundle>(64);

        // Stage 1: Concurrent async HTTP/2 fetcher pool (TMDB + Kitsu + image masters)
        let fetch_client = http_client.clone();
        let tmdb_key_clone = tmdb_api_key.clone();
        let fribb_clone = Arc::clone(&fribb_maps);
        let fetch_handle = tokio::spawn(async move {
            let sem = Arc::new(Semaphore::new(36));
            let mut join_handles = Vec::with_capacity(candidates.len());
            for row in candidates {
                let permit = sem.clone().acquire_owned().await.ok();
                let c = fetch_client.clone();
                let key = tmdb_key_clone.clone();
                let fm = Arc::clone(&fribb_clone);
                let tx = fetch_tx.clone();
                join_handles.push(tokio::spawn(async move {
                    let _permit = permit;
                    let fetched = fetch_candidate(&c, row, &key, &fm).await;
                    let _ = tx.send(fetched).await;
                }));
            }
            for h in join_handles {
                let _ = h.await;
            }
        });

        // Stage 2: Dedicated multi-core SIMD Lanczos3 + AVIF/WebP encoders
        let encode_rx_shared = Arc::new(Mutex::new(fetch_rx));
        let mut encode_handles = Vec::with_capacity(cpu_cores);
        for _ in 0..cpu_cores {
            let rx = Arc::clone(&encode_rx_shared);
            let tx = encode_tx.clone();
            encode_handles.push(tokio::spawn(async move {
                loop {
                    let item = {
                        let mut guard = rx.lock().await;
                        guard.recv().await
                    };
                    let Some(fetched) = item else {
                        break;
                    };

                    let row = fetched.row;
                    let patch = fetched.patch;
                    let cover = fetched.cover;
                    let banner = fetched.banner;
                    let logo = fetched.clearlogo;

                    let encoded = tokio::task::spawn_blocking(move || {
                        let media_id = row.id;
                        let mut source_names: Vec<String> = Vec::new();

                        let cover_set = cover.and_then(|m| {
                            match encode_asset_set("c", media_id, &m.bytes, &[400, 800, 1200], false, 1200) {
                                Ok(set) => {
                                    source_names.push(m.source);
                                    Some(set)
                                }
                                Err(_) => None,
                            }
                        });

                        let banner_set = banner.and_then(|m| {
                            match encode_asset_set("b", media_id, &m.bytes, &[1280, 1920], false, 1920) {
                                Ok(set) => {
                                    source_names.push(m.source);
                                    Some(set)
                                }
                                Err(_) => None,
                            }
                        });

                        let logo_set = logo.and_then(|m| {
                            match encode_asset_set("l", media_id, &m.bytes, &[800], true, 900) {
                                Ok(set) => Some(set),
                                Err(_) => None,
                            }
                        });

                        let source_name = if source_names.iter().any(|s| s == "tmdb") {
                            "tmdb".to_string()
                        } else {
                            source_names.into_iter().next().unwrap_or_default()
                        };
                        EncodedBundle {
                            row,
                            patch,
                            cover_set,
                            banner_set,
                            logo_set,
                            source_name,
                        }
                    })
                    .await;

                    if let Ok(bundle) = encoded {
                        if tx.send(bundle).await.is_err() {
                            break;
                        }
                    }
                }
            }));
        }
        drop(encode_tx);

        // Stage 3: Concurrent HTTP/2 R2 PUTs + Neon Postgres updates
        let batch_synced = Arc::new(AtomicUsize::new(0));
        let batch_raw_bytes = Arc::new(AtomicUsize::new(0));
        let batch_avif_bytes = Arc::new(AtomicUsize::new(0));
        let upload_sem = Arc::new(Semaphore::new(24));
        let mut upload_handles = Vec::new();

        while let Some(mut bundle) = encode_rx.recv().await {
            let permit = upload_sem.clone().acquire_owned().await.ok();
            let r2_ref = Arc::clone(&r2);
            let pool_ref = pool.clone();
            let synced_ctr = Arc::clone(&batch_synced);
            let raw_ctr = Arc::clone(&batch_raw_bytes);
            let avif_ctr = Arc::clone(&batch_avif_bytes);
            let total_ctr = Arc::clone(&total_synced_all);
            let cd_ref = Arc::clone(&cooldown_shared);

            upload_handles.push(tokio::spawn(async move {
                let _permit = permit;
                let media_id = bundle.row.id;
                let title = bundle.row.title_default.clone();

                let mut upload_failed = false;

                async fn put_all(r2: &R2Client, set: &EncodedAssetSet) -> Result<(), String> {
                    for v in &set.variants {
                        r2.put_object(&v.object_key, v.content_type, &v.data).await?;
                    }
                    Ok(())
                }

                if let Some(ref cs) = bundle.cover_set {
                    if let Err(e) = put_all(&r2_ref, cs).await {
                        eprintln!("[warn] cover upload id={media_id}: {e}");
                        upload_failed = true;
                    } else {
                        raw_ctr.fetch_add(cs.source_bytes, Ordering::Relaxed);
                        avif_ctr.fetch_add(cs.avif_bytes, Ordering::Relaxed);
                        bundle.patch.cover_asset_key = Some(cs.asset_key.clone());
                    }
                }
                if let Some(ref bs) = bundle.banner_set {
                    if let Err(e) = put_all(&r2_ref, bs).await {
                        eprintln!("[warn] banner upload id={media_id}: {e}");
                        upload_failed = true;
                    } else {
                        raw_ctr.fetch_add(bs.source_bytes, Ordering::Relaxed);
                        avif_ctr.fetch_add(bs.avif_bytes, Ordering::Relaxed);
                        bundle.patch.banner_asset_key = Some(bs.asset_key.clone());
                    }
                }
                if let Some(ref ls) = bundle.logo_set {
                    if let Err(e) = put_all(&r2_ref, ls).await {
                        eprintln!("[warn] logo upload id={media_id}: {e}");
                    } else {
                        raw_ctr.fetch_add(ls.source_bytes, Ordering::Relaxed);
                        avif_ctr.fetch_add(ls.avif_bytes, Ordering::Relaxed);
                        bundle.patch.clearlogo_asset_key = Some(ls.asset_key.clone());
                    }
                }

                if bundle.patch.cover_asset_key.is_some() || bundle.patch.banner_asset_key.is_some()
                {
                    bundle.patch.mark_assets_synced = true;
                    if !bundle.source_name.is_empty() {
                        bundle.patch.asset_source = Some(bundle.source_name.clone());
                    }
                }

                let has_any_write = bundle.patch.mark_assets_synced
                    || bundle.patch.description.is_some()
                    || bundle.patch.genres.is_some()
                    || bundle.patch.next_airing_at.is_some()
                    || bundle.patch.asset_source.is_some();

                if upload_failed || !has_any_write {
                    let mut cd = cd_ref.lock().await;
                    mark_cooldown(&mut cd, media_id);
                    return;
                }

                if let Err(e) = apply_media_update(&pool_ref, media_id, &bundle.patch).await {
                    eprintln!("[warn] db update id={media_id}: {e}");
                    let mut cd = cd_ref.lock().await;
                    mark_cooldown(&mut cd, media_id);
                    return;
                }

                let n = synced_ctr.fetch_add(1, Ordering::Relaxed) + 1;
                let total_n = total_ctr.fetch_add(1, Ordering::Relaxed) + 1;
                if n % 10 == 0 || bundle.patch.cover_asset_key.is_some() {
                    println!(
                        "  [#{total_n}] {title} -> src={} cover={} banner={}",
                        bundle.patch.asset_source.as_deref().unwrap_or("meta"),
                        bundle.patch.cover_asset_key.as_deref().unwrap_or("-"),
                        bundle.patch.banner_asset_key.as_deref().unwrap_or("-")
                    );
                }
            }));
        }

        let _ = fetch_handle.await;
        for h in encode_handles {
            let _ = h.await;
        }
        for h in upload_handles {
            let _ = h.await;
        }

        let secs = batch_started.elapsed().as_secs_f64().max(0.1);
        let done_count = batch_synced.load(Ordering::Relaxed);
        let rate_per_min = (done_count as f64 / secs) * 60.0;
        let raw_mb = batch_raw_bytes.load(Ordering::Relaxed) as f64 / 1_048_576.0;
        let avif_mb = batch_avif_bytes.load(Ordering::Relaxed) as f64 / 1_048_576.0;

        println!(
            "[pipeline-rs] Batch finished: {done_count}/{batch_len} in {secs:.1}s ({rate_per_min:.1} anime/min | raw={raw_mb:.1} MB -> avif={avif_mb:.1} MB)"
        );

        if once {
            break;
        }
    }

    println!("[pipeline-rs] Exited cleanly.");
    Ok(())
}
