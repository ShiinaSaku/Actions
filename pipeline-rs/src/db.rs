use sqlx::{PgPool, postgres::PgPoolOptions};
use std::time::Duration;

#[derive(Debug, Clone, sqlx::FromRow)]
pub struct CandidateRow {
    pub id: i64,
    pub anilist_id: i32,
    pub mal_id: i32,
    pub format: String,
    pub status: String,
    pub title_default: String,
    pub existing_cover: String,
    pub existing_banner: String,
    pub existing_description: String,
    pub existing_cover_key: String,
    pub existing_asset_source: String,
    pub kitsu_id: String,
    pub tmdb_id: String,
}

#[derive(Debug, Default)]
pub struct MediaUpdatePatch {
    pub title_english: Option<String>,
    pub title_romaji: Option<String>,
    pub title_native: Option<String>,
    pub description: Option<String>,
    pub genres: Option<Vec<String>>,
    pub average_score: Option<i32>,
    pub popularity: Option<i32>,
    pub favourites: Option<i32>,
    pub episodes: Option<i32>,
    pub duration_seconds: Option<i32>,
    pub banner_image: Option<String>,
    pub cover_large: Option<String>,
    pub cover_extra_large: Option<String>,
    pub trailer_id: Option<String>,
    pub trailer_site: Option<String>,
    pub trailer_thumbnail: Option<String>,
    pub next_airing_episode: Option<i32>,
    pub next_airing_at: Option<i32>,
    pub cover_asset_key: Option<String>,
    pub banner_asset_key: Option<String>,
    pub clearlogo_asset_key: Option<String>,
    pub asset_source: Option<String>,
    pub discovered_kitsu_id: Option<String>,
    pub mark_assets_synced: bool,
}

pub async fn connect_pool(database_url: &str) -> Result<PgPool, String> {
    PgPoolOptions::new()
        .max_connections(12)
        .acquire_timeout(Duration::from_secs(20))
        .connect(database_url)
        .await
        .map_err(|e| format!("postgres connect failed: {e}"))
}

#[derive(sqlx::FromRow)]
struct FribbTargetRow {
    id: i64,
    anilist_id: Option<i32>,
    mal_id: Option<i32>,
}

pub async fn seed_tmdb_xrefs(
    pool: &PgPool,
    fribb: &crate::sources::FribbMaps,
) -> Result<usize, String> {
    let missing: Vec<FribbTargetRow> = sqlx::query_as(
        r#"
        SELECT m.id, m.anilist_id, m.mal_id
        FROM media m
        WHERE (m.anilist_id IS NOT NULL OR m.mal_id IS NOT NULL)
          AND NOT EXISTS (
            SELECT 1 FROM media_xref x
            WHERE x.media_id = m.id AND x.provider = 'tmdb'
          )
        "#,
    )
    .fetch_all(pool)
    .await
    .map_err(|e| format!("query missing tmdb xrefs failed: {e}"))?;

    let mut media_ids = Vec::with_capacity(missing.len());
    let mut providers = Vec::with_capacity(missing.len());
    let mut external_ids = Vec::with_capacity(missing.len());

    for row in missing {
        let tmdb_ref = row
            .anilist_id
            .and_then(|id| fribb.by_anilist.get(&id))
            .or_else(|| row.mal_id.and_then(|id| fribb.by_mal.get(&id)));
        if let Some(t) = tmdb_ref {
            media_ids.push(row.id);
            providers.push("tmdb".to_string());
            external_ids.push(t.tmdb_id.clone());
        }
    }

    let total = media_ids.len();
    for chunk_start in (0..total).step_by(1000) {
        let chunk_end = (chunk_start + 1000).min(total);
        sqlx::query(
            r#"
            INSERT INTO media_xref (media_id, provider, external_id)
            SELECT * FROM UNNEST($1::bigint[], $2::text[], $3::text[])
            ON CONFLICT DO NOTHING
            "#,
        )
        .bind(&media_ids[chunk_start..chunk_end])
        .bind(&providers[chunk_start..chunk_end])
        .bind(&external_ids[chunk_start..chunk_end])
        .execute(pool)
        .await
        .map_err(|e| format!("insert tmdb xrefs failed: {e}"))?;
    }

    Ok(total)
}

pub async fn load_candidates(
    pool: &PgPool,
    limit: i64,
    has_tmdb_key: bool,
    exclude_ids: &[i64],
    tmdb_anilist_ids: &[i32],
    tmdb_mal_ids: &[i32],
) -> Result<Vec<CandidateRow>, String> {
    let excluded: Vec<i64> = if exclude_ids.is_empty() {
        vec![-1]
    } else {
        exclude_ids.to_vec()
    };

    sqlx::query_as::<_, CandidateRow>(
        r#"
        WITH prioritized AS (
          SELECT
            m.id,
            COALESCE(m.anilist_id, 0) AS anilist_id,
            COALESCE(m.mal_id, 0) AS mal_id,
            COALESCE(m.format, 'TV') AS format,
            COALESCE(m.status, '') AS status,
            m.title_default,
            COALESCE(m.cover_extra_large, m.cover_large, m.cover_medium, m.thumbnail, '') AS existing_cover,
            COALESCE(m.banner_image, '') AS existing_banner,
            COALESCE(m.description, '') AS existing_description,
            COALESCE(m.cover_asset_key, '') AS existing_cover_key,
            COALESCE(m.asset_source, '') AS existing_asset_source,
            COALESCE(MAX(CASE WHEN x.provider = 'kitsu' THEN x.external_id END), '') AS kitsu_id,
            COALESCE(MAX(CASE WHEN x.provider = 'tmdb' THEN x.external_id END), '') AS tmdb_id,
            EXISTS(
              SELECT 1 FROM anime_entries ae WHERE ae.anilist_id = m.anilist_id
            ) AS in_user_library,
            COALESCE(m.popularity, 0) AS pop,
            COALESCE(m.season_year, 0) AS yr
          FROM media m
          LEFT JOIN media_xref x ON x.media_id = m.id AND x.provider IN ('kitsu', 'tmdb')
          WHERE (m.anilist_id IS NOT NULL OR m.mal_id IS NOT NULL)
            AND COALESCE(m.format, 'TV') IN ('TV', 'TV_SHORT', 'MOVIE', 'SPECIAL', 'OVA', 'ONA', 'MUSIC')
            AND m.id <> ALL($1)
          GROUP BY m.id
        )
        SELECT
          id,
          anilist_id,
          mal_id,
          format,
          status,
          title_default,
          existing_cover,
          existing_banner,
          existing_description,
          existing_cover_key,
          existing_asset_source,
          kitsu_id,
          tmdb_id
        FROM prioritized
        WHERE
          existing_description = ''
          OR existing_cover_key = ''
          OR existing_cover_key NOT LIKE '%~%'
          OR existing_asset_source = 'anilist'
          OR (status = 'RELEASING' AND id IN (
            SELECT id FROM media WHERE status = 'RELEASING' AND updated_at < NOW() - INTERVAL '6 hours'
          ))
          OR (
            $2
            AND existing_asset_source IN ('kitsu', 'mal', 'aodb')
            AND (tmdb_id <> '' OR anilist_id = ANY($4) OR mal_id = ANY($5))
          )
        ORDER BY
          CASE WHEN in_user_library THEN 0 ELSE 1 END,
          CASE WHEN status = 'RELEASING' THEN 0 ELSE 1 END,
          CASE WHEN existing_cover_key = '' OR existing_cover_key NOT LIKE '%~%' THEN 0 ELSE 1 END,
          yr DESC,
          pop DESC,
          id ASC
        LIMIT $3
        "#,
    )
    .bind(&excluded)
    .bind(has_tmdb_key)
    .bind(limit)
    .bind(tmdb_anilist_ids)
    .bind(tmdb_mal_ids)
    .fetch_all(pool)
    .await
    .map_err(|e| format!("load_candidates failed: {e}"))
}

pub async fn apply_media_update(
    pool: &PgPool,
    media_id: i64,
    patch: &MediaUpdatePatch,
) -> Result<(), String> {
    if let Some(ref kitsu_id) = patch.discovered_kitsu_id {
        if !kitsu_id.is_empty() {
            let _ = sqlx::query(
                "INSERT INTO media_xref (media_id, provider, external_id) VALUES ($1, 'kitsu', $2) ON CONFLICT DO NOTHING",
            )
            .bind(media_id)
            .bind(kitsu_id)
            .execute(pool)
            .await;
        }
    }

    sqlx::query(
        r#"
        UPDATE media
        SET
          title_english = COALESCE($2, title_english),
          title_romaji = COALESCE($3, title_romaji),
          title_native = COALESCE($4, title_native),
          description = COALESCE($5, description),
          genres = COALESCE($6, genres),
          average_score = COALESCE($7, average_score),
          popularity = COALESCE($8, popularity),
          favourites = COALESCE($9, favourites),
          episodes = COALESCE($10, episodes),
          duration_seconds = COALESCE($11, duration_seconds),
          banner_image = COALESCE($12, banner_image),
          cover_large = COALESCE($13, cover_large),
          cover_extra_large = COALESCE($14, cover_extra_large),
          trailer_id = COALESCE($15, trailer_id),
          trailer_site = COALESCE($16, trailer_site),
          trailer_thumbnail = COALESCE($17, trailer_thumbnail),
          next_airing_episode = COALESCE($18, next_airing_episode),
          next_airing_at = COALESCE($19, next_airing_at),
          cover_asset_key = COALESCE($20, cover_asset_key),
          banner_asset_key = COALESCE($21, banner_asset_key),
          clearlogo_asset_key = COALESCE($22, clearlogo_asset_key),
          asset_source = COALESCE($23, asset_source),
          assets_synced_at = CASE WHEN $24 THEN NOW() ELSE assets_synced_at END,
          updated_at = NOW()
        WHERE id = $1
        "#,
    )
    .bind(media_id)
    .bind(&patch.title_english)
    .bind(&patch.title_romaji)
    .bind(&patch.title_native)
    .bind(&patch.description)
    .bind(&patch.genres)
    .bind(patch.average_score)
    .bind(patch.popularity)
    .bind(patch.favourites)
    .bind(patch.episodes)
    .bind(patch.duration_seconds)
    .bind(&patch.banner_image)
    .bind(&patch.cover_large)
    .bind(&patch.cover_extra_large)
    .bind(&patch.trailer_id)
    .bind(&patch.trailer_site)
    .bind(&patch.trailer_thumbnail)
    .bind(patch.next_airing_episode)
    .bind(patch.next_airing_at)
    .bind(&patch.cover_asset_key)
    .bind(&patch.banner_asset_key)
    .bind(&patch.clearlogo_asset_key)
    .bind(&patch.asset_source)
    .bind(patch.mark_assets_synced)
    .execute(pool)
    .await
    .map_err(|e| format!("apply_media_update id={media_id} failed: {e}"))?;

    Ok(())
}
