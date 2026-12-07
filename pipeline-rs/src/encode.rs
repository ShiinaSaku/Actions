use fast_image_resize::images::Image as FirImage;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::GenericImageView;
use ravif::{AlphaColorMode, Encoder as RavifEncoder, Img};
use rgb::FromSlice;
use sha2::{Digest, Sha256};

pub struct EncodedVariant {
    pub object_key: String,
    pub content_type: &'static str,
    pub data: Vec<u8>,
}

pub struct EncodedAssetSet {
    pub asset_key: String,
    pub source_bytes: usize,
    pub avif_bytes: usize,
    pub webp_bytes: usize,
    pub variants: Vec<EncodedVariant>,
}

pub fn probe_dimensions(bytes: &[u8]) -> Result<(u32, u32), String> {
    let img = image::load_from_memory(bytes).map_err(|e| format!("decode probe error: {e}"))?;
    Ok(img.dimensions())
}

pub fn select_encode_widths(
    source_width: u32,
    target_widths: &[u32],
    max_width_cap: u32,
) -> Vec<u32> {
    let mut sorted_targets: Vec<u32> = target_widths
        .iter()
        .copied()
        .filter(|&w| w > 0)
        .collect();
    sorted_targets.sort_unstable();
    sorted_targets.dedup();

    if source_width == 0 {
        return if sorted_targets.is_empty() {
            vec![800]
        } else {
            sorted_targets
        };
    }

    let capped_source = source_width.min(max_width_cap);
    let mut selected: Vec<u32> = sorted_targets
        .into_iter()
        .filter(|&w| w <= capped_source)
        .collect();
    let highest_selected = selected.last().copied().unwrap_or(0);

    if selected.is_empty() || capped_source.saturating_sub(highest_selected) >= 120 {
        selected.push(capped_source);
    }

    selected.sort_unstable();
    selected.dedup();
    selected
}

pub fn derive_asset_key(kind: &str, media_id: i64, source: &[u8], widths: &[u32]) -> String {
    let hash_hex = hex::encode(Sha256::digest(source));
    let short_hash = &hash_hex[..10];
    let widths_part: Vec<String> = widths.iter().map(|w| w.to_string()).collect();
    format!("{kind}/{media_id}/{short_hash}~{}", widths_part.join("."))
}

pub fn encode_asset_set(
    kind: &str,
    media_id: i64,
    source_bytes: &[u8],
    target_widths: &[u32],
    preserve_alpha: bool,
    max_width_cap: u32,
) -> Result<EncodedAssetSet, String> {
    let decoded =
        image::load_from_memory(source_bytes).map_err(|e| format!("image decode failed: {e}"))?;
    let (src_w, src_h) = decoded.dimensions();
    if src_w == 0 || src_h == 0 {
        return Err("empty image dimensions".to_string());
    }

    let rgba = decoded.into_rgba8();
    let src_view = FirImage::from_vec_u8(src_w, src_h, rgba.into_raw(), PixelType::U8x4)
        .map_err(|e| format!("fir source error: {e}"))?;

    let widths = select_encode_widths(src_w, target_widths, max_width_cap);
    let asset_key = derive_asset_key(kind, media_id, source_bytes, &widths);

    let avif_quality: f32 = if preserve_alpha { 88.0 } else { 82.0 };
    let webp_quality: f32 = if preserve_alpha { 92.0 } else { 90.0 };
    let mut resizer = Resizer::new();
    let resize_alg = ResizeOptions::new()
        .resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3));

    let mut variants = Vec::with_capacity(widths.len() * 2);
    let mut avif_bytes_total = 0usize;
    let mut webp_bytes_total = 0usize;

    for &target_w in &widths {
        let out_w = target_w.min(src_w);
        let out_h = ((src_h as u64 * out_w as u64) / src_w as u64).max(1) as u32;

        let rgba_buf: Vec<u8> = if out_w == src_w && out_h == src_h {
            src_view.buffer().to_vec()
        } else {
            let mut dst = FirImage::new(out_w, out_h, PixelType::U8x4);
            resizer
                .resize(&src_view, &mut dst, &resize_alg)
                .map_err(|e| format!("lanczos resize error: {e}"))?;
            dst.into_vec()
        };

        let (webp_vec, avif_encoded) = if preserve_alpha {
            let webp_encoded = webp::Encoder::from_rgba(&rgba_buf, out_w, out_h).encode(webp_quality);
            let avif = RavifEncoder::new()
                .with_quality(avif_quality)
                .with_alpha_quality(90.0)
                .with_speed(7)
                .with_alpha_color_mode(AlphaColorMode::UnassociatedDirty)
                .with_num_threads(Some(1))
                .encode_rgba(Img::new(rgba_buf.as_rgba(), out_w as usize, out_h as usize))
                .map_err(|e| format!("ravif encode error: {e}"))?;
            (webp_encoded.to_vec(), avif)
        } else {
            let mut rgb_buf = Vec::with_capacity((out_w as usize) * (out_h as usize) * 3);
            for px in rgba_buf.chunks_exact(4) {
                rgb_buf.extend_from_slice(&px[..3]);
            }
            let webp_encoded = webp::Encoder::from_rgb(&rgb_buf, out_w, out_h).encode(webp_quality);
            let avif = RavifEncoder::new()
                .with_quality(avif_quality)
                .with_speed(7)
                .with_num_threads(Some(1))
                .encode_rgb(Img::new(rgb_buf.as_rgb(), out_w as usize, out_h as usize))
                .map_err(|e| format!("ravif encode error: {e}"))?;
            (webp_encoded.to_vec(), avif)
        };
        webp_bytes_total += webp_vec.len();

        avif_bytes_total += avif_encoded.avif_file.len();

        variants.push(EncodedVariant {
            object_key: format!("{asset_key}-{out_w}.avif"),
            content_type: "image/avif",
            data: avif_encoded.avif_file,
        });
        variants.push(EncodedVariant {
            object_key: format!("{asset_key}-{out_w}.webp"),
            content_type: "image/webp",
            data: webp_vec,
        });
    }

    Ok(EncodedAssetSet {
        asset_key,
        source_bytes: source_bytes.len(),
        avif_bytes: avif_bytes_total,
        webp_bytes: webp_bytes_total,
        variants,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn width_selection_never_upscales() {
        assert_eq!(
            select_encode_widths(2000, &[400, 800, 1200], 1200),
            vec![400, 800, 1200]
        );
        assert_eq!(
            select_encode_widths(750, &[400, 800, 1200], 1200),
            vec![400, 750]
        );
        assert_eq!(
            select_encode_widths(320, &[400, 800, 1200], 1200),
            vec![320]
        );
    }
}
