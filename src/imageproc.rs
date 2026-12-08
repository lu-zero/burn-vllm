//! Image and video preprocessing for the Clipstral embedder: decode, keep-ratio resize
//! (area-average, matching the OpenCV INTER_AREA default), SigLIP normalization, patch
//! extraction, and ffmpeg-based video frame sampling.

use anyhow::{Context, Result, bail};
use std::path::Path;

/// SigLIP normalization used by the published image processor.
const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];
/// Patch size x spatial merge factor: each side rounds up to a multiple of this.
pub const GRID_UNIT: usize = 28;

/// A normalized RGB image `[3, h, w]` ready for patch extraction.
pub struct PreparedImage {
    pub pixels: Vec<f32>,
    pub h: usize,
    pub w: usize,
}

/// Per-axis source-to-destination overlap weights (area resampling).
fn axis_weights(src: usize, dst: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = src as f64 / dst as f64;
    (0..dst)
        .map(|o| {
            let (begin, end) = (o as f64 * scale, (o + 1) as f64 * scale);
            let mut w = Vec::new();
            let mut sum = 0.0f64;
            for i in begin.floor() as usize..end.ceil() as usize {
                let overlap = (end.min(i as f64 + 1.0) - begin.max(i as f64)).max(0.0);
                if overlap > 0.0 && i < src {
                    w.push((i, overlap as f32));
                    sum += overlap;
                }
            }
            w.iter_mut().for_each(|(_, v)| *v /= sum as f32);
            w
        })
        .collect()
}

/// Area-average resize (OpenCV `INTER_AREA` for downscaling); bilinear when enlarging.
fn resize_plane(src: &[f32], h: usize, w: usize, nh: usize, nw: usize) -> Vec<f32> {
    if nh <= h && nw <= w {
        let ys = axis_weights(h, nh);
        let xs = axis_weights(w, nw);
        let mut out = vec![0f32; nh * nw];
        for (oy, yw) in ys.iter().enumerate() {
            for (ox, xw) in xs.iter().enumerate() {
                let mut acc = 0.0f32;
                for &(sy, wy) in yw {
                    for &(sx, wx) in xw {
                        acc += src[sy * w + sx] * wy * wx;
                    }
                }
                out[oy * nw + ox] = acc;
            }
        }
        return out;
    }
    // Enlarging: bilinear with half-pixel centers (INTER_AREA's documented fallback).
    let (sy, sx) = (h as f32 / nh as f32, w as f32 / nw as f32);
    let mut out = vec![0f32; nh * nw];
    for oy in 0..nh {
        let y = ((oy as f32 + 0.5) * sy - 0.5).clamp(0.0, (h - 1) as f32);
        let (y0, fy) = (y.floor() as usize, y.fract());
        let y1 = (y0 + 1).min(h - 1);
        for ox in 0..nw {
            let x = ((ox as f32 + 0.5) * sx - 0.5).clamp(0.0, (w - 1) as f32);
            let (x0, fx) = (x.floor() as usize, x.fract());
            let x1 = (x0 + 1).min(w - 1);
            let top = src[y0 * w + x0] * (1.0 - fx) + src[y0 * w + x1] * fx;
            let bot = src[y1 * w + x0] * (1.0 - fx) + src[y1 * w + x1] * fx;
            out[oy * nw + ox] = top * (1.0 - fy) + bot * fy;
        }
    }
    out
}

/// Keep-ratio transform: longest side to `max_size`, each side rounded UP to a multiple
/// of [`GRID_UNIT`] (the training transform), then normalize.
pub fn prepare(mut planes: Vec<f32>, h: usize, w: usize, max_size: usize) -> Result<PreparedImage> {
    if h == 0 || w == 0 || planes.len() != 3 * h * w {
        bail!("bad image planes: {h}x{w} with {} values", planes.len());
    }
    let scale = max_size as f64 / h.max(w) as f64;
    let round_up = |v: usize| v.div_ceil(GRID_UNIT) * GRID_UNIT;
    let nh = round_up(((h as f64 * scale).round() as usize).max(1));
    let nw = round_up(((w as f64 * scale).round() as usize).max(1));
    let hw = h * w;
    for c in 0..3 {
        let r = resize_plane(&planes[c * hw..(c + 1) * hw], h, w, nh, nw);
        planes[c * nh * nw..(c + 1) * nh * nw].copy_from_slice(&r);
    }
    planes.truncate(3 * nh * nw);
    for c in 0..3 {
        for p in &mut planes[c * nh * nw..(c + 1) * nh * nw] {
            *p = (*p - MEAN[c]) / STD[c];
        }
    }
    Ok(PreparedImage {
        pixels: planes,
        h: nh,
        w: nw,
    })
}

/// RGB8 pixels to `[0, 1]` planes `[3, h, w]`.
fn planes_from_rgb(rgb: &[u8], h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut planes = vec![0f32; 3 * hw];
    for i in 0..hw {
        for c in 0..3 {
            planes[c * hw + i] = rgb[i * 3 + c] as f32 / 255.0;
        }
    }
    planes
}

/// Decode an image file and apply the default `keep_ratio` transform at `max_size`.
pub fn load_image(path: &Path, max_size: usize) -> Result<PreparedImage> {
    let img = image::open(path).with_context(|| format!("decoding {}", path.display()))?;
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    prepare(planes_from_rgb(rgb.as_raw(), h, w), h, w, max_size)
}

/// Non-overlapping `patch x patch` patches in convolution-column order
/// `(channel, kh, kw)`: `out[token, (c*patch + kh)*patch + kw]`, token = row*gw + col.
pub fn patch_columns(planes: &[f32], h: usize, w: usize, patch: usize) -> (Vec<f32>, usize, usize) {
    let (gh, gw) = (h / patch, w / patch);
    let k = 3 * patch * patch;
    let mut out = vec![0f32; gh * gw * k];
    for r in 0..gh {
        for c in 0..gw {
            let mut o = (r * gw + c) * k;
            for ch in 0..3 {
                for kh in 0..patch {
                    let row = &planes[ch * h * w + (r * patch + kh) * w..][c * patch..];
                    out[o..o + patch].copy_from_slice(&row[..patch]);
                    o += patch;
                }
            }
        }
    }
    (out, gh, gw)
}

/// `n` evenly spaced RGB frames of a video, each prepared with the keep-ratio transform.
pub fn load_video_frames(path: &Path, n: usize, max_size: usize) -> Result<Vec<PreparedImage>> {
    let probe = std::process::Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_frames,avg_frame_rate,duration",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .context("running ffprobe (is ffmpeg installed?)")?;
    if !probe.status.success() {
        bail!(
            "ffprobe failed on {}: {}",
            path.display(),
            String::from_utf8_lossy(&probe.stderr)
        );
    }
    let meta: serde_json::Value =
        serde_json::from_slice(&probe.stdout).context("parsing ffprobe output")?;
    let stream = &meta["streams"][0];
    let w = stream["width"].as_u64().context("video width")? as usize;
    let h = stream["height"].as_u64().context("video height")? as usize;
    let frames = match stream["nb_frames"]
        .as_str()
        .and_then(|s| s.parse::<f64>().ok())
    {
        Some(f) if f >= 1.0 => f,
        _ => {
            let fps = stream["avg_frame_rate"]
                .as_str()
                .and_then(|s| s.split_once('/'))
                .and_then(|(a, b)| {
                    let (a, b) = (a.parse::<f64>().ok()?, b.parse::<f64>().ok()?);
                    (b > 0.0).then_some(a / b)
                })
                .unwrap_or(30.0);
            let secs = stream["duration"]
                .as_str()
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(0.0);
            (fps * secs).max(1.0)
        }
    };
    // Same sampling as the reference: round(linspace(0, total - 1, n)).
    let last = frames - 1.0;
    let mut idx: Vec<u64> = (0..n)
        .map(|i| {
            if n == 1 {
                0
            } else {
                (i as f64 * last / (n - 1) as f64).round() as u64
            }
        })
        .collect();
    idx.dedup();
    let select = idx
        .iter()
        .map(|i| format!("eq(n\\,{i})"))
        .collect::<Vec<_>>()
        .join("+");
    let out = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args([
            "-vf",
            &format!("select='{select}'"),
            "-fps_mode",
            "passthrough",
            "-frames:v",
            &idx.len().to_string(),
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ])
        .output()
        .context("running ffmpeg")?;
    if !out.status.success() {
        bail!(
            "ffmpeg failed on {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let frame_bytes = w * h * 3;
    let mut images = Vec::with_capacity(n);
    for chunk in out.stdout.chunks_exact(frame_bytes) {
        images.push(prepare(planes_from_rgb(chunk, h, w), h, w, max_size)?);
    }
    if images.is_empty() {
        bail!("no frames decoded from {}", path.display());
    }
    // Short videos: repeat the last frame so the temporal encoder always sees `n` frames.
    while images.len() < n {
        let last = images.len() - 1;
        let f = &images[last];
        images.push(PreparedImage {
            pixels: f.pixels.clone(),
            h: f.h,
            w: f.w,
        });
    }
    Ok(images)
}
