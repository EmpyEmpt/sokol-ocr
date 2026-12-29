//! Align the predicted band to nearby gaps at original image resolution.
//! This is especially important when four-pixel cells cover punctuation.
use crate::{Frame, Rect};

fn quiet_row(frame: Frame<'_>, y: u32, x0: u32, x1: u32) -> bool {
    let start = y as usize * frame.stride + 4 * x0 as usize;
    let (row, _) = frame.pixels[start..][..4 * (x1 - x0) as usize].as_chunks::<4>();
    let mut budget = 16 + (x1 - x0) / 12;
    for w in row.windows(2) {
        let diff = w[0][1].abs_diff(w[1][1]).saturating_sub(26) as u32;
        if diff > budget {
            return false;
        }
        budget -= diff;
    }
    true
}

fn column_contrast(frame: Frame<'_>, x: u32, y0: u32, y1: u32) -> u8 {
    let (mut low, mut high) = (u8::MAX, u8::MIN);
    for y in y0..y1 {
        let v = frame.pixels[y as usize * frame.stride + 4 * x as usize + 1];
        low = low.min(v);
        high = high.max(v);
    }
    high - low
}

pub(super) fn align(frame: Frame<'_>, r: Rect) -> Rect {
    let (w, h) = (r.width, r.height);
    if h < 6 || w < 4 {
        return r;
    }
    let inset = (h / 5).min(w / 8);
    let margin = ((h + 5) / 10).clamp(1, 8);
    let quiet = |y| quiet_row(frame, y, r.x + inset, r.right() - inset);
    // Keep the entire regressed span. Remove excess padding only if
    // a quiet row lies above or below the line. Never expand into an
    // adjacent band to chase a quieter border on a textured page.
    let top = (r.y..r.y + margin)
        .rev()
        .find(|&y| quiet(y))
        .map_or(r.y, |y| y + 1);
    let bottom = (r.bottom() - margin..r.bottom())
        .find(|&y| quiet(y))
        .unwrap_or(r.bottom());
    // Extend only when the boundary actually cuts a glyph. Requiring
    // a contrast drop prevents crossing unrelated grid lines.
    let extension = (h / 4).clamp(2, 12);
    let y0 = top.saturating_sub(1);
    let y1 = (bottom + 1).min(frame.height);
    let contrast = |x: u32| column_contrast(frame, x, y0, y1);
    let left = if contrast(r.x) > 48 {
        (r.x.saturating_sub(extension + 1)..r.x)
            .rev()
            .find(|&x| contrast(x) < 34)
            .map_or(r.x, |x| x + 1)
    } else {
        r.x
    };
    let right = if contrast(r.right() - 1) > 48 {
        (r.right()..(r.right() + extension + 1).min(frame.width))
            .find(|&x| contrast(x) < 34)
            .unwrap_or(r.right())
    } else {
        r.right()
    };
    Rect::new(left, top, right - left, bottom - top)
}

// Downsampling a finely tiled background can produce broad stripes that
// score as rows of text. Require exact two-axis repetition in the original
// pixels, including the margin outside a proposed line. Repeated characters
// on a single baseline do not have this vertical periodicity.
pub(super) fn tiled(frame: Frame<'_>, r: Rect) -> bool {
    let margin = r.height.min(16);
    let x = r.x.saturating_sub(margin) as usize;
    let end = (r.right() + margin).min(frame.width) as usize;
    let y = r.y.saturating_sub(margin) as usize;
    let bottom = (r.bottom() + margin).min(frame.height) as usize;
    let period = ((end - x).min(bottom - y) / 4).min(8);
    let center = y + (bottom - y) / 2;
    let row = |j| {
        let start = j * frame.stride + 4 * x;
        &frame.pixels[start..start + 4 * (end - x)]
    };
    let Some(dy) = (1..=period).find(|&dy| {
        row(center) == row(center + dy) && (y..bottom - dy).all(|j| row(j) == row(j + dy))
    }) else {
        return false;
    };
    (1..=period).any(|dx| {
        (y..y + dy).all(|j| {
            let pixels = row(j);
            pixels[..pixels.len() - 4 * dx] == pixels[4 * dx..]
        })
    })
}
