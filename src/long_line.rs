//! Evaluate wide lines without compressing the horizontal character spacing.
//! Stitch logits before CTC decoding so words, repeated characters and script
//! context survive window boundaries, even inside dense code without spaces.
use super::{HEIGHT, MAX_WIDTH, Prepared, padded_width};
use crate::{ALPHABET, Line, decode};

const STRIDE: usize = 4;
// The horizontal receptive field of the trained recognizer is 123 pixels. Keep
// at least 64 real pixels of context on both sides of any internal seam.
// Another 32 on either side lets us prefer seams through a natural ink gap.
const CONTEXT: usize = 64;
const SEARCH: usize = 32;
const ADVANCE: usize = MAX_WIDTH - 2 * (CONTEXT + SEARCH);
// Even a pathological 65,535-pixel rule must not create unbounded work.
pub(super) const LINE_LIMIT: usize = MAX_WIDTH + 31 * ADVANCE;

fn window_count(width: usize) -> usize {
    1 + width.saturating_sub(MAX_WIDTH).div_ceil(ADVANCE)
}

pub(super) fn split(full: Prepared) -> Vec<Prepared> {
    if full.width <= MAX_WIDTH {
        return vec![full];
    }
    let count = window_count(full.width);
    let mut parts = Vec::with_capacity(count);
    for i in 0..count {
        let offset = i * ADVANCE;
        let width = MAX_WIDTH.min(full.width - offset);
        let mut data = Vec::with_capacity(HEIGHT * width);
        for row in full.data.chunks_exact(full.width) {
            data.extend_from_slice(&row[offset..offset + width]);
        }
        parts.push(Prepared {
            data,
            width,
            offset,
            content: full.content,
            left: full.left,
            ink_width: full.ink_width,
        });
    }
    parts
}

// In stride-aligned coordinates either window has the complete context.
// Prefer a low-ink cut to avoid splitting a character across numerical
// differences between batch sizes. With no gap use the overlap midpoint.
fn seam(part: &Prepared) -> usize {
    let center = ADVANCE + CONTEXT + SEARCH;
    (center - SEARCH..=center + SEARCH)
        .step_by(STRIDE)
        .min_by_key(|&x| {
            let ink = part.data.chunks_exact(part.width).any(|row| row[x] > -0.8);
            (ink, x.abs_diff(center))
        })
        .unwrap_or(center)
}

pub(crate) fn rejoin(parts: Vec<(&Prepared, Vec<f32>)>, literal: bool) -> Option<Line> {
    rejoin_with(parts, ALPHABET.len(), |logits, prep| {
        decode::line(logits, prep, literal)
    })
}

pub(crate) fn rejoin_with<T: Copy>(
    mut parts: Vec<(&Prepared, Vec<T>)>,
    classes: usize,
    decode: impl FnOnce(&[T], &Prepared) -> Option<Line>,
) -> Option<Line> {
    parts.sort_unstable_by_key(|(part, _)| part.offset);
    let first = parts.first()?.0;
    let width = padded_width(first.ink_width);
    if width > LINE_LIMIT || parts.len() != window_count(width) {
        return None;
    }
    if width <= MAX_WIDTH {
        return decode(&parts[0].1, first);
    }
    let mut full = Prepared {
        data: vec![-1.0; HEIGHT * width],
        width,
        offset: 0,
        content: first.content,
        left: first.left,
        ink_width: first.ink_width,
    };
    let mut logits = Vec::with_capacity(width / STRIDE * classes);
    let mut next = 0;
    for (i, (part, scores)) in parts.into_iter().enumerate() {
        if part.offset != i * ADVANCE
            || part.content != full.content
            || part.ink_width != full.ink_width
            || part.width != (width - part.offset).min(MAX_WIDTH)
        {
            return None;
        }
        let start = next - part.offset;
        let end = if part.offset + part.width == width {
            part.width
        } else {
            seam(part)
        };
        let lo = start / STRIDE * classes;
        let hi = end / STRIDE * classes;
        logits.extend_from_slice(scores.get(lo..hi)?);
        for (dst, src) in full
            .data
            .chunks_exact_mut(width)
            .zip(part.data.chunks_exact(part.width))
        {
            dst[next..part.offset + end].copy_from_slice(&src[start..end]);
        }
        next = part.offset + end;
    }
    decode(&logits, &full)
}
