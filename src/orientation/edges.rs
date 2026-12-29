//! Trace the stronger color contours in a bit mask. Retain the endpoints of
//! horizontal runs for projection in any direction. This keeps the projected
//! extents exact without a full-frame point list or a raster per contour.
use super::geometry::Point;
use crate::{Frame, Line, Rect, layout};

pub(super) struct Contour {
    pub bounds: Rect,
    pub points: Vec<Point>,
    pub ink: usize,
}

// Text touching a saturated stroke shares a color-edge contour with
// that graphic. On a large sparse contour, retain the neutral contrast
// across all three channels when it separates a smaller object.
fn separate(
    frame: Frame<'_>,
    points: &[Point],
    ink: usize,
    mask: &mut [u16],
    stride: usize,
    wide: bool,
) -> bool {
    let corners = |x: usize, y: usize| {
        let i = (y - 1) * frame.stride + (x - 1) * 4;
        [i, i + 4, i + frame.stride, i + frame.stride + 4].map(|j| {
            let p = &frame.pixels[j..j + 4];
            (p[0].min(p[1]).min(p[2]), p[0].max(p[1]).max(p[2]))
        })
    };
    let mut chroma = 0;
    let mut tone = 0;
    let mut n = 0;
    for &Point(x, y) in points.iter().step_by(points.len().div_ceil(48)) {
        let p = corners(x as usize, y as usize);
        let threshold = if wide { 64 } else { 96 };
        chroma += usize::from(p.iter().any(|&(a, b)| b - a > threshold));
        // A sparse stroke can dominate its own contour. Estimate the
        // actual surrounding tone a few pixels off the stroke instead.
        let sample = if wide {
            corners(
                (x as usize + 4).min(frame.width as usize - 1),
                (y as usize + 4).min(frame.height as usize - 1),
            )
        } else {
            p
        };
        tone += sample
            .iter()
            .map(|&(a, b)| a as usize + b as usize)
            .sum::<usize>();
        n += 1;
    }
    if chroma * (if wide { 8 } else { 3 }) < n {
        return false;
    }
    let bright = tone < n * 4 * 255;
    let mut kept = Vec::new();
    for pair in points.as_chunks::<2>().0 {
        let y = pair[0].1 as usize;
        for x in pair[0].0 as usize..=pair[1].0 as usize {
            let v = corners(x, y).map(|(a, b)| {
                let light = if bright { a } else { 255 - b };
                if wide {
                    light.saturating_sub(b - a)
                } else {
                    light
                }
            });
            let hi = v[0].max(v[1]).max(v[2]).max(v[3]);
            if (!wide || hi >= 96)
                && hi - v[0].min(v[1]).min(v[2]).min(v[3]) >= if wide { 48 } else { 64 }
            {
                kept.push((y * stride + 1 + (x - 1) / 16, 1u16 << ((x - 1) % 16)));
            }
        }
        if kept.len() * 2 >= ink {
            return false;
        }
    }
    if kept.len() < 24 {
        return false;
    }
    // Requeue only a strict subset. Every member is at or after the seed.
    for (i, bits) in kept {
        mask[i] |= bits;
    }
    true
}

// Only discard isolated labels. On a slope, the horizontal reader can be
// highly confident in just one word or even a suffix. Preserve that ink
// when more contours immediately precede or follow the fragment.
fn continues(mask: &[u16], stride: usize, r: Rect, frame: Frame<'_>) -> bool {
    let h = r.height;
    let top = r.y.saturating_sub(h / 2).max(1);
    let bottom = (r.bottom() + h / 2).min(frame.height - 1);
    for (a, b) in [
        (r.x.saturating_sub(h).max(1), r.x.saturating_sub(1)),
        (r.right() + 2, (r.right() + h).min(frame.width)),
    ] {
        if a >= b {
            continue;
        }
        let x = a as usize - 1;
        let end = b as usize - 1;
        let mut count = 0;
        for i in x / 16..end.div_ceil(16) {
            let left = x.saturating_sub(i * 16);
            let right = (end - i * 16).min(16);
            let bits = ((1u32 << right) - (1u32 << left)) as u16;
            for y in top..=bottom {
                count += (mask[y as usize * stride + 1 + i] & bits).count_ones();
                if count >= h {
                    return true;
                }
            }
        }
    }
    false
}

pub(crate) struct SearchMask {
    mask: Vec<u16>,
    stride: usize,
}

// Pixel contrasts are independent of OCR. On larger pages compute them
// while the first pass reads the horizontal labels.
pub(crate) fn prepare(frame: Frame<'_>) -> SearchMask {
    prepare_at(frame, 64)
}

pub(super) fn prepare_at(frame: Frame<'_>, contrast: u8) -> SearchMask {
    let width = frame.width as usize;
    let height = frame.height as usize;
    // Padding with one empty word or row on each side lets every run
    // consider its eight-connected neighbors without edge special cases.
    let stride = (width - 1).div_ceil(16) + 2;
    let mut mask = vec![0u16; stride * (height + 1)];
    let mut edges = layout::EdgeMask::new(width);
    for y in 1..height {
        let row = |y| &frame.pixels[y * frame.stride..y * frame.stride + width * 4];
        let start = y * stride + 1;
        mask[start..start + stride - 2].copy_from_slice(edges.scan(row(y - 1), row(y), contrast));
    }
    SearchMask { mask, stride }
}

pub(super) fn find(frame: Frame<'_>, lines: &[Line], prepared: Option<SearchMask>) -> Vec<Contour> {
    if frame.width < 6 || frame.height < 6 {
        return Vec::new();
    }
    let width = frame.width as usize;
    let height = frame.height as usize;
    let SearchMask { mut mask, stride } = prepared.unwrap_or_else(|| prepare(frame));
    // A repeated margin usually means rows of controls. Keep the
    // horizontal readings there, even when each has an adjacent icon.
    let mut left = lines.iter().map(|l| l.rect.x).collect::<Vec<_>>();
    let mut right = lines.iter().map(|l| l.rect.right()).collect::<Vec<_>>();
    left.sort_unstable();
    right.sort_unstable();
    let aligned = |xs: &[u32], x: u32| {
        let start = xs.partition_point(|&v| v < x.saturating_sub(2));
        xs.get(start + 2).is_some_and(|&v| v <= x + 2)
    };
    // Ordinary horizontal text already read well needs no more work.
    for l in lines {
        let Some(r) = l.rect.intersection(frame.bounds()) else {
            continue;
        };
        if l.confidence < 0.985
            || l.weakest < 0.8
            || r.width < 2 * r.height
            || (!aligned(&left, r.x)
                && !aligned(&right, r.right())
                && continues(&mask, stride, r, frame))
        {
            continue;
        }
        let x = r.x.saturating_sub(1) as usize;
        let end = r.right() as usize;
        for y in r.y..=r.bottom() {
            let row = y as usize * stride + 1;
            for i in x / 16..end.div_ceil(16) {
                let left = x.saturating_sub(i * 16);
                let right = (end - i * 16).min(16);
                mask[row + i] &= !(((1u32 << right) - (1u32 << left)) as u16);
            }
        }
    }
    let mut results = Vec::new();
    // Fail soft on photographic noise. Bound total runs as well as the
    // per-contour stack, since one contour can span a whole texture.
    let mut budget = 1 << 19;
    let mut stack = Vec::new();
    let mut points = Vec::new();
    for seed in stride..stride * height {
        while mask[seed] != 0 {
            let (mut x0, mut x1, mut y1, mut ink) = (width, 0, 0, 0);
            let y0 = seed / stride;
            points.clear();
            stack.push((seed, 1u16 << mask[seed].trailing_zeros()));
            while let Some((k, wanted)) = stack.pop() {
                let word = mask[k];
                let hit = word & wanted;
                if hit == 0 {
                    continue;
                }
                if budget == 0 || stack.len() > 65536 {
                    return results;
                }
                budget -= 1;
                // Expand a hit to the complete contiguous run in this word.
                // Revisit any other runs touched by the parent afterwards.
                let bit = hit.trailing_zeros();
                let start = bit + 1 - (u32::from(word) << (31 - bit)).leading_ones();
                let end = bit + (word >> bit).trailing_ones();
                let run = ((1u32 << end) - (1u32 << start)) as u16;
                mask[k] &= !run;
                let x = (k % stride - 1) * 16 + 1;
                let y = k / stride;
                x0 = x0.min(x + start as usize);
                x1 = x1.max(x + end as usize - 1);
                y1 = y1.max(y);
                ink += (end - start) as usize;
                if points.len() < 65536 {
                    points.push(Point((x + start as usize) as f32, y as f32));
                    points.push(Point((x + end as usize - 1) as f32, y as f32));
                }
                let mut visit = |j: usize, m: u16| {
                    if mask[j] & m != 0 {
                        stack.push((j, m));
                    }
                };
                visit(k, wanted);
                for j in [k - stride, k, k + stride] {
                    if j != k {
                        visit(j, run | run << 1 | run >> 1);
                    }
                    if start == 0 {
                        visit(j - 1, 1 << 15);
                    }
                    if end == 16 {
                        visit(j + 1, 1);
                    }
                }
            }
            let w = x1 - x0;
            let h = y1 - y0;
            if w == 0 || h == 0 || w.max(h) < 5 || ink * 10 < 17 * (w + h) || points.len() >= 65536
            {
                continue;
            }
            if w.max(h) > 96
                && w.min(h) > 32
                && ink * 3 < w * h
                && ((w.max(h) <= 2048 && separate(frame, &points, ink, &mut mask, stride, false))
                    || ((w.min(h) > 144 || w.max(h) > 256)
                        && separate(frame, &points, ink, &mut mask, stride, true)))
            {
                continue;
            }
            if w.max(h) > 2048 {
                continue;
            }
            let bounds = Rect::new(x0 as u32, y0 as u32, w as u32, h as u32);
            results.push(Contour {
                bounds,
                points: std::mem::take(&mut points),
                ink,
            });
            if results.len() >= 4096 {
                return results;
            }
        }
    }
    results
}

// Pack 16 foreground decisions into one word in increasing x order.
fn neutral_row(src: &[u8], white: bool, bits: &mut [u16]) {
    let (chunks, tail) = src.as_chunks::<64>();
    for (dst, block) in bits.iter_mut().zip(chunks) {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use std::arch::aarch64::*;
            // SAFETY: Each block contains exactly 16 interleaved RGBA pixels.
            // Every lane is valid. The weights cover one bit per pixel.
            *dst = unsafe {
                let v = vld4q_u8(block.as_ptr());
                let level = if white {
                    vminq_u8(v.0, vminq_u8(v.1, v.2))
                } else {
                    vmvnq_u8(vmaxq_u8(v.0, vmaxq_u8(v.1, v.2)))
                };
                let picks = vcgeq_u8(vminq_u8(v.3, level), vdupq_n_u8(180));
                let weights =
                    vld1q_u8([1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
                let b = vandq_u8(picks, weights);
                u16::from_le_bytes([vaddv_u8(vget_low_u8(b)), vaddv_u8(vget_high_u8(b))])
            };
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        {
            *dst = neutral_bits(block, white);
        }
    }
    if !tail.is_empty() {
        bits[src.len() / 64] = neutral_bits(tail, white);
    }
}

fn neutral_bits(src: &[u8], white: bool) -> u16 {
    let mut bits = 0;
    for (i, p) in src.as_chunks::<4>().0.iter().enumerate() {
        let v = if white {
            p[0].min(p[1]).min(p[2])
        } else {
            255 - p[0].max(p[1]).max(p[2])
        };
        bits |= u16::from(v.min(p[3]) >= 180) << i;
    }
    bits
}

// Compare each 2x2 neighborhood. One horizontal and two vertical
// transitions suffice to detect a mixed neighborhood. The extra word
// on each row supplies the last right-hand pixel across word boundaries.
pub(super) fn neutral(frame: Frame<'_>, white: bool) -> SearchMask {
    let width = frame.width as usize;
    let height = frame.height as usize;
    let words = (width - 1).div_ceil(16);
    let stride = words + 2;
    let mut mask = vec![0u16; stride * (height + 1)];
    let mut prev = vec![0u16; words + 1];
    let mut next = vec![0u16; words + 1];
    for y in 0..height {
        let start = y * frame.stride;
        neutral_row(&frame.pixels[start..start + 4 * width], white, &mut next);
        if y > 0 {
            let begin = y * stride + 1;
            for i in 0..words {
                let h = next[i] ^ ((next[i] >> 1) | (next[i + 1] << 15));
                let v = next[i] ^ prev[i];
                let neighbor = (v >> 1) | ((next[i + 1] ^ prev[i + 1]) << 15);
                mask[begin + i] = h | v | neighbor;
            }
            let tail = (width - 1) % 16;
            if tail != 0 {
                mask[begin + words - 1] &= (1 << tail) - 1;
            }
        }
        std::mem::swap(&mut prev, &mut next);
    }
    SearchMask { mask, stride }
}
