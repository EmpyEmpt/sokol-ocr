//! Connected components of the color transitions in the screenshot.
//! A mask bit marks a pixel corner where a 2×2 neighborhood changes abruptly.
//! A box enclosing these corners is already in pixel boundary coordinates.

use super::{Bounds, Surface};

const CONTRAST: u8 = 26;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Component {
    pub bounds: Bounds,
    pub ink: u32,
    pub runs: u32,
    parent: usize,
}

#[derive(Clone, Copy)]
struct Run {
    left: u32,
    right: u32,
    id: usize,
}

fn root(blobs: &mut [Component], mut i: usize) -> usize {
    while i != blobs[i].parent {
        let p = blobs[i].parent;
        blobs[i].parent = blobs[p].parent;
        i = blobs[i].parent;
    }
    i
}

fn insert(
    blobs: &mut Vec<Component>,
    prev: &mut &[Run],
    row: &mut Vec<Run>,
    y: u32,
    left: u32,
    right: u32,
) {
    // Join contours that meet horizontally, vertically or on a diagonal.
    while let Some(p) = prev.first() {
        if p.right + 1 >= left {
            break;
        }
        *prev = &prev[1..];
    }
    let id = if let Some(first) = prev.first().filter(|p| p.left <= right + 1) {
        let id = root(blobs, first.id);
        for p in &prev[1..] {
            if p.left > right + 1 {
                break;
            }
            let other = root(blobs, p.id);
            if other != id {
                let b = blobs[other];
                blobs[other].parent = id;
                blobs[id].bounds.extend(b.bounds);
                blobs[id].ink += b.ink;
                blobs[id].runs += b.runs;
            }
        }
        let b = &mut blobs[id];
        b.bounds.left = b.bounds.left.min(left);
        b.bounds.right = b.bounds.right.max(right);
        b.bounds.bottom = y;
        b.ink += right + 1 - left;
        b.runs += 1;
        id
    } else {
        let id = blobs.len();
        blobs.push(Component {
            bounds: Bounds {
                left,
                top: y,
                right,
                bottom: y,
            },
            ink: right + 1 - left,
            runs: 1,
            parent: id,
        });
        id
    };
    row.push(Run { left, right, id });
}

// Surface texture can join entire lines via unrelated background edges.
// A 4x4 grid samples local color differences within each tile. Flat fills
// match exactly at enough locations to avoid computing an order statistic.
// The low quantile tolerates a minority of edges from the text itself.
fn noise(frame: impl Surface, x: u32, y: u32) -> u8 {
    let mut samples = [0u8; 16];
    let mut flat = 0;
    let mut rough = 0;
    for (i, d) in samples.iter_mut().enumerate() {
        let x = x + ((i % 4) * 16) as u32;
        let y = y + ((i / 4) * 16) as u32;
        let a = super::pixel(frame, x, y);
        let b = super::pixel(frame, x + 4, y);
        let c = super::pixel(frame, x, y + 4);
        *d = super::distance(a, b)
            .max(super::distance(a, c))
            .max(super::distance(b, c));
        let p = super::pixel(frame, x + 3, y + 3);
        let q = super::pixel(frame, x + 4, y + 4);
        rough += usize::from(super::distance(p, q) >= 10);
        if *d <= 3 {
            flat += 1;
            if flat >= 3 {
                return CONTRAST;
            }
        }
    }
    if rough < 4 {
        return CONTRAST;
    }
    let level = *samples.select_nth_unstable(6).1;
    level.saturating_mul(3).clamp(CONTRAST, 96)
}

// A dither or a noisy image may contain many isolated corners of
// moderate contrast. Sample across a wide band to distinguish a common
// background pattern from individual text strokes. Offset the sample
// positions so a regular pattern does not disappear between probes.
fn speckle(frame: impl Surface, x: u32, y: u32) -> u8 {
    let mut hot = 0;
    for j in 0..8 {
        for i in 0..16 {
            let xx = x + i * 63;
            let yy = y + j * 7 + (i % 4);
            let a = frame.pixel(xx, yy);
            let b = frame.pixel(xx + 1, yy);
            let d = super::distance(a, b);
            if !(26..=64).contains(&d) {
                continue;
            }
            let c = frame.pixel(xx, yy + 1);
            let e = frame.pixel(xx + 1, yy + 1);
            if super::distance(c, e) <= 10 && super::distance(a, c).min(super::distance(b, e)) <= 10
            {
                hot += 1;
                if hot >= 7 {
                    return 64;
                }
            }
        }
    }
    CONTRAST
}

const CHUNK: usize = 8;

/// One row of packed 2×2 color transitions, shared with the orientation
/// detector. Scan consecutive row pairs from top to bottom. A 128-pixel
/// strip unchanged across three rows can reuse its previous output.
pub(crate) struct EdgeMask {
    width: usize,
    mask: Vec<u16>,
    same: Vec<bool>,
    contrast: u8,
}

impl EdgeMask {
    pub(crate) fn new(width: usize) -> Self {
        assert!(width >= 2);
        let n = (width - 1).div_ceil(16);
        Self {
            width,
            mask: vec![0; n],
            same: vec![false; n.div_ceil(CHUNK)],
            contrast: CONTRAST,
        }
    }

    pub(crate) fn scan(&mut self, upper: &[u8], lower: &[u8], contrast: u8) -> &[u16] {
        if self.contrast != contrast {
            self.same.fill(false);
            self.contrast = contrast;
        }
        self.update(upper, lower, |_| contrast)
    }

    fn update(&mut self, upper: &[u8], lower: &[u8], contrast: impl Fn(usize) -> u8) -> &[u16] {
        assert_eq!(upper.len(), self.width * 4);
        assert_eq!(lower.len(), upper.len());
        // Include the first neighbor in the comparison to keep the
        // horizontal transition across the boundary exact.
        for (i, out) in self.mask.chunks_mut(CHUNK).enumerate() {
            let from = i * CHUNK * 16 * 4;
            let to = (from + (CHUNK * 16 + 1) * 4).min(upper.len());
            let up = &upper[from..to];
            let down = &lower[from..to];
            let flat = up == down;
            if !flat || !self.same[i] {
                scan(up, down, out, |j| contrast(i * CHUNK + j));
            }
            self.same[i] = flat;
        }
        &self.mask
    }
}

pub(super) fn components(frame: impl Surface) -> Result<Vec<Component>, String> {
    let width = frame.width() as usize;
    let mut blobs = Vec::new();
    let mut prev = Vec::new();
    let mut row = Vec::new();
    let mut edges = EdgeMask::new(width);
    let mut levels = vec![CONTRAST; edges.mask.len()];
    let mut scratch = [Vec::new(), Vec::new()];
    for y in 1..frame.height() {
        let (upper, lower) = frame.pair(y, &mut scratch);
        if (y - 1).is_multiple_of(64) && frame.width() >= 64 && frame.height() >= 64 {
            edges.same.fill(false);
            let top = (y - 1).min(frame.height() - 64);
            let mut floor = CONTRAST;
            for (i, tile) in levels.chunks_mut(4).enumerate() {
                let x = (i as u32 * 64).min(frame.width() - 64);
                if i % 16 == 0 && frame.width() >= 1024 {
                    floor = speckle(frame, x.min(frame.width() - 1024), top);
                }
                tile.fill(noise(frame, x, top).max(floor));
            }
        }
        let mask = edges.update(upper, lower, |i| levels[i]);
        let mut above = prev.as_slice();
        row.clear();
        let mut open = 0;
        for (i, &word) in mask.iter().enumerate() {
            if word == 0 && open == 0 {
                continue;
            }
            let x = 1 + (i * 16) as u32;
            let mut bits = u32::from(word);
            if open != 0 && bits & 1 == 0 {
                insert(&mut blobs, &mut above, &mut row, y, open, x - 1);
                open = 0;
            }
            while bits != 0 {
                let first = bits.trailing_zeros();
                let end = first + (bits >> first).trailing_ones();
                if open == 0 {
                    open = x + first;
                }
                if end < 16 {
                    insert(&mut blobs, &mut above, &mut row, y, open, x + end - 1);
                    open = 0;
                }
                bits &= u32::MAX << end;
            }
        }
        if open != 0 {
            insert(&mut blobs, &mut above, &mut row, y, open, frame.width() - 1);
        }
        // Check once per row. A final row can add at most width / 2 runs.
        if blobs.len() > (1 << 18) {
            return Err(super::TOO_COMPLEX.into());
        }
        std::mem::swap(&mut prev, &mut row);
    }

    let mut i = 0;
    blobs.retain(|b| {
        let keep = b.parent == i && b.bounds.width() > 0 && b.bounds.height() > 0;
        i += 1;
        keep
    });
    Ok(blobs)
}

fn scan(upper: &[u8], lower: &[u8], out: &mut [u16], contrast: impl Fn(usize) -> u8) {
    assert!(upper.len() >= 8 && upper.len().is_multiple_of(4) && upper.len() == lower.len());
    let width = upper.len() / 4;
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    let first = 0;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let first = {
        let first = (width - 1) / 16;
        // SAFETY: Each row has width RGBA pixels and the vector loop reads
        // pixel zero followed by 'first' complete groups of 16 pixels.
        unsafe {
            neon(upper, lower, &mut out[..first], &contrast);
        }
        first
    };
    for (i, word) in out.iter_mut().enumerate().skip(first) {
        let threshold = contrast(i);
        let start = i * 16 + 1;
        let mut bits = 0;
        for x in start..(start + 16).min(width) {
            let a = x * 4 + 3;
            if upper[a - 4].max(lower[a - 4]).max(upper[a]).max(lower[a]) < threshold {
                continue;
            }
            for c in 0..4 {
                let j = x * 4 + c;
                let lo = upper[j - 4].min(lower[j - 4]).min(upper[j]).min(lower[j]);
                let hi = upper[j - 4].max(lower[j - 4]).max(upper[j]).max(lower[j]);
                if hi - lo >= threshold {
                    bits |= 1 << (x - start);
                    break;
                }
            }
        }
        *word = bits;
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn neon(upper: &[u8], lower: &[u8], out: &mut [u16], contrast: impl Fn(usize) -> u8) {
    use std::arch::aarch64::*;
    unsafe {
        // Keep vertical min/max in RGBA order and slide each by one
        // pixel to form a two-dimensional range, including isoluminant ink.
        let u = vreinterpretq_u8_u32(vdupq_n_u32(u32::from_ne_bytes(
            upper[..4].try_into().unwrap(),
        )));
        let d = vreinterpretq_u8_u32(vdupq_n_u32(u32::from_ne_bytes(
            lower[..4].try_into().unwrap(),
        )));
        let mut lo = vminq_u8(u, d);
        let mut hi = vmaxq_u8(u, d);
        let weights = vld1q_u8([1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
        let alpha = vld1q_u8([3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15].as_ptr());
        let mut offset = 4;
        for (i, word) in out.iter_mut().enumerate() {
            let mut range = || {
                let u = vld1q_u8(upper.as_ptr().add(offset));
                let d = vld1q_u8(lower.as_ptr().add(offset));
                offset += 16;
                let next_lo = vminq_u8(u, d);
                let next_hi = vmaxq_u8(u, d);
                let min = vminq_u8(next_lo, vextq_u8::<12>(lo, next_lo));
                let max = vmaxq_u8(next_hi, vextq_u8::<12>(hi, next_hi));
                lo = next_lo;
                hi = next_hi;
                // Cap RGB contrast at the highest visible alpha in this
                // neighborhood. This preserves alpha-only letter edges and
                // suppresses arbitrary RGB under transparent pixels.
                vminq_u8(vsubq_u8(max, min), vqtbl1q_u8(max, alpha))
            };
            let a = vpmaxq_u8(range(), range());
            let b = vpmaxq_u8(range(), range());
            let flags = vcgeq_u8(vpmaxq_u8(a, b), vdupq_n_u8(contrast(i)));
            let x = vandq_u8(flags, weights);
            let x = vpaddq_u8(x, x);
            let x = vpaddq_u8(x, x);
            let x = vpaddq_u8(x, x);
            *word = vgetq_lane_u16::<0>(vreinterpretq_u16_u8(x));
        }
    }
}
