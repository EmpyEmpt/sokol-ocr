//! Secondary row and gutter projections for tightly set paragraphs.
use crate::{Frame, Rect};

// The caller discards the entire alternate layout beyond this count.
// Retain one overflow entry so no truncated layout can be accepted.
const ROW_LIMIT: usize = 1500;

struct Ink {
    width: usize,
    mask: Vec<u64>,
}

impl Ink {
    fn new(frame: Frame<'_>) -> Option<Self> {
        let width = frame.width as usize;
        let height = frame.height as usize;
        if width < 160 || height < 80 || width * height > 12 * 1024 * 1024 {
            return None;
        }
        let mut hist = [0usize; 256];
        let mut count = 0usize;
        for y in (0..height).step_by(5) {
            let from = y * frame.stride;
            for x in (0..width).step_by(7) {
                hist[frame.pixels[from + x * 4 + 1] as usize] += 1;
                count += 1;
            }
        }
        let percentile = |p: usize| {
            let mut n = count * p / 100;
            for (i, &v) in hist.iter().enumerate() {
                if n < v {
                    return i;
                }
                n -= v;
            }
            255usize
        };
        let paper = percentile(50);
        let dark = paper < 128;
        let ink = if dark { percentile(99) } else { percentile(1) };
        let contrast = paper.abs_diff(ink);
        if contrast < 40 {
            return None;
        }
        let level = (contrast / 3).clamp(28, 85) as u8;
        let flip = if dark { 0 } else { 255 };
        let threshold = (paper as u8 ^ flip) + level;
        let words = width.div_ceil(64);
        let mut mask = Vec::with_capacity(words * height);
        for y in 0..height {
            let start = y * frame.stride;
            let source = &frame.pixels[start..start + width * 4];
            for group in source.chunks(64 * 4) {
                mask.push(pack(group, flip, threshold));
            }
        }
        Some(Self { width: words, mask })
    }
    // The first and last words can contain pixels from a different column.
    // Mask those pixels before counting transitions or accumulating ink.
    fn row(&self, r: Rect, y: u32) -> impl Iterator<Item = u64> + '_ {
        let start = y as usize * self.width;
        let first = r.x as usize / 64;
        let last = (r.right() as usize - 1) / 64;
        let left = u64::MAX << (r.x % 64);
        let right = u64::MAX >> (63 - (r.right() - 1) % 64);
        self.mask[start + first..=start + last]
            .iter()
            .enumerate()
            .map(move |(i, &word)| {
                let word = if i == 0 { word & left } else { word };
                if i == last - first {
                    word & right
                } else {
                    word
                }
            })
    }

    fn rows(&self, r: Rect) -> Vec<u32> {
        (r.y..r.bottom())
            .map(|y| self.row(r, y).map(u64::count_ones).sum())
            .collect()
    }
    fn columns(&self, r: Rect) -> Vec<u32> {
        let mut out = vec![0; r.width as usize];
        let offset = r.x as usize % 64;
        for y in r.y..r.bottom() {
            for (i, mut bits) in self.row(r, y).enumerate() {
                while bits != 0 {
                    out[64 * i + bits.trailing_zeros() as usize - offset] += 1;
                    bits &= bits - 1;
                }
            }
        }
        out
    }

    fn candidate(&self, r: Rect, lines: &mut Vec<Rect>) {
        if r.width < 2 * r.height || r.height < 5 || r.height > 120 {
            return;
        }
        let mut strokes = 0;
        let mut ink = 0;
        let mut top = r.bottom();
        let mut bottom = r.y;
        for y in r.y..r.bottom() {
            let mut last = 0;
            let mut density = 0;
            for bits in self.row(r, y) {
                density += bits.count_ones();
                strokes += (bits & !((bits << 1) | last)).count_ones();
                last = bits >> 63;
            }
            if density > 0 {
                top = top.min(y);
                bottom = y + 1;
            }
            ink += density;
        }
        let height = bottom.saturating_sub(top);
        let area = r.width * height;
        if height < 5
            || ink * 40 < area
            || ink * 5 > area * 3
            || strokes < 3 * height
            || strokes * 3 < r.width
        {
            return;
        }
        lines.push(Rect::new(r.x, top, r.width, height));
    }

    fn strip(&self, r: Rect, lines: &mut Vec<Rect>) {
        if r.height < 5 || r.height > 120 {
            return;
        }
        let mut profile = vec![0u64; ((r.x % 64 + r.width) as usize).div_ceil(64)];
        for y in r.y..r.bottom() {
            for (v, w) in profile.iter_mut().zip(self.row(r, y)) {
                *v |= w;
            }
        }
        let mut from = r.right();
        let mut end = 0;
        for (i, mut bits) in profile.into_iter().enumerate() {
            while bits != 0 {
                let x = (r.x / 64 + i as u32) * 64 + bits.trailing_zeros();
                bits &= bits - 1;
                if end > from && x > end + r.height * 5 / 4 {
                    self.candidate(Rect::new(from, r.y, end - from, r.height), lines);
                    if lines.len() > ROW_LIMIT {
                        return;
                    }
                    from = r.right();
                }
                from = from.min(x);
                end = x + 1;
            }
        }
        if end > from {
            self.candidate(Rect::new(from, r.y, end - from, r.height), lines);
        }
    }

    fn segment(&self, r: Rect, depth: usize, lines: &mut Vec<Rect>) {
        if depth > 7 || r.width < 24 || r.height < 5 || lines.len() > ROW_LIMIT {
            return;
        }
        let rows = self.rows(r);
        let threshold = (r.width / 280).max(1);
        let mut spans: Vec<(u32, u32)> = Vec::new();
        let mut y = r.y;
        while y < r.bottom() {
            if rows[(y - r.y) as usize] < threshold {
                y += 1;
                continue;
            }
            let top = y;
            while y < r.bottom() && rows[(y - r.y) as usize] >= threshold {
                y += 1;
            }
            if let Some((a, b)) = spans.last_mut()
                && (y - top <= 2 || *b - *a <= 2)
                && top <= *b + 2
            {
                *b = y;
            } else {
                spans.push((top, y));
            }
        }
        let (Some(&(first, _)), Some(&(_, end))) = (spans.first(), spans.last()) else {
            return;
        };
        if end - first >= 50 && r.width >= 180 {
            // Split broad horizontal white space before looking for a vertical
            // gutter. An isolated heading may span all the columns below it.
            if spans.array_windows().any(|&[(_, a), (b, _)]| b - a >= 9) {
                let mut from = first;
                for &[(_, a), (b, _)] in spans.array_windows() {
                    if b - a >= 9 {
                        self.segment(Rect::new(r.x, from, r.width, a - from), depth + 1, lines);
                        from = b;
                    }
                }
                self.segment(Rect::new(r.x, from, r.width, end - from), depth + 1, lines);
                return;
            }
            let cols = self.columns(Rect::new(r.x, first, r.width, end - first));
            let limit = (end - first) / 120;
            let mut x = r.x;
            let mut best = (0, 0);
            let mut filled = 0;
            let total: u32 = cols.iter().sum();
            while x < r.right() {
                if cols[(x - r.x) as usize] > limit {
                    filled += cols[(x - r.x) as usize];
                    x += 1;
                    continue;
                }
                let left = x;
                while x < r.right() && cols[(x - r.x) as usize] <= limit {
                    x += 1;
                }
                if left - r.x >= 65
                    && r.right() - x >= 65
                    && filled * 24 > total
                    && (total - filled) * 24 > total
                    && x - left > best.0
                {
                    best = (x - left, (x + left) / 2);
                }
            }
            if best.0 >= 10.max(r.width / 120) {
                self.segment(
                    Rect::new(r.x, first, best.1 - r.x, end - first),
                    depth + 1,
                    lines,
                );
                self.segment(
                    Rect::new(best.1, first, r.right() - best.1, end - first),
                    depth + 1,
                    lines,
                );
                return;
            }
        }
        for (top, bottom) in spans {
            if lines.len() > ROW_LIMIT {
                break;
            }
            self.strip(Rect::new(r.x, top, r.width, bottom - top), lines);
        }
    }
}

pub(super) fn repair(frame: Frame<'_>, lines: &mut Vec<Rect>) {
    let Some(ink) = Ink::new(frame) else { return };
    let mut rows = Vec::new();
    ink.segment(frame.bounds(), 0, &mut rows);
    let area = frame.bounds().area();
    let long = |r: &&Rect| r.width >= 8 * r.height;
    if rows.len() > ROW_LIMIT
        || rows.iter().filter(long).count() < 5
        || rows.iter().filter(long).map(|r| r.area()).sum::<u64>() * 9 < area
    {
        return;
    }
    let mut heights: Vec<_> = rows.iter().filter(long).map(|r| r.height).collect();
    let n = heights.len();
    let normal = *heights.select_nth_unstable(n / 2).1;
    let mut missing = 0;
    let mut extra = Vec::new();
    let mut keep = vec![true; lines.len()];
    for r in rows {
        if r.height * 3 > normal * 5 {
            continue;
        }
        let stable = lines.iter().any(|&a| {
            a.intersection(r).is_some_and(|p| {
                // A separated accent may sit beyond the dense row band.
                // Keep taller original boxes unless they span two lines.
                (p.width * 10 >= r.width * 9
                    && p.height * 5 >= r.height * 4
                    && a.height * 4 <= r.height * 7)
                    || (p.width * 4 >= a.width * 3
                        && p.height * 4 >= a.height * 3
                        && 3 * a.height < 2 * r.height
                        && a.width >= 4 * a.height)
                    || p.area() * 4 >= 3 * r.area().max(a.area())
            })
        });
        if stable {
            continue;
        }
        if r.width < 4 * r.height {
            continue;
        }
        if r.width >= 8 * r.height {
            missing += r.area()
        }
        for (flag, &a) in keep.iter_mut().zip(lines.iter()) {
            if let Some(p) = a.intersection(r)
                && p.area() * 2 >= a.area().min(r.area())
            {
                *flag = false;
            }
        }
        extra.push(r);
    }
    if missing * 40 < area || extra.len() < 3 {
        return;
    }
    let mut flags = keep.into_iter();
    lines.retain(|_| flags.next() == Some(true));
    lines.extend(extra);
    crate::incremental::sort_reading_order(lines, |r| *r);
    lines.dedup();
}

// One bit per source pixel keeps the transient layout mask small. Bits
// increase from left to right, regardless of the host byte order.
fn pack(bytes: &[u8], flip: u8, threshold: u8) -> u64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if bytes.len() == 256 {
        use std::arch::aarch64::*;
        // SAFETY: vld4q_u8 reads exactly 64 bytes from each full 16-pixel
        // group. vld1q_u8 reads the 16 weights below. No alignment required.
        unsafe {
            let weights =
                vld1q_u8([1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
            let mut result = 0;
            for (i, p) in bytes.as_chunks::<64>().0.iter().enumerate() {
                let channels = vld4q_u8(p.as_ptr());
                let gray = veorq_u8(channels.1, vdupq_n_u8(flip));
                let ink = vcgeq_u8(gray, vdupq_n_u8(threshold));
                let alpha = vcgeq_u8(channels.3, vdupq_n_u8(128));
                let bits = vandq_u8(vandq_u8(ink, alpha), weights);
                let x = vpaddq_u8(bits, bits);
                let x = vpaddq_u8(x, x);
                let x = vpaddq_u8(x, x);
                let lo = vgetq_lane_u8::<0>(x);
                let hi = vgetq_lane_u8::<1>(x);
                result |= u64::from(u16::from_le_bytes([lo, hi])) << (i * 16);
            }
            return result;
        }
    }
    let mut result = 0;
    for (i, px) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let ink = (px[1] ^ flip) >= threshold;
        result |= u64::from(ink & (px[3] >= 128)) << i;
    }
    result
}
