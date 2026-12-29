//! Compare two observations of the same label in the current frame.
//! Work in source pixels until the final correlation so the new box has
//! a direct mapping to the image and does not inherit the donor's scale.
use crate::{Frame, Rect, preprocess};

pub(super) struct Mask {
    pixels: Vec<u8>,
    stride: usize,
    threshold: u8,
    pub bounds: Rect,
}

impl Mask {
    pub fn from(frame: Frame<'_>, rect: Rect, budget: &mut u64) -> Option<Self> {
        if rect.is_empty()
            || rect.area() > *budget
            || rect.intersection(frame.bounds()) != Some(rect)
        {
            return None;
        }
        *budget -= rect.area();
        let pixels = preprocess::make_mask(frame, rect);
        let stride = rect.width as usize;
        let threshold = (preprocess::ink_level(&pixels) / 4).max(4);
        let bounds = preprocess::trim(&pixels, stride, threshold)?;
        Some(Self {
            pixels,
            stride,
            threshold,
            bounds,
        })
    }

    fn ink(&self, x: u32, y: u32) -> bool {
        self.pixels[y as usize * self.stride + x as usize] >= self.threshold
    }

    fn column(&self, x: u32) -> bool {
        (self.bounds.y..self.bounds.bottom()).any(|y| self.ink(x, y))
    }

    fn slice(&self, x: u32, right: u32) -> Option<Rect> {
        let mut y0 = self.bounds.bottom();
        let mut y1 = 0;
        for y in self.bounds.y..self.bounds.bottom() {
            if (x..right).any(|i| self.ink(i, y)) {
                y0 = y0.min(y);
                y1 = y + 1;
            }
        }
        (y1 > y0).then(|| Rect::new(x, y0, right - x, y1 - y0))
    }

    // A minus sign has a single centered stroke about as wide as a
    // plus. Its length on the original screen distinguishes it from a
    // hyphen even when antialiasing joins the next digit after resampling.
    pub(super) fn minus(&self) -> Option<Rect> {
        let b = self.bounds;
        let h = b.height;
        let end =
            (b.x..b.right()).find(|&x| self.slice(x, x + 1).is_none_or(|r| r.height * 2 > h))?;
        let r = self.slice(b.x, end)?;
        (h >= 8
            && 3 * r.width >= 2 * h
            && r.width <= h
            && r.width >= 3 * r.height
            && (r.y * 2 + r.height).abs_diff(b.y * 2 + h) * 2 <= h)
            .then_some(r)
    }

    // A disconnected pictogram can be misread as several high-confidence
    // characters. Ordinary digits have no complete blank row through them.
    pub(super) fn graphic(&self, r: Rect) -> bool {
        if r.width * 3 < 2 * r.height {
            return false;
        }
        let rows = (r.y..r.bottom())
            .filter(|&y| !(r.x..r.right()).any(|x| self.ink(x, y)))
            .count();
        let cols = (r.x..r.right()).filter(|&x| !self.column(x)).count();
        rows.min(cols) > 0
    }

    // A hollow, almost square control can look like a single letter.
    // Require long edges on all four sides and an empty center.
    pub(super) fn outline(&self, r: Rect) -> bool {
        if r.width < 8 || r.width.abs_diff(r.height) * 6 > r.height {
            return false;
        }
        let w = r.width / 4;
        let h = r.height / 4;
        let xs = r.x + w..r.right() - w;
        let ys = r.y + h..r.bottom() - h;
        if ys.clone().any(|y| xs.clone().any(|x| self.ink(x, y))) {
            return false;
        }
        let top = |y| (r.x..r.right()).filter(|&x| self.ink(x, y)).count() * 2 >= r.width as usize;
        let side =
            |x| (r.y..r.bottom()).filter(|&y| self.ink(x, y)).count() * 2 >= r.height as usize;
        (r.y..ys.start).any(top)
            && (ys.end..r.bottom()).any(top)
            && (r.x..xs.start).any(side)
            && (xs.end..r.right()).any(side)
    }

    pub(super) fn detached(&self) -> Option<(Rect, Rect)> {
        let r = self.bounds;
        let mut start = r.x;
        let end = r.right().min(r.x + 5 * r.height / 2);
        for x in r.x..end {
            if !self.column(x) {
                continue;
            }
            if (x - start) * 3 >= r.height {
                let symbol = self.slice(r.x, start)?;
                let body = self.slice(x, r.right())?;
                if (x - start) * 2 < body.height
                    || symbol.height * 5 < body.height * 3
                    || symbol.height > body.height * 2
                    || symbol.width * 2 > symbol.height * 3
                {
                    return None;
                }
                return Some((symbol, body));
            }
            start = x + 1;
        }
        None
    }

    // Only the leftmost detached piece is a potential icon. The remaining
    // pixels must match the complete reference label on this screen.
    pub fn suffix(&self, allow_uncertain: bool, weak_single: bool, donor: &Self) -> Option<u32> {
        let (symbol, body) = self.detached()?;
        if !(allow_uncertain || self.graphic(symbol) || weak_single && self.outline(symbol)) {
            return None;
        }
        let a = body.width as u64 * donor.bounds.height as u64;
        let b = body.height as u64 * donor.bounds.width as u64;
        if a.min(b) * 5 < a.max(b) * 4 {
            return None;
        }
        (self.correlation(body, donor, donor.bounds) >= 0.70).then_some(body.x)
    }

    fn render(&self, rect: Rect, width: usize, height: usize) -> Vec<f32> {
        let xs = preprocess::sample_axis(rect.width as usize, width);
        let ys = preprocess::sample_axis(rect.height as usize, height);
        let mut out = Vec::with_capacity(width * height);
        let origin = rect.y as usize * self.stride + rect.x as usize;
        for &(top, bottom, t) in &ys {
            let at = |x: usize| {
                let a = self.pixels[origin + top * self.stride + x] as f32;
                let b = self.pixels[origin + bottom * self.stride + x] as f32;
                a + t * (b - a)
            };
            for &(left, right, u) in &xs {
                let v = at(left);
                out.push(v + u * (at(right) - v));
            }
        }
        out
    }

    pub fn correlation(&self, a: Rect, donor: &Self, b: Rect) -> f32 {
        let width = ((a.width + b.width) as usize / 2).clamp(32, 256);
        let left = self.render(a, width, 24);
        let right = donor.render(b, width, 24);
        let center = |p: &[f32]| p.iter().sum::<f32>() / p.len() as f32;
        let (ma, mb) = (center(&left), center(&right));
        let (mut aa, mut ab, mut bb) = (0., 0., 0.);
        for (u, v) in left.iter().zip(right.iter()) {
            let x = u - ma;
            let y = v - mb;
            aa += x * x;
            bb += y * y;
            ab += x * y;
        }
        ab / (aa * bb).sqrt().max(1.0)
    }
}

impl Mask {
    // When CTC has already identified the surrounding word, use the image
    // valleys near the expected letter boundaries to compare its shapes.
    // Avoid re-running the recognizer or keeping full-frame logits alive.
    fn cuts(&self, count: usize) -> Option<Vec<u32>> {
        let r = self.bounds;
        let width = r.width as usize;
        if count < 2 || width < 2 * count || r.height < 6 || width > count * r.height as usize * 2 {
            return None;
        }
        let profile = (r.x..r.right())
            .map(|x| (r.y..r.bottom()).filter(|&y| self.ink(x, y)).count())
            .collect::<Vec<_>>();
        let mut cuts = Vec::with_capacity(count + 1);
        cuts.push(r.x);
        let half = (width * 7 / (count * 16)).max(1);
        for i in 1..count {
            let at = (i * width + count / 2) / count;
            let left = at.saturating_sub(half).max(1);
            let right = (at + half).min(width - 1);
            let cut = (left..=right)
                .min_by_key(|&x| (profile[x] + profile[x - 1]) * half + x.abs_diff(at))?;
            cuts.push(r.x + cut as u32);
        }
        cuts.push(r.right());
        Some(cuts)
    }

    fn component(&self, interval: &[u32]) -> Option<Rect> {
        let mut range = (interval[0]..interval[1]).filter(|&x| self.column(x));
        let x = range.next()?;
        let right = range.next_back().unwrap_or(x) + 1;
        let r = self.slice(x, right)?;
        (r.height >= 3 && !r.is_empty()).then_some(r)
    }

    fn match_letter(&self, a: Rect, donor: &Self, b: Rect) -> f32 {
        let av = self.render(a, 16, 20);
        let bv = donor.render(b, 16, 20);
        let mut aa = 0.;
        let mut bb = 0.;
        let mut ab = 0.;
        for (&x, y) in av.iter().zip(bv) {
            aa += x * x;
            bb += y * y;
            ab += x * y;
        }
        let ratio = (a.width as f32 * b.height as f32) / (b.width as f32 * a.height as f32);
        ab / (aa * bb).sqrt().max(1.) - 0.16 * ratio.ln().abs()
    }

    pub fn compatible(&self, donor: &Self, letters: usize, site: usize) -> Option<bool> {
        let a = self.cuts(letters)?;
        let b = donor.cuts(letters)?;
        let mut similarities = Vec::with_capacity(letters - 1);
        for (i, (left, right)) in a.windows(2).zip(b.windows(2)).enumerate() {
            let x = self.component(left)?;
            let y = donor.component(right)?;
            let score = self.match_letter(x, donor, y);
            if i == site {
                if score < 0.6 {
                    return Some(false);
                }
            } else {
                similarities.push(score);
            }
        }
        let mid = similarities.len() / 2;
        Some(*similarities.select_nth_unstable_by(mid, f32::total_cmp).1 >= 0.80)
    }
}
