use crate::{Frame, Rect, preprocess::sample_axis};

pub(super) struct Canvas {
    pub side: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    src: Rect,
}

impl Canvas {
    pub fn fit(frame: Frame<'_>, side: usize) -> Self {
        let (sw, sh) = (frame.width as usize, frame.height as usize);
        let den = sw.max(sh);
        let scale = |len: usize| ((len * side + den / 2) / den).max(1);
        let (w, h) = (scale(sw), scale(sh));
        Self {
            side,
            x: (side - w) / 2,
            y: (side - h) / 2,
            w,
            h,
            src: frame.bounds(),
        }
    }

    pub fn project(&self, x0: f32, y0: f32, x1: f32, y1: f32) -> Option<Rect> {
        let px = |x: f32| {
            ((x - self.x as f32) * self.src.width as f32 / self.w as f32)
                .clamp(0., self.src.width as f32)
        };
        let py = |y: f32| {
            ((y - self.y as f32) * self.src.height as f32 / self.h as f32)
                .clamp(0., self.src.height as f32)
        };
        let (x, y) = (px(x0).floor() as u32, py(y0).floor() as u32);
        let (r, b) = (px(x1).ceil() as u32, py(y1).ceil() as u32);
        (r > x && b > y).then(|| Rect::new(x, y, r - x, b - y))
    }

    // A single digit can be narrower than one cell. Look for weak, joint
    // support from the two text maps inside the glyph's central band.
    pub fn response(&self, r: Rect, maps: &[f32]) -> f32 {
        let n = self.side / 4;
        let span = |offset: usize, scale: f32, midpoint: f32, length: f32| {
            let center = (offset as f32 + midpoint * scale - 2.) / 4.;
            let half = (length * scale / 8.).max(0.5);
            let start = (center - half).ceil() as usize;
            let end = ((center + half).floor() as usize + 1).min(n);
            start..end
        };
        let xs = span(
            self.x,
            self.w as f32 / self.src.width as f32,
            r.x as f32 + r.width as f32 / 2.,
            r.width as f32,
        );
        let ys = span(
            self.y,
            self.h as f32 / self.src.height as f32,
            r.y as f32 + r.height as f32 / 2.,
            r.height as f32 * 0.6,
        );
        let mut peak = 0f32;
        for y in ys {
            for x in xs.clone() {
                let i = y * n + x;
                let (core, full) = (maps[i], maps[n * n + i]);
                if core > -7. && full > -7. {
                    let p = 1. / ((1. + (-core).exp()) * (1. + (-full).exp()));
                    peak = peak.max(p);
                }
            }
        }
        peak
    }

    // Center-sampled bilinear interpolation of BT.601 luma. Composite
    // unassociated alpha against paper before interpolation, including
    // subframe borders where no trailing bytes are available.
    pub fn render(&self, frame: Frame<'_>, dst: &mut [f32]) {
        let horizontal = sample_axis(frame.width as usize, self.w);
        let vertical = sample_axis(frame.height as usize, self.h);
        let mut prev = vec![0.0; self.w];
        let mut next = vec![0.0; self.w];
        let mut previous = (usize::MAX, usize::MAX);
        let mut source = vec![0.0; frame.width as usize];
        let mut row = |y: usize, out: &mut [f32]| {
            let rgba = &frame.pixels[y * frame.stride..][..frame.width as usize * 4];
            let (px, _) = rgba.as_chunks::<4>();
            if px.len() == self.w {
                for (v, &p) in out.iter_mut().zip(px) {
                    *v = gray(p);
                }
            } else if px.len() > self.w * 3 {
                // Very wide sources need only the two contributing pixels.
                for (&(a, b, weight), v) in horizontal.iter().zip(out) {
                    let left = gray(px[a]);
                    *v = (gray(px[b]) - left).mul_add(weight, left);
                }
            } else {
                // Convert each source pixel once before interpolation.
                for (v, &p) in source.iter_mut().zip(px) {
                    *v = gray(p);
                }
                for (&(a, b, weight), v) in horizontal.iter().zip(out) {
                    let left = source[a];
                    *v = (source[b] - left).mul_add(weight, left);
                }
            }
        };
        dst[..self.y * self.side].fill(1.);
        dst[(self.y + self.h) * self.side..].fill(1.);
        for (dy, (top, bottom, t)) in vertical.into_iter().enumerate() {
            if top == previous.1 {
                std::mem::swap(&mut prev, &mut next);
                row(bottom, &mut next);
            } else if top != previous.0 {
                row(top, &mut prev);
                row(bottom, &mut next);
            }
            previous = (top, bottom);
            let out = &mut dst[(self.y + dy) * self.side..][..self.side];
            out[..self.x].fill(1.);
            out[self.x + self.w..].fill(1.);
            for ((p, q), value) in prev.iter().zip(&next).zip(&mut out[self.x..]) {
                *value = (q - p).mul_add(t, *p);
            }
        }
    }
}

#[inline]
fn gray([r, g, b, a]: [u8; 4]) -> f32 {
    let light = 299 * r as u32 + 587 * g as u32 + 114 * b as u32;
    1.0 - ((255000 - light) * a as u32) as f32 * (1.0 / (255000.0 * 255.0))
}
