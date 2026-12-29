//! Shared visual features for training and inference. Work on one word mask.

pub const FEATURES: usize = 14 * 12 + 12 * 24 + 8;

#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub x: usize,
    pub end: usize,
    pub top: usize,
    pub bottom: usize,
}

pub struct WordMask<'a> {
    pub spans: Vec<Span>,
    pub top: usize,
    pub height: usize,
    stride: usize,
    data: &'a [u8],
    scale: f32,
}

impl<'a> WordMask<'a> {
    pub fn new(data: &'a [u8], stride: usize, peak: u8) -> Option<Self> {
        if peak < 24 || stride < 3 || !data.len().is_multiple_of(stride) {
            return None;
        }
        let h = data.len() / stride;
        let level = (peak as usize * 42 / 100) as u8;
        let mut spans: Vec<Span> = Vec::with_capacity(12);
        let mut top = h;
        let mut bottom = 0;
        for x in 0..stride {
            let Some(y0) = (0..h).find(|&y| data[y * stride + x] >= level) else {
                continue;
            };
            let y1 = (y0..h).rfind(|&y| data[y * stride + x] >= level)? + 1;
            top = top.min(y0);
            bottom = bottom.max(y1);
            if let Some(last) = spans.last_mut()
                && last.end == x
            {
                last.end += 1;
                last.top = last.top.min(y0);
                last.bottom = last.bottom.max(y1);
            } else {
                spans.push(Span {
                    x,
                    end: x + 1,
                    top: y0,
                    bottom: y1,
                });
            }
        }
        if spans.len() < 2 || bottom < top + 7 {
            return None;
        }
        Some(Self {
            spans,
            top,
            height: bottom - top,
            stride,
            data,
            scale: 255.0 / peak as f32,
        })
    }

    /// The second raster sees the original vertical position and the adjacent
    /// baseline. A tight raster alone cannot distinguish a digit from its index.
    pub fn features(&self, i: usize) -> Option<[u8; FEATURES]> {
        let span = self.spans[i];
        let h = span.bottom - span.top;
        let w = span.end - span.x;
        if i == 0 || (h == 1 && w == 1) || h * 100 > self.height * 86 || w > self.height {
            return None;
        }
        let mut out = [0u8; FEATURES];
        let r = self.height as f32;
        let middle = 0.5 * (span.x + span.end) as f32;
        self.raster::<12, 14>(
            &mut out[..168],
            span.x as f32,
            span.top as f32,
            w as f32,
            h as f32,
        );
        self.raster::<24, 12>(
            &mut out[168..456],
            middle - 1.25 * r,
            self.top as f32,
            2.0 * r,
            r,
        );
        let left = self.spans[i - 1];
        let geometry = [
            w,
            h,
            span.top - self.top,
            span.bottom - self.top,
            left.end - left.x,
            left.top - self.top,
            left.bottom - self.top,
            span.x - left.end,
        ];
        for (dst, length) in out[456..].iter_mut().zip(geometry) {
            *dst = (length as f32 * 255.0 / r + 0.5) as u8;
        }
        Some(out)
    }

    fn raster<const W: usize, const H: usize>(
        &self,
        out: &mut [u8],
        x: f32,
        y: f32,
        w: f32,
        h: f32,
    ) {
        let max_x = (self.stride - 1) as isize;
        let axis: [_; W] = std::array::from_fn(|j| {
            let u = x + (j as f32 + 0.5) * w / W as f32 - 0.5;
            let a = u.floor() as isize;
            (a, u - a as f32)
        });
        let rows = self.data.len() / self.stride;
        for (i, dst) in out.as_chunks_mut::<W>().0.iter_mut().enumerate() {
            let v = (y + (i as f32 + 0.5) * h / H as f32 - 0.5).clamp(0.0, (rows - 1) as f32);
            let b = v as usize;
            let t = v - b as f32;
            let sample = |j: isize| {
                if j < 0 || j > max_x {
                    return 0.0;
                }
                let u = self.data[b * self.stride + j as usize] as f32;
                let v = self.data[(b + 1).min(rows - 1) * self.stride + j as usize] as f32;
                u + (v - u) * t
            };
            for (p, &(j, s)) in dst.iter_mut().zip(&axis) {
                let a = sample(j);
                *p = ((a + (sample(j + 1) - a) * s) * self.scale + 0.5) as u8;
            }
        }
    }
}
