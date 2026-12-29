use super::geometry::Axis;
use crate::{Frame, Rect};

fn pixel(frame: Frame<'_>, x: u32, y: u32) -> [u8; 4] {
    let i = y as usize * frame.stride + x as usize * 4;
    frame.pixels[i..i + 4].try_into().unwrap()
}

// Retain the dominant polarity only. This suppresses distracting
// texture on the opposite side of the background color.
fn signal(a: [u8; 4], b: [u8; 4], bright: bool) -> u8 {
    let (a, b) = if bright { (a, b) } else { (b, a) };
    a[0].saturating_sub(b[0])
        .max(a[1].saturating_sub(b[1]))
        .max(a[2].saturating_sub(b[2]))
        .min(a[3].max(b[3]))
        .max(a[3].saturating_sub(b[3]))
}

fn chroma(p: [u8; 4]) -> u8 {
    p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2])
}

#[derive(Clone, Copy)]
pub(super) struct Ink {
    background: [u8; 4],
    noise: u8,
    bright: bool,
    neutral: bool,
    overlay: bool,
    pub peak: u8,
}

impl Ink {
    // Background texture can otherwise fill the margin of a deskewed crop.
    // Sample along both edges and use a robust channel-wise estimate.
    pub fn new(frame: Frame<'_>, axis: Axis) -> Option<Self> {
        let get = |u: f32, v: f32| {
            let p = axis.center + axis.unit.times(u) + axis.unit.normal().times(v);
            pixel(
                frame,
                (p.0 as u32).min(frame.width - 1),
                (p.1 as u32).min(frame.height - 1),
            )
        };
        let mut border = [[0u8; 4]; 64];
        for (i, p) in border.iter_mut().enumerate() {
            let u = ((i / 2) as f32 - 15.5) / 32. * axis.width;
            let v = if i % 2 == 0 { -1.0 } else { 1.0 };
            *p = get(u, v * (axis.height * 0.5 + 2.0));
        }
        let background = std::array::from_fn(|i| *border.map(|p| p[i]).select_nth_unstable(32).1);
        let mut inside = [[0u8; 4]; 192];
        for (i, d) in inside.iter_mut().enumerate() {
            let u = ((i / 6) as f32 - 15.5) / 32. * axis.width;
            let v = ((i % 6) as f32 - 2.5) / 6. * axis.height;
            *d = get(u, v);
        }
        let level = |bright| {
            *inside
                .map(|p| signal(p, background, bright))
                .select_nth_unstable(186)
                .1
        };
        let (light, dark) = (level(true), level(false));
        let bright = light > dark;
        let peak = light.max(dark);
        if peak < 36 {
            return None;
        }
        let noise = *border
            .map(|p| signal(p, background, bright))
            .select_nth_unstable(62)
            .1;
        // A saturated stroke crossing an otherwise neutral label should
        // not survive as a letter. Require support for both colors.
        let neutral = (0.10..0.99).contains(&axis.unit.1.abs())
            && noise >= peak / 2
            && border.iter().any(|&p| chroma(p) > 64)
            && inside
                .iter()
                .filter(|&&p| chroma(p) < 24 && signal(p, background, bright) > peak / 3 * 2)
                .nth(5)
                .is_some();
        let noise =
            noise
                .saturating_add(2)
                .min(peak / 3)
                .max(if noise < 3 { 0 } else { peak / 10 });
        Some(Self {
            background,
            noise,
            peak,
            bright,
            neutral,
            overlay: false,
        })
    }

    pub fn plain(self) -> Option<Self> {
        self.neutral.then_some(Self {
            neutral: false,
            ..self
        })
    }

    pub fn matches(&self, other: &Self) -> bool {
        self.bright == other.bright
            && self.peak.abs_diff(other.peak) <= 32
            && self
                .background
                .iter()
                .zip(other.background)
                .all(|(&a, b)| a.abs_diff(b) <= 24)
    }

    // Keep soft antialiasing around the hard foreground threshold of
    // 180. After subtraction this threshold is half the nominal peak.
    pub fn overlay(bright: bool) -> Self {
        Self {
            background: [0; 4],
            noise: 0,
            bright,
            neutral: false,
            overlay: true,
            peak: 144,
        }
    }
    pub fn level(&self, p: [u8; 4]) -> u8 {
        if self.overlay {
            let v = if self.bright {
                p[0].min(p[1]).min(p[2])
            } else {
                255 - p[0].max(p[1]).max(p[2])
            };
            return v.min(p[3]).saturating_sub(108);
        }
        let raw = signal(p, self.background, self.bright).saturating_sub(self.noise);
        if self.neutral {
            raw.saturating_sub(chroma(p).saturating_mul(2))
        } else {
            raw
        }
    }

    pub fn tile(&self, frame: Frame<'_>, r: Rect) -> Vec<u8> {
        if r.is_empty() {
            return Vec::new();
        }
        let mut data = vec![0; r.area() as usize];
        let width = r.width as usize;
        for (y, dst) in (r.y..r.bottom()).zip(data.chunks_exact_mut(width)) {
            let start = y as usize * frame.stride + r.x as usize * 4;
            let src = &frame.pixels[start..start + width * 4];
            for (out, &p) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                *out = self.level(p);
            }
        }
        data
    }
}
