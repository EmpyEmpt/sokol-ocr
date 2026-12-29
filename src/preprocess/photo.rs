//! Recover a contrastive foreground when the fill beneath a label varies.
//! Compare the tails of the color distributions inside and outside the line.
use super::{Pixel, Rect};
use crate::layout::Surface;

#[derive(Clone, Copy)]
pub(crate) struct Ink {
    channel: usize,
    invert: u8,
    floor: u8,
    pub(crate) range: u8,
}

impl Ink {
    #[inline]
    pub(crate) fn signal(self, p: Pixel) -> u8 {
        (p[self.channel] ^ self.invert)
            .saturating_sub(self.floor)
            .min(p[3])
    }
}

// Quantize here only. Pixel values in the final mask retain their full
// precision, including the antialiased edge through tinted glass.
fn tail(hist: &[u16; 64], count: u16, light: bool) -> u8 {
    // Ignore the outer 2.5% so a glint or an accent crossing the crop
    // does not set the contrast of every glyph.
    let mut skip = count / 40;
    for j in 0..64 {
        let i = if light { 63 - j } else { j };
        if hist[i] > skip {
            return (63 - j) as u8 * 4 + 3;
        }
        skip -= hist[i];
    }
    0
}

pub(crate) fn estimate(frame: impl Surface, b: Rect) -> Option<Ink> {
    // Sample at most 192 border and 559 interior pixels per line.
    let mut outside = [[0u16; 64]; 3];
    let mut inside = [[0u16; 64]; 3];
    let mut n = 0;
    let mut k = 0;
    for y in [b.y.saturating_sub(1), b.bottom().min(frame.height() - 1)] {
        for x in (b.x..b.right()).step_by(b.width.div_ceil(96) as usize) {
            let p = frame.pixel(x, y);
            if p[3] < 250 {
                return None;
            }
            for i in 0..3 {
                outside[i][(p[i] >> 2) as usize] += 1;
            }
            n += 1;
        }
    }
    for y in (b.y..b.bottom()).step_by(b.height.div_ceil(13) as usize) {
        for x in (b.x..b.right()).step_by(b.width.div_ceil(43) as usize) {
            let p = frame.pixel(x, y);
            if p[3] < 250 {
                return None;
            }
            for i in 0..3 {
                inside[i][(p[i] >> 2) as usize] += 1;
            }
            k += 1;
        }
    }
    let mut ink = Ink {
        channel: 0,
        invert: 0,
        floor: 0,
        range: 0,
    };
    for channel in 0..3 {
        for light in [true, false] {
            let base = tail(&outside[channel], n, light);
            let peak = tail(&inside[channel], k, light);
            let span = peak.saturating_sub(base);
            if span - span / 20 > ink.range {
                // Leave a small guard for background variations not present in the sample.
                let floor = base + span / 20;
                ink = Ink {
                    channel,
                    invert: if light { 0 } else { 255 },
                    floor,
                    range: peak - floor,
                };
            }
        }
    }
    Some(ink)
}

// The immediate border can be the antialiased edge of a tight UI crop.
// Require a change in the surface itself one row farther out.
pub(crate) fn uneven(frame: impl Surface, b: Rect) -> bool {
    for y in [
        b.y.saturating_sub(2),
        (b.bottom() + 1).min(frame.height() - 1),
    ] {
        let start = frame.pixel(b.x, y);
        for x in (b.x + 1..b.right()).step_by(b.width.div_ceil(24) as usize) {
            if super::contrast(start, frame.pixel(x, y)) > 6 {
                return true;
            }
        }
    }
    false
}
