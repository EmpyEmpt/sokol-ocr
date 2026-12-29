//! Rectify just one label. Retain a map for each rectified row so that the
//! decoder's word boundaries can be projected into source pixel coordinates.
use super::Strip;
use super::geometry::{Axis, Point, union};
use crate::{Frame, Line, Rect, preprocess};

pub(super) enum Projection {
    Rotated { origin: Point, step: Point },
    Stacked(Vec<(Rect, Rect)>),
    Curved(Vec<(Point, Point)>),
}
pub(super) struct Patch {
    pub strip: Strip,
    pub map: Projection,
}

impl Projection {
    fn rect(&self, r: Rect, clip: Rect) -> Rect {
        match self {
            Self::Curved(cols) => super::curve::restore(cols, r, clip),
            Self::Rotated { origin, step } => {
                let center = Point::center(r);
                let u = *step;
                let v = step.normal();
                let c = *origin + u.times(center.0) + v.times(center.1);
                let ex = 0.5 * (u.0.abs() * r.width as f32 + v.0.abs() * r.height as f32);
                let ey = 0.5 * (u.1.abs() * r.width as f32 + v.1.abs() * r.height as f32);
                let x = (c.0 - ex).floor() as u32;
                let y = (c.1 - ey).floor() as u32;
                Rect::new(
                    x,
                    y,
                    ((c.0 + ex).ceil() as u32).saturating_sub(x),
                    ((c.1 + ey).ceil() as u32).saturating_sub(y),
                )
                .intersection(clip)
                .unwrap_or(clip)
            }
            Self::Stacked(tiles) => tiles
                .iter()
                .filter(|(dst, _)| {
                    dst.x + dst.width / 2 >= r.x && dst.x + dst.width / 2 < r.right()
                })
                .map(|&(_, src)| src)
                .reduce(union)
                .or_else(|| {
                    // A decoder may emit a word interval narrower than a
                    // single glyph. Use the closest tile instead of the row.
                    tiles
                        .iter()
                        .min_by_key(|(dst, _)| (dst.x + dst.width / 2).abs_diff(r.x + r.width / 2))
                        .map(|&(_, src)| src)
                })
                .and_then(|rect| rect.intersection(clip))
                .unwrap_or(clip),
        }
    }

    pub fn restore(&self, line: &mut Line, y: u32, clip: Rect) {
        line.rect.y = y;
        line.rect = self.rect(line.rect, clip);
        for word in &mut line.words {
            word.rect.y = y;
            word.rect = self.rect(word.rect, line.rect);
        }
    }
}

pub(super) fn prepare(data: Vec<u8>, w: u32, h: u32, map: Projection) -> Option<Patch> {
    let pixels = preprocess::normalize_mask(&data, Rect::new(0, 0, w, h))?;
    if pixels.width > 1024 {
        return None;
    }
    // Labels leave many distinct strokes across their length. Reject
    // isolated rules, whitespace and icon columns before inference.
    let mut runs = 0;
    let mut mass = 0;
    for row in pixels.data.chunks_exact(pixels.width) {
        let mut before = false;
        for &p in row {
            let on = p > -0.40;
            runs += usize::from(on && !before);
            mass += usize::from(on);
            before = on;
        }
    }
    if runs * 4 < pixels.ink_width * 3 || mass < pixels.ink_width * 3 {
        return None;
    }
    Some(Patch {
        strip: Strip {
            pixels,
            #[cfg(target_os = "macos")]
            mask: data,
            #[cfg(target_os = "macos")]
            width: w,
            #[cfg(target_os = "macos")]
            heading: match map {
                Projection::Stacked(_) => super::Heading::Assembled,
                Projection::Rotated { .. } | Projection::Curved(_) => super::Heading::Single,
            },
        },
        map,
    })
}

pub(super) fn sample(frame: Frame<'_>, point: Point) -> [u8; 4] {
    let x = (point.0 - 0.5).clamp(0., frame.width as f32 - 1.);
    let y = (point.1 - 0.5).clamp(0., frame.height as f32 - 1.);
    let i = x as usize;
    let j = y as usize;
    let a = j * frame.stride + i * 4;
    let b = if i + 1 < frame.width as usize { 4 } else { 0 };
    let c = if j + 1 < frame.height as usize {
        frame.stride
    } else {
        0
    };
    let tx = x - i as f32;
    let ty = y - j as f32;
    let pixel =
        |offset: usize| -> [u8; 4] { frame.pixels[a + offset..a + offset + 4].try_into().unwrap() };
    let [tl, tr, bl, br] = [0, b, c, b + c].map(pixel);
    std::array::from_fn(|k| {
        let top = tl[k] as f32 * (1. - tx) + tr[k] as f32 * tx;
        let bottom = bl[k] as f32 * (1. - tx) + br[k] as f32 * tx;
        (top * (1. - ty) + bottom * ty + 0.5) as u8
    })
}

// Exact horizontal and quarter-turn samples land on pixel centers.
// Read source rows contiguously, rotating the one-byte ink mask only.
// Keep the clamped interpolator at the image boundary.
fn aligned(
    frame: Frame<'_>,
    origin: Point,
    step: Point,
    w: u32,
    h: u32,
    ink: &super::ink::Ink,
) -> Option<Vec<u8>> {
    let vertical = match step {
        Point(1., 0.) => false,
        Point(0., 1.) => true,
        _ => return None,
    };
    let x = if vertical {
        origin.0 - h as f32
    } else {
        origin.0
    };
    let y = origin.1;
    if x < 0. || y < 0. || x.fract() != 0. || y.fract() != 0. {
        return None;
    }
    let (width, height) = if vertical { (h, w) } else { (w, h) };
    let r = Rect::new(x as u32, y as u32, width, height);
    if r.right() > frame.width || r.bottom() > frame.height {
        return None;
    }
    let mask = ink.tile(frame, r);
    if !vertical {
        return Some(mask);
    }
    let mut turned = vec![0; mask.len()];
    for (i, row) in mask.chunks_exact(h as usize).enumerate() {
        for (dst, &v) in turned.chunks_exact_mut(w as usize).zip(row.iter().rev()) {
            dst[i] = v;
        }
    }
    Some(turned)
}

pub(super) fn rotated(
    frame: Frame<'_>,
    axis: Axis,
    both: bool,
    ink: &super::ink::Ink,
) -> [Option<Patch>; 2] {
    let scale = if axis.unit.0 * axis.unit.1 != 0. && axis.height < 20. {
        2.
    } else {
        1.
    };
    let step = axis.unit.times(1.0 / scale);
    let w = ((axis.width + 4.) * scale).ceil() as u32;
    let h = ((axis.height + 4.) * scale).ceil() as u32;
    let origin = axis.center - step.times(w as f32 * 0.5) - step.normal().times(h as f32 * 0.5);
    let mut data = aligned(frame, origin, step, w, h, ink).unwrap_or_else(|| {
        let mut data = Vec::with_capacity((w * h) as usize);
        for j in 0..h {
            let row = origin + step.normal().times(j as f32 + 0.5);
            for i in 0..w {
                let k = ink.level(sample(frame, row + step.times(i as f32 + 0.5)));
                data.push(k);
            }
        }
        data
    });
    // A stack of separated controls is easily mistaken for a rotated
    // word. Long stretches of empty columns are only allowed for a
    // possible translation of upright glyphs, handled independently.
    let mut gap = 0;
    for x in 0..w as usize {
        if data[x..]
            .iter()
            .step_by(w as usize)
            .any(|&v| v > ink.peak / 6)
        {
            gap = 0;
        } else {
            gap += 1;
        }
        if gap * 5 > h * 4 {
            return [None, None];
        }
    }
    let forward = if both {
        prepare(data.clone(), w, h, Projection::Rotated { origin, step })
    } else {
        None
    };
    if both && forward.is_none() {
        return [None, None];
    }
    data.reverse();
    let reverse = prepare(
        data,
        w,
        h,
        Projection::Rotated {
            origin: axis.center.times(2.) - origin,
            step: step.times(-1.),
        },
    );
    [forward, reverse]
}
