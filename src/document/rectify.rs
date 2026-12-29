use super::projection;
#[path = "lighting.rs"]
mod lighting;
#[path = "sheet.rs"]
mod sheet;
use crate::{Frame, Rect};
use std::iter::zip;

#[derive(Clone, Copy)]
struct Mapping {
    offset: f32,
    scale: f32,
}

impl Mapping {
    fn at(self, y: f32) -> f32 {
        self.offset + self.scale * y
    }
}

pub(super) struct Page {
    sheet: Option<sheet::Sheet>,
    pixels: Vec<u8>,
    field: Vec<Mapping>,
    height: u32,
    source_height: u32,
    scale: u32,
}

impl Page {
    pub(super) fn make(frame: Frame<'_>) -> Option<Self> {
        if let Some(sheet) = sheet::Sheet::find(frame) {
            let height = sheet.height;
            return Some(Self {
                pixels: sheet.pixels(frame),
                sheet: Some(sheet),
                height,
                field: Vec::new(),
                source_height: frame.height,
                scale: 1,
            });
        }
        let mut w = frame.width as usize;
        let mut h = frame.height as usize;
        let mut normalized = lighting::faded(frame);
        let mut scale = 1;
        if let Some(data) = &normalized
            && w * h <= 1024 * 1024
            && w.max(h) < 32768
        {
            normalized = Some(lighting::expand(data, w, h));
            w *= 2;
            h *= 2;
            scale = 2;
        }
        let frame = match &normalized {
            Some(data) => Frame::new(data, w as u32, h as u32, w * 4).ok()?,
            None => frame,
        };
        let Some(curve) = projection::estimate(frame) else {
            return normalized.map(|pixels| Self {
                sheet: None,
                pixels,
                field: vec![
                    Mapping {
                        offset: 0.,
                        scale: 1.
                    };
                    w
                ],
                height: h as u32,
                source_height: h as u32,
                scale,
            });
        };
        let mut field = Vec::with_capacity(w);
        let mut top = 0.0f32;
        let mut bottom = h as f32;
        for x in 0..w {
            let (offset, scale) = curve.at(x as f32 + 0.5);
            if !(0.68..1.32).contains(&scale) {
                return None;
            }
            top = top.min(-offset / scale);
            bottom = bottom.max((h as f32 - offset) / scale);
            field.push(Mapping { offset, scale });
        }
        top = top.floor();
        let height = (bottom.ceil() - top) as u32;
        if height > 65535 || height > frame.height * 2 || w * height as usize > 16 * 1024 * 1024 {
            return None;
        }
        for m in &mut field {
            m.offset += m.scale * top;
        }
        // Inverse mapping is affine in y for every x. The expanded canvas
        // contains the full input, and only vertical interpolation is needed.
        let mut pixels = vec![255; 4 * w * height as usize];
        for (y, line) in pixels.chunks_exact_mut(w * 4).enumerate() {
            for (x, (dst, m)) in zip(line.as_chunks_mut::<4>().0, &field).enumerate() {
                let v = m.at(y as f32 + 0.5) - 0.5;
                if v < -0.5 || v >= h as f32 - 0.5 {
                    continue;
                }
                let a = v as usize;
                let b = (a + 1).min(h - 1);
                let p = a * frame.stride + x * 4;
                let q = b * frame.stride + x * 4;
                let t = ((v - a as f32) * 256.) as u16;
                for (i, pixel) in dst.iter_mut().enumerate() {
                    let u = u16::from(frame.pixels[p + i]);
                    let v = u16::from(frame.pixels[q + i]);
                    *pixel = ((u * (256 - t) + v * t + 128) >> 8) as u8;
                }
            }
        }
        Some(Self {
            sheet: None,
            pixels,
            height,
            field,
            source_height: frame.height,
            scale,
        })
    }

    pub(super) fn view(&self) -> Result<Frame<'_>, String> {
        if let Some(s) = &self.sheet {
            return Frame::new(&self.pixels, s.width, s.height, s.width as usize * 4);
        }
        Frame::new(
            &self.pixels,
            self.field.len() as u32,
            self.height,
            self.field.len() * 4,
        )
    }

    pub(super) fn original(&self, r: Rect) -> Rect {
        if let Some(s) = &self.sheet {
            return s.original(r);
        }
        let Some(r) = r.intersection(Rect::new(0, 0, self.field.len() as u32, self.height)) else {
            return Rect::default();
        };
        let mut top = self.source_height as f32;
        let mut bottom = 0f32;
        for m in &self.field[r.x as usize..r.right() as usize] {
            top = top.min(m.at(r.y as f32));
            bottom = bottom.max(m.at(r.bottom() as f32));
        }
        let y = (top.floor() as u32).min(self.source_height - 1);
        let height = (bottom.ceil() as u32)
            .min(self.source_height)
            .saturating_sub(y)
            .max(1);
        let k = self.scale;
        Rect::new(
            r.x / k,
            y / k,
            r.right().div_ceil(k) - r.x / k,
            (y + height).div_ceil(k) - y / k,
        )
    }
}
