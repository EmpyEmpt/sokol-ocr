//! Pixel coordinates are relative to the upper-left corner of the requested image.
//! Right and bottom edges are exclusive, just like slice ranges.

use serde::Serialize;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug, Serialize)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Rect {
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
    pub const fn right(self) -> u32 {
        self.x.saturating_add(self.width)
    }
    pub const fn bottom(self) -> u32 {
        self.y.saturating_add(self.height)
    }
    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }
    pub const fn area(self) -> u64 {
        self.width as u64 * self.height as u64
    }
    pub fn intersection(self, other: Self) -> Option<Self> {
        let x = self.x.max(other.x);
        let y = self.y.max(other.y);
        let w = self.right().min(other.right()).saturating_sub(x);
        let h = self.bottom().min(other.bottom()).saturating_sub(y);
        (w != 0 && h != 0).then_some(Self::new(x, y, w, h))
    }
    pub fn translated(self, x: u32, y: u32) -> Self {
        Self {
            x: self.x.saturating_add(x),
            y: self.y.saturating_add(y),
            ..self
        }
    }
}

/// A borrowed, strided RGBA8 view. Subframes keep the parent row stride.
/// No bytes past the visible end of the last row need to exist.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct Frame<'a> {
    pub pixels: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub stride: usize,
    pub(crate) ink_pixels: u8,
}

impl std::fmt::Debug for Frame<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Frame")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("stride", &self.stride)
            .finish_non_exhaustive()
    }
}

impl<'a> Frame<'a> {
    pub fn new(pixels: &'a [u8], width: u32, height: u32, stride: usize) -> Result<Self, String> {
        let view = Self {
            pixels,
            width,
            height,
            stride,
            ink_pixels: 24,
        };
        view.validate()?;
        Ok(view)
    }
    pub fn validate(self) -> Result<(), String> {
        if self.width == 0
            || self.height == 0
            || self.width > 65535
            || self.height > 65535
            || u64::from(self.width) * u64::from(self.height) > 64 * 1024 * 1024
        {
            return Err("Invalid frame dimensions (limit 64 Mi pixels and 65535 per axis)".into());
        }
        let row = self.width as usize * 4;
        if self.stride < row
            || self.stride > isize::MAX as usize
            || self
                .stride
                .checked_mul(self.height as usize - 1)
                .and_then(|n| n.checked_add(row))
                .is_none_or(|n| n > self.pixels.len())
        {
            return Err("Invalid RGBA stride or truncated pixel buffer".into());
        }
        Ok(())
    }
    pub fn bounds(self) -> Rect {
        Rect::new(0, 0, self.width, self.height)
    }
    /// Return a view only if the entire requested rectangle is available.
    pub fn crop(self, rect: Rect) -> Option<Self> {
        self.validate().ok()?;
        if rect.is_empty() || rect.right() > self.width || rect.bottom() > self.height {
            return None;
        }
        let start = (rect.y as usize * self.stride) + rect.x as usize * 4;
        let size = (rect.height as usize - 1) * self.stride + rect.width as usize * 4;
        Some(Self {
            pixels: self.pixels.get(start..start + size)?,
            width: rect.width,
            height: rect.height,
            stride: self.stride,
            ink_pixels: self.ink_pixels,
        })
    }
}

/// A rectangle covers the word's projected horizontal span and the ink height
/// of the line. Confidence is a relative model score, not a calibrated probability.
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct Word {
    pub text: String,
    pub rect: Rect,
    pub confidence: f32,
}

#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct Line {
    pub text: String,
    pub rect: Rect,
    pub confidence: f32,
    pub weakest: f32,
    pub words: Vec<Word>,
}

impl Line {
    pub fn translate(&mut self, x: u32, y: u32) {
        self.rect = self.rect.translated(x, y);
        for word in &mut self.words {
            word.rect = word.rect.translated(x, y);
        }
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Options {
    /// Preserve the model's spelling, including mixed scripts.
    pub literal: bool,
    /// The caller already supplied one horizontal text line.
    pub line: bool,
}
