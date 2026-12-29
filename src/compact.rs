//! Lossless page layout and line-by-line recognition on streamed pixels.
//! Layout reads the same pixels as ordinary OCR, with full page context.
//! Discard unrelated pixel data before expanding line crops for recognition.

use crate::{
    Compute, Engine, Frame, Line, Options, Profile, Rect,
    engine::MAX_LINES,
    incremental,
    layout::{self, Surface},
};
use std::time::Instant;

type Pixel = [u8; 4];
const BLOCK: usize = 32;
const BAND: usize = 64;

// The top byte encodes the representation. A solid opaque block fits in
// one word. Other blocks address bytes in a band of at most 64 rows.
// 65535 pixels * 4 channels * 64 rows fits in a 24-bit offset.
#[derive(Clone, Copy)]
struct Block(u32);
const SOLID: u8 = 255;
const RGB: u8 = 3;
const RGBA: u8 = 4;
const FILL: u8 = 1;
const DELTA: u8 = 2;

impl Block {
    fn pack(src: &[Pixel], data: &mut Vec<u8>) -> Self {
        let start = data.len();
        let kind = if src.iter().all(|&p| p == src[0]) {
            if src[0][3] == 255 {
                return Self(u32::from_le_bytes(src[0]));
            }
            data.extend_from_slice(&src[0]);
            FILL
        } else if src.iter().all(|p| p[3] == 255) {
            Self::opaque(src, data)
        } else {
            data.extend_from_slice(src.as_flattened());
            RGBA
        };
        Self::at(kind, start)
    }
    // Nearby RGB channels tend to move together. Store G, R-G and B-G
    // with an exact number of bits for each field. Gradients, grayscale
    // text and photos use one representation without quantization.
    fn opaque(src: &[Pixel], data: &mut Vec<u8>) -> u8 {
        let color = |[r, g, b, _]: Pixel| {
            [
                i16::from(g),
                i16::from(r) - i16::from(g),
                i16::from(b) - i16::from(g),
            ]
        };
        let mut low = color(src[0]);
        let mut high = low;
        for &p in &src[1..] {
            let c = color(p);
            for i in 0..3 {
                low[i] = low[i].min(c[i]);
                high[i] = high[i].max(c[i]);
            }
        }
        let [g, r, b] =
            std::array::from_fn(|i| 16 - (high[i] - low[i]).unsigned_abs().leading_zeros());
        let bits = g + r + b;
        let size = 5 + (bits as usize * src.len()).div_ceil(8);
        let start = data.len();
        if size >= src.len() * 3 {
            data.resize(start + src.len() * 3, 0);
            for (dst, p) in data[start..].as_chunks_mut::<3>().0.iter_mut().zip(src) {
                dst.copy_from_slice(&p[..3]);
            }
            return RGB;
        }
        // Differences are signed. Keeping the low byte of each minimum
        // is exact because reconstruction adds modulo 256.
        data.extend_from_slice(&[
            low[0] as u8,
            low[1] as u8,
            low[2] as u8,
            (g | r << 4) as u8,
            bits as u8,
        ]);
        let mut word = 0u32;
        let mut used = 0;
        for &p in src {
            let [green, red, blue] = color(p);
            let v = (green - low[0]) as u32
                | (((red - low[1]) as u32) << g)
                | (((blue - low[2]) as u32) << (g + r));
            word |= v << used;
            used += bits;
            while used >= 8 {
                data.push(word as u8);
                word >>= 8;
                used -= 8;
            }
        }
        if used > 0 {
            data.push(word as u8);
        }
        DELTA
    }
    fn delta(data: &[u8], x: usize) -> Pixel {
        let g = data[3] & 15;
        let r = data[3] >> 4;
        let bits = data[4];
        let offset = x * bits as usize;
        let raw =
            u32::from_le_bytes(*data[5 + offset / 8..].first_chunk().unwrap()) >> (offset % 8);
        let field = |start: u8, len: u8| ((raw >> start) & ((1 << len) - 1)) as u8;
        let green = data[0] + field(0, g);
        let red = green.wrapping_add(data[1]).wrapping_add(field(g, r));
        let blue = green
            .wrapping_add(data[2])
            .wrapping_add(field(g + r, bits - g - r));
        [red, green, blue, 255]
    }
    fn at(kind: u8, start: usize) -> Self {
        Self((u32::from(kind) << 24) | start as u32)
    }
    fn kind(self) -> u8 {
        (self.0 >> 24) as u8
    }
    fn start(self) -> usize {
        (self.0 & 0x00ff_ffff) as usize
    }
    fn bytes(self, data: &[u8], len: usize) -> usize {
        match self.kind() {
            SOLID => 0,
            FILL => 4,
            DELTA => 5 + (len * data[self.start() + 4] as usize).div_ceil(8),
            channels => len * channels as usize,
        }
    }
    fn pixel(self, data: &[u8], x: usize) -> Pixel {
        match self.kind() {
            SOLID => self.0.to_le_bytes(),
            RGB => {
                let [r, g, b] = *data[self.start() + x * 3..].first_chunk::<3>().unwrap();
                [r, g, b, 255]
            }
            RGBA => *data[self.start() + x * 4..].first_chunk().unwrap(),
            DELTA => Self::delta(&data[self.start()..], x),
            _ => *data[self.start()..].first_chunk().unwrap(),
        }
    }
    fn unpack(self, data: &[u8], x: usize, out: &mut [Pixel]) {
        match self.kind() {
            SOLID | FILL => out.fill(self.pixel(data, 0)),
            RGB => {
                let src = &data[self.start() + x * 3..];
                for (p, &[r, g, b]) in out.iter_mut().zip(src.as_chunks::<3>().0) {
                    *p = [r, g, b, 255];
                }
            }
            DELTA => {
                let src = &data[self.start()..];
                for (i, p) in out.iter_mut().enumerate() {
                    *p = Self::delta(src, x + i);
                }
            }
            _ => {
                let i = self.start() + x * 4;
                let n = out.len() * 4;
                out.as_flattened_mut().copy_from_slice(&data[i..i + n]);
            }
        }
    }
}

/// A streamed RGBA page for the CPU reader. The retained size depends on
/// image content. Photographs need more storage than flat UI backgrounds.
pub struct Image {
    width: u32,
    height: u32,
    stride: usize,
    blocks: Vec<Block>,
    bands: Vec<Box<[u8]>>,
}

// An arbitrary packed field can start up to seven bits into a byte.
// One trailing guard per band keeps a four-byte read valid even at EOF.
fn seal(mut data: Vec<u8>) -> Box<[u8]> {
    data.extend_from_slice(&[0; 3]);
    data.into_boxed_slice()
}

impl Image {
    /// Supply exactly one decoded RGBA8 row per call, in top-down order.
    pub fn from_rows(
        width: u32,
        height: u32,
        mut next: impl FnMut(&mut [u8]) -> Result<(), String>,
    ) -> Result<Self, String> {
        if width == 0
            || height == 0
            || width > 65535
            || height > 65535
            || u64::from(width) * u64::from(height) > 64 * 1024 * 1024
        {
            return Err("Invalid compact page dimensions".into());
        }
        let stride = (width as usize).div_ceil(BLOCK);
        let mut blocks = Vec::with_capacity(stride * height as usize);
        let mut bands = Vec::with_capacity((height as usize).div_ceil(BAND));
        let mut row = vec![0; width as usize * 4];
        for y in (0..height as usize).step_by(BAND) {
            let mut data = Vec::new();
            for _ in y..(y + BAND).min(height as usize) {
                next(&mut row)?;
                for chunk in row.as_chunks::<4>().0.chunks(BLOCK) {
                    blocks.push(Block::pack(chunk, &mut data));
                }
            }
            bands.push(seal(data));
        }
        Ok(Self {
            width,
            height,
            stride,
            blocks,
            bands,
        })
    }

    fn unpack(&self, mut x: usize, y: usize, out: &mut [u8]) {
        let mut dst = out.as_chunks_mut::<4>().0;
        let data = &self.bands[y / BAND];
        while !dst.is_empty() {
            let block = self.blocks[y * self.stride + x / BLOCK];
            let n = dst.len().min(BLOCK - x % BLOCK);
            block.unpack(data, x % BLOCK, &mut dst[..n]);
            x += n;
            dst = &mut dst[n..];
        }
    }

    // Detection can need distant table columns or the edges of a photo.
    // Once regions are known, free all other pixels before CNN inference.
    fn keep_regions(&mut self, regions: &[Rect]) {
        let mut keep = vec![0u32; self.blocks.len().div_ceil(32)];
        for &r in regions {
            let a = r.x as usize / BLOCK;
            let b = (r.right() as usize).div_ceil(BLOCK);
            for y in r.y.saturating_sub(1)..(r.bottom() + 1).min(self.height) {
                let start = y as usize * self.stride;
                for i in start + a..start + b {
                    keep[i / 32] |= 1 << (i % 32);
                }
            }
        }
        let band_len = self.stride * BAND;
        for (index, (band, blocks)) in self
            .bands
            .iter_mut()
            .zip(self.blocks.chunks_mut(band_len))
            .enumerate()
        {
            // The input is packed in block order. The retained prefix
            // never reaches into a later block, even for partial rows.
            let mut end = 0;
            for (i, block) in blocks.iter_mut().enumerate() {
                let id = index * band_len + i;
                if keep[id / 32] & (1 << (id % 32)) == 0 {
                    *block = Block(u32::MAX);
                    continue;
                }
                if block.kind() == SOLID {
                    continue;
                }
                let remaining = self.width as usize - (i % self.stride) * BLOCK;
                let n = block.bytes(band, remaining.min(BLOCK));
                let start = block.start();
                band.copy_within(start..start + n, end);
                *block = Block::at(block.kind(), end);
                end += n;
            }
            let mut data = std::mem::take(band).into_vec();
            data.truncate(end);
            *band = seal(data);
        }
    }

    /// One recognition call per detected line. Use a fixed embedded CPU
    /// engine without routing or angle search. Coordinates remain global.
    pub fn recognize(
        mut self,
        engine: &Engine,
        options: Options,
    ) -> Result<(Vec<Line>, Profile), String> {
        if options.line {
            return Err("Compact OCR requires page layout".into());
        }
        let now = Instant::now();
        let regions = layout::detect(&self)?;
        let area = u64::from(self.width) * u64::from(self.height);
        if regions.len() > MAX_LINES || regions.iter().map(|r| r.area()).sum::<u64>() > area * 4 {
            return Err("Too many overlapping text regions. Read a smaller area.".into());
        }
        self.keep_regions(&regions);
        let mut profile = Profile {
            device: Compute::Cpu,
            detect_us: now.elapsed().as_micros() as u64,
            ..Default::default()
        };
        let mut lines = Vec::with_capacity(regions.len());
        let mut rgba = Vec::new();
        let mut scratch = vec![0.0; crate::cpu::Cpu::PAGE_SCRATCH];
        for r in regions {
            let before = Instant::now();
            // The normalization mask samples one row above and below the ink.
            let top = r.y.saturating_sub(1);
            let end = (r.bottom() + 1).min(self.height);
            let stride = r.width as usize * 4;
            rgba.resize(stride * (end - top) as usize, 0);
            for (dst, y) in rgba.chunks_exact_mut(stride).zip(top..end) {
                self.unpack(r.x as usize, y as usize, dst);
            }
            let frame = Frame::new(&rgba, r.width, end - top, stride)?;
            let local = Rect::new(0, r.y - top, r.width, r.height);
            profile.prepare_us += before.elapsed().as_micros() as u64;
            let (mut recognized, p) = engine.compact_region(frame, local, options, &mut scratch)?;
            for l in &mut recognized {
                l.translate(r.x, top);
            }
            lines.append(&mut recognized);
            profile.device = p.device;
            profile.candidates += p.candidates;
            profile.prepare_us += p.prepare_us;
            profile.predict_us += p.predict_us;
            profile.decode_us += p.decode_us;
            profile.expert_regions[0] += p.expert_regions[0];
            profile.batches += p.batches;
            profile.windows += p.windows;
            if profile.windows > 2 * MAX_LINES {
                return Err("Too many recognition windows. Read a smaller area.".into());
            }
        }
        if !options.literal {
            layout::resolve_cells(&mut lines);
        }
        incremental::sort_lines(&mut lines);
        profile.rejected = profile.candidates.saturating_sub(lines.len());
        profile.total_us = now.elapsed().as_micros() as u64;
        Ok((lines, profile))
    }
}
impl Surface for &Image {
    fn width(self) -> u32 {
        self.width
    }
    fn height(self) -> u32 {
        self.height
    }
    fn pixel(self, x: u32, y: u32) -> Pixel {
        self.blocks[y as usize * self.stride + x as usize / BLOCK]
            .pixel(&self.bands[y as usize / BAND], x as usize % BLOCK)
    }
    fn pair<'a>(&'a self, y: u32, scratch: &'a mut [Vec<u8>; 2]) -> (&'a [u8], &'a [u8]) {
        if y == 1 {
            for buf in scratch.iter_mut() {
                buf.resize(self.width as usize * 4, 0);
            }
            self.unpack(0, 0, &mut scratch[0]);
        } else {
            scratch.swap(0, 1);
        }
        self.unpack(0, y as usize, &mut scratch[1]);
        (&scratch[0], &scratch[1])
    }
}
