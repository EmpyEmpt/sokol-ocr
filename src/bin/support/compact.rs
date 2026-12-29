//! Stream horizontal text from a non-interlaced PNG without a full-frame RGBA buffer.
use super::{MAX_ENCODED, MAX_PIXELS, Result};
use png::{BitDepth, ColorType};
use sokol_ocr::{Engine, Line, Options, Profile};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::time::Instant;

type Reader = png::Reader<BufReader<File>>;

pub(super) struct Source {
    reader: Reader,
    width: u32,
    height: u32,
    channels: usize,
    samples: Vec<u8>,
}

impl Source {
    fn open(path: &Path) -> Result<Self> {
        if path == Path::new("-") {
            return Err("compact mode requires a PNG file path".into());
        }
        let meta = path.metadata()?;
        if !meta.is_file() || meta.len() > MAX_ENCODED {
            return Err("compact mode requires a local PNG file up to 256 MiB".into());
        }
        Self::from_file(File::open(path)?, MAX_PIXELS)
    }

    pub(super) fn from_file(file: File, max_pixels: u64) -> Result<Self> {
        let mut decoder = png::Decoder::new(BufReader::new(file));
        decoder.set_ignore_text_chunk(true);
        decoder.set_ignore_iccp_chunk(true);
        decoder.set_transformations(png::Transformations::EXPAND);
        // Reject an excessive advertised row before allocating decoder buffers.
        let header = decoder.read_header_info()?;
        let (width, height) = (header.width, header.height);
        if width == 0
            || height == 0
            || width > 65535
            || height > 65535
            || u64::from(width) * u64::from(height) > max_pixels
        {
            return Err(format!(
                "unsupported {width}x{height} image (limit {} Mi pixels and 65535 per axis)",
                max_pixels / (1024 * 1024)
            )
            .into());
        }
        let reader = decoder.read_info()?;
        if reader.info().interlaced || reader.info().animation_control.is_some() {
            return Err("streaming decode requires a non-interlaced, non-animated PNG".into());
        }
        let (color, depth) = reader.output_color_type();
        let channels = match color {
            ColorType::Grayscale => 1,
            ColorType::GrayscaleAlpha => 2,
            ColorType::Rgb => 3,
            ColorType::Rgba => 4,
            _ => return Err("unexpanded color type in PNG".into()),
        };
        let samples = match depth {
            BitDepth::Sixteen => vec![0; width as usize * channels],
            BitDepth::Eight => Vec::new(),
            _ => return Err("unexpanded bit depth in PNG".into()),
        };
        Ok(Self {
            reader,
            width,
            height,
            channels,
            samples,
        })
    }

    pub(super) fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub(super) fn finish(mut self) -> Result<()> {
        if self.reader.next_row()?.is_some() {
            return Err("unexpected extra rows in PNG".into());
        }
        self.reader.finish()?;
        Ok(())
    }

    pub(super) fn row(&mut self, out: &mut [u8]) -> Result<()> {
        if self.channels == 4 && self.samples.is_empty() {
            self.reader.read_row(out)?.ok_or("truncated PNG")?;
            return Ok(());
        }
        let row = self.reader.next_row()?.ok_or("truncated PNG")?;
        let raw = row.data();
        let src = if self.samples.is_empty() {
            raw
        } else {
            // Match image::DynamicImage::into_rgba8, which rounds 16-bit samples.
            for (dst, p) in self.samples.iter_mut().zip(raw.as_chunks::<2>().0) {
                *dst = ((u32::from(u16::from_be_bytes(*p)) + 128) / 257) as u8;
            }
            &self.samples
        };
        if self.channels == 4 {
            out.copy_from_slice(src);
        } else {
            for (dst, p) in out
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(src.chunks_exact(self.channels))
            {
                *dst = match *p {
                    [r, g, b] => [r, g, b, 255],
                    [l, a] => [l, l, l, a],
                    [l] => [l, l, l, 255],
                    _ => unreachable!(),
                }
            }
        }
        Ok(())
    }
}

pub struct Page {
    pub width: u32,
    pub height: u32,
    pub lines: Vec<Line>,
    pub profile: Profile,
    pub read_us: u64,
}

pub fn read(engine: &Engine, path: &Path, options: Options) -> Result<Page> {
    let start = Instant::now();
    if options.line {
        return Err("compact mode requires whole-page layout".into());
    }
    let mut source = Source::open(path)?;
    let (width, height) = (source.width, source.height);
    let page = sokol_ocr::compact::Image::from_rows(width, height, |row| {
        source.row(row).map_err(|e| e.to_string())
    })?;
    source.finish()?;
    let read_us = start.elapsed().as_micros() as u64;
    let (lines, profile) = page.recognize(engine, options)?;
    Ok(Page {
        width,
        height,
        lines,
        profile,
        read_us,
    })
}
