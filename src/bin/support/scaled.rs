//! Opt-in whole-page downsampling. Bound the source before allocating pixels,
//! and return coordinates in the same orientation as an unscaled CLI read.
use super::{MAX_ENCODED, MAX_PIXELS, Result, compact::Source};
use image::RgbaImage;
use sokol_ocr::{Line, Rect};
use std::fs::File;
use std::io::{Read, Seek};
use std::path::Path;

#[cfg(target_os = "macos")]
mod progressive;

// Only this opt-in page reader can exceed the normal frame limit. Every
// oversized source must shrink to at most 64 MiB of RGBA output.
const MAX_SOURCE_PIXELS: u64 = 192 * 1024 * 1024;
const MAX_LARGE_OUTPUT: u64 = 16 * 1024 * 1024;

pub struct Scale {
    pub width: u32,
    pub height: u32,
    w: u32,
    h: u32,
}

impl Scale {
    fn new(width: u32, height: u32, edge: u32) -> Option<Self> {
        let longest = width.max(height);
        if longest <= edge {
            return None;
        }
        // Both source axes have already been checked against 65535.
        let axis = |n: u32| ((n * edge + longest / 2) / longest).max(1);
        Some(Self {
            width,
            height,
            w: axis(width),
            h: axis(height),
        })
    }

    fn rect(&self, rect: Rect) -> Rect {
        // Round outward to cover the source footprint of each nonempty box.
        let axis = |start: u32, end: u32, pixels: u32, original: u32| {
            let from = start.min(pixels) * original / pixels;
            let to = if end > start {
                (end.min(pixels) * original).div_ceil(pixels)
            } else {
                from
            };
            (from, to - from)
        };
        let (x, w) = axis(rect.x, rect.right(), self.w, self.width);
        let (y, h) = axis(rect.y, rect.bottom(), self.h, self.height);
        Rect::new(x, y, w, h)
    }

    pub fn restore(&self, lines: &mut [Line], boxes: &mut [Rect]) {
        for line in lines {
            line.rect = self.rect(line.rect);
            for word in &mut line.words {
                word.rect = self.rect(word.rect);
            }
        }
        for r in boxes {
            *r = self.rect(*r);
        }
    }
}

pub fn load(
    path: &Path,
    edge: u32,
    #[cfg(target_os = "macos")] large_progressive: bool,
    mut storage: Option<&mut super::ImageStorage>,
) -> Result<(super::Loaded, Option<Scale>)> {
    if path == Path::new("-") || !(64..=8192).contains(&edge) {
        return Err("--max-edge requires a file and an edge of 64 to 8192 pixels".into());
    }
    // Avoid blocking on pipes submitted as a stream request.
    if !path.metadata()?.is_file() {
        return Err("--max-edge requires a regular image file".into());
    }
    let mut file = File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() || meta.len() > MAX_ENCODED {
        return Err("--max-edge requires an image file up to 256 MiB".into());
    }
    let mut magic = [0; 8];
    file.read_exact(&mut magic)?;
    file.rewind()?;
    if &magic == b"\x89PNG\r\n\x1a\n"
        && let Some(image) =
            super::screen_png(&mut file, meta.len(), Some(edge), storage.as_deref_mut())?
    {
        return Ok((image, None));
    }
    // Release the previous screen before allocating a large page.
    if let Some(slot) = storage {
        slot.0 = Vec::new();
    }
    if &magic == b"\x89PNG\r\n\x1a\n" {
        let mut source = Source::from_file(file, MAX_SOURCE_PIXELS)?;
        let (width, height) = source.dimensions();
        let scale = Scale::new(width, height, edge);
        let image = if let Some(size) = &scale {
            area(size, |row| source.row(row))?
        } else {
            let mut image = RgbaImage::new(width, height);
            for row in image.chunks_exact_mut(width as usize * 4) {
                source.row(row)?;
            }
            image
        };
        source.finish()?;
        return Ok((image.into(), scale));
    }
    #[cfg(target_os = "macos")]
    if magic.starts_with(&[0xff, 0xd8, 0xff]) {
        return jpeg(file, meta.len() as usize, edge, large_progressive)
            .map(|(image, scale)| (image.into(), scale));
    }
    Err("--max-edge supports non-interlaced, non-animated PNG, and JPEG on macOS".into())
}

// A source pixel spans 'output' units on a grid with 'input' units per
// destination pixel. Downsampling intersects at most two destination pixels.
// Return the first index and its share; the remainder goes to its successor.
fn span(pos: u32, input: u32, output: u32) -> (usize, u32) {
    let start = pos * output;
    (
        (start / input) as usize,
        (input - start % input).min(output),
    )
}

// Exact area averages, including partial pixels along both edges. Accumulate
// premultiplied samples so hidden colors cannot bleed out of transparent areas.
// A horizontal sum is at most 65535 * 255 * 255; add the vertical weights in u64.
fn area(size: &Scale, mut read: impl FnMut(&mut [u8]) -> Result<()>) -> Result<RgbaImage> {
    let Scale {
        width,
        height,
        w,
        h,
    } = *size;
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_PIXELS && u64::from(w) * u64::from(h) > MAX_LARGE_OUTPUT {
        return Err("large pages require at most 16 Mi output pixels. Try --max-edge 4096".into());
    }
    let mut dst = RgbaImage::new(w, h);
    let mut src = vec![0; width as usize * 4];
    let offsets: Vec<_> = (0..width).map(|x| span(x, width, w)).collect();
    let mut row = vec![[0u32; 4]; w as usize];
    let mut total = vec![[0u64; 4]; w as usize];
    for y in 0..height {
        read(&mut src)?;
        row.fill([0; 4]);
        for (&[r, g, b, a], &(x, left)) in src.as_chunks::<4>().0.iter().zip(&offsets) {
            let a = u32::from(a);
            let premul = [u32::from(r) * a, u32::from(g) * a, u32::from(b) * a, a];
            for i in 0..4 {
                row[x][i] += premul[i] * left;
            }
            if left < w {
                for i in 0..4 {
                    row[x + 1][i] += premul[i] * (w - left);
                }
            }
        }
        let (out, top) = span(y, height, h);
        for (sum, samples) in total.iter_mut().zip(&row) {
            for i in 0..4 {
                sum[i] += u64::from(samples[i]) * u64::from(top);
            }
        }
        if (y + 1) * h >= (out as u32 + 1) * height {
            let start = out * w as usize * 4;
            let rgba: &mut [u8] = &mut dst;
            let line = &mut rgba[start..start + w as usize * 4];
            for ((p, sum), samples) in line
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(&mut total)
                .zip(&row)
            {
                let alpha = sum[3];
                for i in 0..3 {
                    p[i] = ((sum[i] + alpha / 2) / alpha.max(1)) as u8;
                }
                p[3] = ((alpha + pixels / 2) / pixels) as u8;
                for i in 0..4 {
                    sum[i] = u64::from(samples[i]) * u64::from(h - top);
                }
            }
        }
    }
    Ok(dst)
}

#[cfg(target_os = "macos")]
fn jpeg(
    mut file: File,
    length: usize,
    edge: u32,
    large_progressive: bool,
) -> Result<(RgbaImage, Option<Scale>)> {
    use image::{DynamicImage, ImageFormat, ImageReader};
    use std::io::Cursor;
    use zune_jpeg::{
        JpegDecoder, ScanlineReadStatus, ScanlineStatus,
        zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions},
    };
    unsafe extern "C" {
        fn sokol_jpeg_thumbnail(
            input: *const u8,
            len: usize,
            width: u32,
            height: u32,
            output: *mut u8,
            w: u32,
            h: u32,
            subsample: u32,
        ) -> bool;
    }
    // The Rust decoder and ImageIO use the same immutable compressed bytes.
    // Check source dimensions before either one decodes the pixels.
    let mut bytes = vec![0; length];
    file.read_exact(&mut bytes)?;
    if file.read(&mut [0])? != 0 {
        return Err("JPEG changed during read".into());
    }
    // Use the same header decoder as image, borrowing the encoded bytes.
    // Constructing a second ImageReader would copy the whole JPEG again.
    let options = DecoderOptions::default()
        .set_max_width(65535)
        .set_max_height(65535)
        .set_strict_mode(false);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes.as_slice()), options);
    decoder.decode_headers()?;
    let (width, height) = decoder.dimensions().ok_or("missing JPEG size")?;
    let (width, height) = (u32::try_from(width)?, u32::try_from(height)?);
    let pixels = u64::from(width) * u64::from(height);
    if pixels == 0 || pixels > MAX_SOURCE_PIXELS {
        return Err(format!(
            "unsupported {width}x{height} JPEG (limit 192 Mi pixels and 65535 per axis)"
        )
        .into());
    }
    let Some(size) = Scale::new(width, height, edge) else {
        drop(decoder);
        let decoder =
            ImageReader::with_format(Cursor::new(&bytes), ImageFormat::Jpeg).into_decoder()?;
        return Ok((DynamicImage::from_decoder(decoder)?.into_rgba8(), None));
    };
    if pixels > MAX_PIXELS && single_scan(&bytes, width, height) {
        // Re-read the same header with strict checks before opening the
        // row session. Keep ordinary-size JPEG behavior unchanged.
        drop(decoder);
        let strict = options
            .set_strict_mode(true)
            .jpeg_set_max_scans(1)
            .jpeg_set_out_colorspace(ColorSpace::RGBA);
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes.as_slice()), strict);
        let mut rows = decoder.scanline_output();
        if rows.start()? != ScanlineStatus::Ready
            || rows.output_row_bytes() != Some(width as usize * 4)
            || rows.output_height() != Some(height as usize)
        {
            return Err("unsupported large JPEG scanline layout".into());
        }
        let image = area(&size, |row| {
            if !matches!(
                rows.read_scanlines(row, row.len())?,
                ScanlineReadStatus::RowsProcessed { rows: 1 }
            ) {
                return Err("incomplete JPEG scanline".into());
            }
            Ok(())
        })?;
        if rows.finish()? != ScanlineStatus::Complete {
            return Err("incomplete large JPEG".into());
        }
        return Ok((image, Some(size)));
    }
    drop(decoder);
    let subsample = if pixels > MAX_PIXELS {
        if !large_progressive {
            return Err("large JPEGs require one baseline scan. For progressive pages, add --large-progressive (higher memory use)".into());
        }
        progressive::factor(&bytes, &size)?
    } else {
        0
    };
    let mut image = RgbaImage::new(size.w, size.h);
    // SAFETY: Both borrowed buffers live through this synchronous call. The
    // output has exactly w*h*4 writable bytes. ImageIO retains neither one.
    if !unsafe {
        sokol_jpeg_thumbnail(
            bytes.as_ptr(),
            length,
            width,
            height,
            image.as_mut_ptr(),
            size.w,
            size.h,
            subsample,
        )
    } {
        return Err("could not decode the bounded JPEG thumbnail".into());
    }
    Ok((image, Some(size)))
}

// zune-jpeg streams baseline images only when the scan carries all
// components. Progressive or split scans would buffer frame-sized
// coefficient planes. Skip metadata by length, never by a byte search.
#[cfg(target_os = "macos")]
fn single_scan(bytes: &[u8], width: u32, height: u32) -> bool {
    let Some(mut data) = bytes.strip_prefix(&[0xff, 0xd8]) else {
        return false;
    };
    let mut channels = 0;
    while let Some(rest) = data.strip_prefix(&[0xff]) {
        data = rest;
        if data.first() == Some(&0xff) {
            continue;
        }
        let [kind, hi, lo, ..] = *data else {
            return false;
        };
        let end = 1 + usize::from(u16::from_be_bytes([hi, lo]));
        let Some(body) = data.get(3..end) else {
            return false;
        };
        match kind {
            0xc0 if channels == 0 => {
                let [8, yh, yl, xh, xl, count @ (1 | 3), ..] = *body else {
                    return false;
                };
                channels = usize::from(count);
                if u32::from(u16::from_be_bytes([yh, yl])) != height
                    || u32::from(u16::from_be_bytes([xh, xl])) != width
                    || body.len() != 6 + channels * 3
                {
                    return false;
                }
            }
            0xda if channels != 0 => {
                // Within a single entropy-coded scan, 0xff can only be
                // stuffed, followed by another fill byte, or introduce a
                // restart marker. Require EOI at the end of this scan.
                let Some(scan) = data[end..].strip_suffix(&[0xff, 0xd9]) else {
                    return false;
                };
                return body.len() == 4 + channels * 2
                    && usize::from(body[0]) == channels
                    && body.ends_with(&[0, 63, 0])
                    && scan
                        .windows(2)
                        .all(|p| p[0] != 0xff || matches!(p[1], 0x00 | 0xd0..=0xd7 | 0xff));
            }
            0xc4 | 0xdb | 0xdd | 0xe0..=0xef | 0xfe => (),
            _ => return false,
        }
        data = &data[end..];
    }
    false
}
