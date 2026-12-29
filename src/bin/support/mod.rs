//! Image I/O for the CLI. Keep original pixel coordinates even when OCR uses a subframe.

use std::{
    fs::File,
    io::{self, BufReader, BufWriter, Cursor, Read, Seek, Write},
    path::Path,
};

use image::{DynamicImage, ImageDecoder, ImageReader, Limits, Rgba, RgbaImage};
use sokol_ocr::{Frame, Line, Rect};

use super::Result;

pub mod compact;
pub mod crop;
pub mod profiles;
mod rgba_png;
pub mod scaled;

const MAX_ENCODED: u64 = 256 * 1024 * 1024;
const MAX_PIXELS: u64 = 64 * 1024 * 1024;

// Streams with varying frame sizes can leave many empty, resident large
// allocations in the system allocator. Keep one bounded buffer, zeroed
// between reads. A single-image invocation retains no buffer.
const REUSE_BYTES: usize = 32 * 1024 * 1024;

#[derive(Default)]
pub struct ImageStorage(Vec<u8>);

// Most readers already return tightly packed RGBA. A direct RGBA PNG
// instead has one filter byte before each row. Frame supports both.
pub struct Loaded {
    pixels: Vec<u8>,
    width: u32,
    height: u32,
    stride: usize,
}

impl From<RgbaImage> for Loaded {
    fn from(image: RgbaImage) -> Self {
        let (width, height) = image.dimensions();
        Self {
            pixels: image.into_raw(),
            width,
            height,
            stride: width as usize * 4,
        }
    }
}

impl Loaded {
    pub fn frame(&self) -> Result<Frame<'_>> {
        let offset = self.stride - self.width as usize * 4;
        Ok(Frame::new(
            &self.pixels[offset..],
            self.width,
            self.height,
            self.stride,
        )?)
    }

    // Only the optional overlay encoder requires contiguous pixels.
    pub fn packed(mut self) -> Result<RgbaImage> {
        let row = self.width as usize * 4;
        if self.stride != row {
            for y in 0..self.height as usize {
                let end = (y + 1) * self.stride;
                self.pixels.copy_within(end - row..end, y * row);
            }
            self.pixels.truncate(self.height as usize * row);
        }
        RgbaImage::from_raw(self.width, self.height, self.pixels)
            .ok_or_else(|| "Invalid RGBA dimensions".into())
    }
}

impl ImageStorage {
    pub fn recycle(&mut self, image: Loaded) {
        let mut pixels = image.pixels;
        if pixels.capacity() <= REUSE_BYTES {
            pixels.fill(0);
            self.0 = pixels;
        }
    }
}

pub fn load(path: &Path, mut storage: Option<&mut ImageStorage>) -> Result<Loaded> {
    if path == Path::new("-") {
        let mut bytes = Vec::new();
        io::stdin()
            .lock()
            .take(MAX_ENCODED + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_ENCODED {
            return Err("stdin exceeds 256 MiB".into());
        }
        decode(Cursor::new(bytes), storage).map(Loaded::from)
    } else {
        let meta = path.metadata()?;
        if !meta.is_file() || meta.len() > MAX_ENCODED {
            return Err("expected an image file up to 256 MiB (use - for a pipe)".into());
        }
        let mut reader = BufReader::new(File::open(path)?);
        if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
            && let Some(image) = screen_png(&mut reader, meta.len(), None, storage.as_deref_mut())?
        {
            return Ok(image);
        }
        decode(reader, storage).map(Loaded::from)
    }
}

fn screen_png(
    reader: &mut (impl Read + Seek),
    length: u64,
    edge: Option<u32>,
    storage: Option<&mut ImageStorage>,
) -> Result<Option<Loaded>> {
    if length > 4 * 1024 * 1024 {
        return Ok(None);
    }
    let mut once = ImageStorage::default();
    let slot = storage.unwrap_or(&mut once);
    if let Some((width, height, stride)) = rgba_png::decode(
        (&mut *reader).take(length + 1),
        &mut slot.0,
        length as usize,
        edge,
    ) {
        let pixels = std::mem::take(&mut slot.0);
        return Ok(Some(Loaded {
            pixels,
            width,
            height,
            stride,
        }));
    }
    // Unknown layouts, downsampling and all decoding errors go through
    // the same open handle to the caller's full reader.
    slot.0.fill(0);
    reader.rewind()?;
    Ok(None)
}

fn decode(
    input: impl io::BufRead + io::Seek,
    storage: Option<&mut ImageStorage>,
) -> Result<RgbaImage> {
    let mut reader = ImageReader::new(input).with_guessed_format()?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(65535);
    limits.max_image_height = Some(65535);
    reader.limits(limits);
    let decoder = reader.into_decoder()?;
    let (width, height) = decoder.dimensions();
    let pixels = u64::from(width) * u64::from(height);
    // Check before allocating either the native color buffer or expanded RGBA8.
    if pixels == 0 || pixels > MAX_PIXELS || decoder.total_bytes() > 512 * 1024 * 1024 {
        return Err(format!(
            "unsupported {width}x{height} image (limit 64 Mi pixels and 512 MiB decoded)"
        )
        .into());
    }
    let channels = match decoder.color_type() {
        image::ColorType::L8 => 1,
        image::ColorType::La8 => 2,
        image::ColorType::Rgb8 => 3,
        image::ColorType::Rgba8 => 4,
        _ => return Ok(DynamicImage::from_decoder(decoder)?.into_rgba8()),
    };
    if decoder.total_bytes() != pixels * channels {
        return Err("unsupported image sample count".into());
    }
    let n = (pixels * 4) as usize;
    let mut bytes = if let Some(slot) = storage
        && n <= REUSE_BYTES
    {
        let mut bytes = std::mem::take(&mut slot.0);
        if bytes.capacity() < n {
            bytes = Vec::with_capacity(REUSE_BYTES);
        }
        bytes.resize(n, 0);
        bytes
    } else {
        vec![0; n]
    };
    decoder.read_image(&mut bytes[..(pixels * channels) as usize])?;
    match channels {
        1 => expand::<1>(&mut bytes),
        2 => expand::<2>(&mut bytes),
        3 => expand::<3>(&mut bytes),
        _ => (),
    }
    RgbaImage::from_raw(width, height, bytes).ok_or("Invalid RGBA dimensions".into())
}

// RGB and grayscale fit at the front of the final allocation. Expand the
// largest suffix that does not overlap its own input, then repeat. Separate
// slices let LLVM vectorize the conversion without a second full image.
fn expand<const C: usize>(bytes: &mut [u8]) {
    fn rgba(p: &[u8]) -> [u8; 4] {
        match *p {
            [r, g, b] => [r, g, b, 255],
            [y, a] => [y, y, y, a],
            [y] => [y, y, y, 255],
            _ => unreachable!(),
        }
    }
    let mut end = bytes.len() / 4;
    while end >= 4 {
        let start = (end * C).div_ceil(4);
        let (prefix, out) = bytes[..end * 4].split_at_mut(start * 4);
        let src = prefix[start * C..end * C].as_chunks::<C>().0;
        for (dst, p) in out.as_chunks_mut::<4>().0.iter_mut().zip(src) {
            *dst = rgba(p);
        }
        end = start;
    }
    for i in (0..end).rev() {
        let p = rgba(&bytes[i * C..(i + 1) * C]);
        bytes[i * 4..(i + 1) * 4].copy_from_slice(&p);
    }
}

pub fn overlay(
    path: &Path,
    mut image: RgbaImage,
    lines: &[Line],
    detections: &[Rect],
) -> Result<()> {
    // Screenshots can contain private text. Never replace an existing file or link.
    let mut options = File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut output = BufWriter::new(options.open(path).map_err(|e| {
        format!(
            "cannot create overlay {} ({e}). Choose a new PNG path",
            path.display()
        )
    })?);
    let cyan = Rgba([0, 188, 247, 255]);
    let amber = Rgba([255, 149, 0, 255]);
    for &rect in detections {
        outline(&mut image, rect, cyan, 0);
    }
    for line in lines {
        outline(&mut image, line.rect, cyan, 2);
        for word in &line.words {
            let r = word.rect;
            let y = r.bottom().min(image.height() - 1);
            for x in r.x..r.right().min(image.width()) {
                image.put_pixel(x, y, amber);
            }
        }
    }
    image.write_to(&mut output, image::ImageFormat::Png)?;
    output.flush()?;
    Ok(())
}

fn outline(image: &mut RgbaImage, rect: Rect, color: Rgba<u8>, pad: u32) {
    if rect.is_empty() || rect.x >= image.width() || rect.y >= image.height() {
        return;
    }
    let left = rect.x.saturating_sub(pad);
    let top = rect.y.saturating_sub(pad);
    let right = rect.right().saturating_add(pad).min(image.width()) - 1;
    let bottom = rect.bottom().saturating_add(pad).min(image.height()) - 1;
    for x in left..=right {
        image.put_pixel(x, top, color);
        image.put_pixel(x, bottom, color);
    }
    for y in top..=bottom {
        image.put_pixel(left, y, color);
        image.put_pixel(right, y, color);
    }
}
