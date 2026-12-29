//! Lossless RGB8 and RGBA8 reconstruction for non-interlaced screen PNGs.
//! Read checked IDAT chunks into one bounded buffer. Keep the RGBA filter
//! bytes as stride padding to reconstruct pixels at their original offsets.
//! Unknown layouts return None and use the standard image decoder.
use super::REUSE_BYTES;
use std::io::Read;

type Pixel = [u8; 4];

#[inline(always)]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let x = i16::from(b) - i16::from(c);
    let y = i16::from(a) - i16::from(c);
    let (pa, pb, pc) = (x.abs(), y.abs(), (x + y).abs());
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn paeth_neon(row: &mut [Pixel], prev: &[Pixel]) {
    use std::arch::aarch64::*;
    // Evaluate the four channels together. The predictor a+b-c is
    // closest to c in the open middle third of [min(a,b),max(a,b)].
    // The endpoints pick a or b. All intermediates fit signed 16 bits.
    #[inline(always)]
    fn step(a: int16x4_t, b: int16x4_t, c: int16x4_t, d: int16x4_t) -> int16x4_t {
        // SAFETY: NEON is enabled for this build. Only register operations.
        unsafe {
            let (lo, hi) = (vmin_s16(a, b), vmax_s16(a, b));
            let t = vsub_s16(vmul_n_s16(c, 3), vadd_s16(a, b));
            let prediction = vbsl_s16(vcle_s16(t, lo), hi, vbsl_s16(vcge_s16(t, hi), lo, c));
            vand_s16(vadd_s16(d, prediction), vdup_n_s16(255))
        }
    }
    #[inline(always)]
    fn pixel(value: int16x4_t) -> Pixel {
        // SAFETY: NEON is enabled for this build. Lane zero contains one pixel.
        unsafe {
            let pair = vmovn_u16(vreinterpretq_u16_s16(vcombine_s16(value, value)));
            vget_lane_u32::<0>(vreinterpret_u32_u8(pair)).to_ne_bytes()
        }
    }
    // SAFETY: NEON is enabled. Every block and its predecessor are
    // four complete RGBA pixels. Each unaligned vector load and store
    // uses exactly their 16 bytes. The tail uses the scalar predictor.
    unsafe {
        let mut a = vdup_n_s16(0);
        let mut c = vdup_n_s16(0);
        let (blocks, tail) = row.as_chunks_mut::<4>();
        let (upper, rest) = prev.as_chunks::<4>();
        for (block, up) in blocks.iter_mut().zip(upper) {
            let raw = vld1q_u8(block.as_ptr().cast());
            let prior = vld1q_u8(up.as_ptr().cast());
            let b23 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(prior)));
            let b3 = vget_high_s16(b23);
            if vmaxvq_u8(raw) == 0 {
                if vget_lane_u64::<0>(vreinterpret_u64_s16(a))
                    == vget_lane_u64::<0>(vreinterpret_u64_s16(c))
                {
                    *block = *up;
                    c = b3;
                    a = c;
                    continue;
                }
                let above = u32::from_ne_bytes(pixel(c));
                if vminvq_u32(vceqq_u32(vreinterpretq_u32_u8(prior), vdupq_n_u32(above))) != 0 {
                    block.fill(pixel(a));
                    continue;
                }
            }
            let b01 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(prior)));
            let d01 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(raw)));
            let d23 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(raw)));
            let b0 = vget_low_s16(b01);
            let b1 = vget_high_s16(b01);
            let b2 = vget_low_s16(b23);
            let p0 = step(a, b0, c, vget_low_s16(d01));
            let p1 = step(p0, b1, b0, vget_high_s16(d01));
            let p2 = step(p1, b2, b1, vget_low_s16(d23));
            let p3 = step(p2, b3, b2, vget_high_s16(d23));
            a = p3;
            c = b3;
            let rgba = vcombine_u8(
                vmovn_u16(vreinterpretq_u16_s16(vcombine_s16(p0, p1))),
                vmovn_u16(vreinterpretq_u16_s16(vcombine_s16(p2, p3))),
            );
            vst1q_u8(block.as_mut_ptr().cast(), rgba);
        }
        let mut left = pixel(a);
        let mut corner = pixel(c);
        for (p, &b) in tail.iter_mut().zip(rest) {
            for i in 0..4 {
                p[i] = p[i].wrapping_add(paeth(left[i], b[i], corner[i]));
            }
            left = *p;
            corner = b;
        }
    }
}

fn predict<const FILTER: u8>(row: &mut [Pixel], prev: &[Pixel]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if FILTER == 4 {
        return paeth_neon(row, prev);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if FILTER == 1 || FILTER == 3 {
        return horizontal::<FILTER>(row, prev);
    }
    // The PNG predictors call left, above and upper-left a, b and c.
    let mut a = [0u8; 4];
    let mut c = a;
    for (block, up) in row.chunks_mut(8).zip(prev.chunks(8)) {
        let zeros = block
            .iter()
            .fold(0u32, |acc, &p| acc | u32::from_ne_bytes(p))
            == 0;
        // For a zero residual Paeth predicts the pixel above whenever
        // left == upper-left. If the upper row stays constant, it instead
        // predicts the left pixel. Both identities hold across the whole run.
        if zeros {
            if FILTER == 1 {
                block.fill(a);
                continue;
            }
            if FILTER == 4 && a == c {
                block.copy_from_slice(up);
                a = up[up.len() - 1];
                c = a;
                continue;
            }
            if FILTER == 4 && up.iter().all(|&p| p == c) {
                block.fill(a);
                continue;
            }
            if FILTER == 3 && a == c && up.iter().all(|&p| p == c) {
                block.fill(a);
                continue;
            }
        }
        for (p, &b) in block.iter_mut().zip(up) {
            for i in 0..4 {
                let v = match FILTER {
                    1 => a[i],
                    3 => ((u16::from(a[i]) + u16::from(b[i])) / 2) as u8,
                    _ => paeth(a[i], b[i], c[i]),
                };
                p[i] = p[i].wrapping_add(v);
            }
            a = *p;
            c = b;
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn horizontal<const FILTER: u8>(row: &mut [Pixel], prev: &[Pixel]) {
    use std::arch::aarch64::*;
    // SAFETY: NEON is enabled. Every vector load and store addresses four
    // complete pixels, and the remaining pixels each use a four-byte copy.
    unsafe {
        let mut a = vdup_n_u8(0);
        let (blocks, tail) = row.as_chunks_mut::<4>();
        let (upper, rest) = prev.as_chunks::<4>();
        for (block, up) in blocks.iter_mut().zip(upper) {
            let raw = vld1q_u8(block.as_ptr().cast());
            if FILTER == 1 {
                let zero = vdupq_n_u8(0);
                let b = vaddq_u8(raw, vextq_u8::<12>(zero, raw));
                let d = vaddq_u8(b, vextq_u8::<8>(zero, b));
                let left = vreinterpretq_u8_u32(vdupq_lane_u32::<0>(vreinterpret_u32_u8(a)));
                let out = vaddq_u8(d, left);
                a = vext_u8::<4>(vget_high_u8(out), vget_high_u8(out));
                vst1q_u8(block.as_mut_ptr().cast(), out);
            } else {
                let prior = vld1q_u8(up.as_ptr().cast());
                let b0 = vget_low_u8(prior);
                let b1 = vget_high_u8(prior);
                let d0 = vget_low_u8(raw);
                let d1 = vget_high_u8(raw);
                let p0 = vadd_u8(d0, vhadd_u8(a, b0));
                let p1 = vadd_u8(vext_u8::<4>(d0, d0), vhadd_u8(p0, vext_u8::<4>(b0, b0)));
                let p2 = vadd_u8(d1, vhadd_u8(p1, b1));
                a = vadd_u8(vext_u8::<4>(d1, d1), vhadd_u8(p2, vext_u8::<4>(b1, b1)));
                let lo = vzip1_u32(vreinterpret_u32_u8(p0), vreinterpret_u32_u8(p1));
                let hi = vzip1_u32(vreinterpret_u32_u8(p2), vreinterpret_u32_u8(a));
                let out = vreinterpretq_u8_u32(vcombine_u32(lo, hi));
                vst1q_u8(block.as_mut_ptr().cast(), out);
            }
        }
        let mut left = vget_lane_u32::<0>(vreinterpret_u32_u8(a)).to_ne_bytes();
        for (p, &b) in tail.iter_mut().zip(rest) {
            for i in 0..4 {
                let v = if FILTER == 1 {
                    left[i]
                } else {
                    ((u16::from(left[i]) + u16::from(b[i])) / 2) as u8
                };
                p[i] = p[i].wrapping_add(v);
            }
            left = *p;
        }
    }
}

fn restore(bytes: &mut [u8], width: usize, height: usize) -> Option<()> {
    let stride = width * 4;
    let empty = vec![0u8; stride];
    for y in 0..height {
        let pos = y * (stride + 1);
        let (top, raw) = bytes.split_at_mut(pos);
        let prev = if y == 0 {
            empty.as_slice()
        } else {
            &top[pos - stride..]
        };
        let kind = raw[0];
        let row = &mut raw[1..=stride];
        match kind {
            0 => (),
            1 => predict::<1>(row.as_chunks_mut::<4>().0, prev.as_chunks::<4>().0),
            2 => {
                let (chunks, rest) = row.as_chunks_mut::<32>();
                let (above, tail) = prev.as_chunks::<32>();
                for (out, up) in chunks.iter_mut().zip(above) {
                    for i in 0..32 {
                        out[i] = out[i].wrapping_add(up[i]);
                    }
                }
                for (dst, &v) in rest.iter_mut().zip(tail) {
                    *dst = dst.wrapping_add(v);
                }
            }
            3 => predict::<3>(row.as_chunks_mut::<4>().0, prev.as_chunks::<4>().0),
            4 => predict::<4>(row.as_chunks_mut::<4>().0, prev.as_chunks::<4>().0),
            _ => return None,
        }
    }
    Some(())
}

fn number(b: &[u8]) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(..4)?.try_into().ok()?))
}

fn inflate(input: &[u8], output: &mut [u8]) -> Option<()> {
    use libdeflate_sys as z;
    let (mut read, mut written) = (0, 0);
    // SAFETY: Both slices belong to disjoint regions of the same live
    // allocation. libdeflate receives their exact byte lengths and a
    // fresh, non-null decompressor. It retains neither pointer.
    let result = unsafe {
        let decoder = std::ptr::NonNull::new(z::libdeflate_alloc_decompressor())?;
        let result = z::libdeflate_zlib_decompress_ex(
            decoder.as_ptr(),
            input.as_ptr().cast(),
            input.len(),
            output.as_mut_ptr().cast(),
            output.len(),
            &mut read,
            &mut written,
        );
        z::libdeflate_free_decompressor(decoder.as_ptr());
        result
    };
    // Require a single complete checksummed zlib stream, with no trailing
    // compressed bytes and exactly one filter byte per scanline.
    (result == z::libdeflate_result_LIBDEFLATE_SUCCESS
        && read == input.len()
        && written == output.len())
    .then_some(())
}

// Parse only complete, checksummed chunks within the already bounded file.
// Chunk sizes come from the input and never determine an allocation.
fn chunk(bytes: &[u8]) -> Option<(&[u8], &[u8])> {
    let len = usize::try_from(number(bytes)?).ok()?.checked_add(4)?;
    let (body, end) = bytes.get(4..)?.split_at_checked(len)?;
    if crc32fast::hash(body) != number(end)? {
        return None;
    }
    Some(body.split_at(4))
}

// Compact IDAT payloads at the front of the file. The destination ends
// before the next chunk header, even with a zero-length payload.
fn idat(bytes: &mut [u8]) -> Option<usize> {
    let (mut color, mut metadata, mut image) = (false, false, false);
    let mut pos = 33;
    let mut written = 0;
    for _ in 0..4096 {
        let (kind, payload) = chunk(bytes.get(pos..)?)?;
        let n = payload.len();
        match kind {
            b"sRGB" if !image && !color && n == 1 && payload[0] < 4 => color = true,
            b"eXIf" if !image && !metadata && n <= 65536 => metadata = true,
            b"IDAT" => {
                image = true;
                bytes.copy_within(pos + 8..pos + 8 + n, written);
                written += n;
            }
            b"IEND" if image && n == 0 && pos + 12 == bytes.len() && written > 0 => {
                return Some(written);
            }
            _ => return None,
        }
        pos += 12 + n;
    }
    None
}

// RGB scanlines start in the tail of the output. Read one entire row
// before expanding it. The next filtered row cannot overlap this output
// because 3*width+1 <= 4*width. Alpha is independent of the RGB predictors.
fn rgb(bytes: &mut [u8], width: usize, height: usize) -> Option<()> {
    let stride = 4 * width;
    let raw = 3 * width + 1;
    let offset = (stride - raw) * height;
    let mut row = vec![[0u8; 4]; width];
    let zero = vec![[0u8; 4]; width];
    for y in 0..height {
        let p = offset + raw * y;
        let filter = bytes[p];
        for (out, &[r, g, b]) in row.iter_mut().zip(bytes[p + 1..p + raw].as_chunks::<3>().0) {
            *out = [r, g, b, 0];
        }
        let (prev, out) = bytes.split_at_mut(stride * y);
        let above = if y == 0 {
            &zero
        } else {
            prev[stride * (y - 1)..].as_chunks::<4>().0
        };
        match filter {
            0 => (),
            1 => predict::<1>(&mut row, above),
            2 => {
                for (a, b) in row.iter_mut().zip(above) {
                    for i in 0..4 {
                        a[i] = a[i].wrapping_add(b[i]);
                    }
                }
            }
            3 => predict::<3>(&mut row, above),
            4 => predict::<4>(&mut row, above),
            _ => return None,
        }
        for (to, &[r, g, b, _]) in out[..stride].as_chunks_mut::<4>().0.iter_mut().zip(&row) {
            *to = [r, g, b, 255];
        }
    }
    Some(())
}

fn bands(
    bytes: &mut [u8],
    width: usize,
    height: usize,
    channels: usize,
    workers: usize,
) -> Option<()> {
    let rows = if channels == 4 { restore } else { rgb };
    let stride = width * 4;
    let stored = channels * width + 1;
    let offset = bytes.len() - stored * height;
    // None and Sub reconstruct the next band without its predecessor.
    // Split only at such a row in the central half of a large image.
    if workers <= 1 || bytes.len() < 2 * 1024 * 1024 || height < 4 {
        return rows(bytes, width, height);
    }
    let mid = height / 2;
    let Some(y) = (0..=height / 4)
        .flat_map(|d| [mid - d, mid + d])
        .find(|&y| bytes[offset + y * stored] <= 1)
    else {
        return rows(bytes, width, height);
    };
    let split = stored.max(stride) * y;
    let pos = offset + y * stored;
    if channels == 3 {
        // RGB bands each expand into their own aligned output window.
        bytes.copy_within(offset..pos, split - y * stored);
    }
    let (a, b) = bytes.split_at_mut(split);
    std::thread::scope(|scope| {
        let task = std::thread::Builder::new()
            .spawn_scoped(scope, move || bands(a, width, y, channels, workers / 2))
            .ok()?;
        let right = bands(b, width, height - y, channels, workers / 2);
        task.join().ok()??;
        right
    })
}

pub(super) fn decode(
    mut input: impl Read,
    bytes: &mut Vec<u8>,
    encoded: usize,
    edge: Option<u32>,
) -> Option<(u32, u32, usize)> {
    if !(33..=4 * 1024 * 1024).contains(&encoded) {
        return None;
    }
    // Reserve address space once. Only the bytes used by this image
    // are touched, even when a large desktop follows a small window.
    if bytes.capacity() < encoded {
        *bytes = Vec::with_capacity(REUSE_BYTES);
    }
    // Recycled storage is already initialized. Preserve that length until
    // the output size is known instead of zeroing the same pixels twice.
    bytes.resize(encoded.max(bytes.len()), 0);
    input.read_exact(&mut bytes[..encoded]).ok()?;
    if &bytes[..8] != b"\x89PNG\r\n\x1a\n" || input.read(&mut [0]).ok()? != 0 {
        return None;
    }
    let (kind, hdr) = chunk(&bytes[8..33])?;
    if kind != b"IHDR" || hdr.len() != 13 {
        return None;
    }
    let channels = match &hdr[8..] {
        [8, 6, 0, 0, 0] => 4,
        [8, 2, 0, 0, 0] => 3,
        _ => return None,
    };
    let width = number(hdr)?;
    let height = number(&hdr[4..])?;
    if edge.is_some_and(|limit| width.max(height) > limit) {
        return None;
    }
    if !(1..=65535).contains(&width) || !(1..=65535).contains(&height) {
        return None;
    }
    let w = u64::from(width);
    let h = u64::from(height);
    let raw = usize::try_from((channels * w + 1) * h).ok()?;
    let n = raw.max(usize::try_from(4 * w * h).ok()?);
    let count = idat(&mut bytes[..encoded])?;
    let total = n.checked_add(count)?;
    if total > REUSE_BYTES {
        return None;
    }
    if bytes.capacity() < total {
        bytes.reserve_exact(REUSE_BYTES - bytes.len());
    }
    // Retain space for the original metadata until all bytes beyond the
    // decoded image can be cleared, including on an error in the inflater.
    bytes.resize(total.max(encoded), 0);
    bytes.copy_within(0..count, n);
    let (pixels, tail) = bytes.split_at_mut(n);
    let status = inflate(&tail[..count], &mut pixels[n - raw..]);
    tail.fill(0);
    status?;
    // Only RGBA bands already sit in their final positions. Large images
    // can restore up to four independent bands on a multicore host.
    let workers = if channels == 4
        && n >= 4 * 1024 * 1024
        && std::thread::available_parallelism().is_ok_and(|n| n.get() >= 4)
    {
        4
    } else {
        2
    };
    bands(
        pixels,
        width as usize,
        height as usize,
        channels as usize,
        workers,
    )?;
    bytes.truncate(n);
    Some((width, height, n / height as usize))
}
