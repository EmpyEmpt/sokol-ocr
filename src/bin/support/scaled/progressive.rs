//! Additional admission checks for the macOS progressive JPEG path.
//! ImageIO handles entropy decoding. Walk the marker structure first so
//! its ability to display partial previews cannot admit a split frame.
use super::{MAX_LARGE_OUTPUT, Result, Scale};

pub(super) fn factor(bytes: &[u8], size: &Scale) -> Result<u32> {
    let (width, height) = (size.width, size.height);
    if u64::from(size.w) * u64::from(size.h) > MAX_LARGE_OUTPUT {
        return Err("large pages require at most 16 Mi output pixels. Try --max-edge 2048".into());
    }
    // Keep at least the requested long edge. Include the possible partial
    // block when budgeting ImageIO's intermediate raster (24 Mi pixels).
    let factor = [8, 4, 2]
        .into_iter()
        .find(|&n| {
            width.max(height) / n >= size.w.max(size.h)
                && u64::from(width.div_ceil(n)) * u64::from(height.div_ceil(n)) <= 24 * 1024 * 1024
        })
        .ok_or("progressive JPEG needs a smaller intermediate image. Try --max-edge 2048")?;
    complete_frame(bytes, width, height)
        .ok_or("expected one complete, static, 8-bit progressive JPEG")?;
    Ok(factor)
}

fn complete_frame(bytes: &[u8], width: u32, height: u32) -> Option<()> {
    let mut data = bytes
        .strip_prefix(&[0xff, 0xd8])?
        .strip_suffix(&[0xff, 0xd9])?;
    let mut ids = Vec::new();
    // Track the lowest bit transmitted for each spectral coefficient.
    // Requiring all bands through bit zero excludes truncated previews.
    let mut bits = [[u8::MAX; 64]; 3];
    let mut scans = 0;
    let mut restart = false;
    // Bound marker count and the number of full-page passes independently.
    for _ in 0..512 {
        data = data.strip_prefix(&[0xff])?;
        while let Some(rest) = data.strip_prefix(&[0xff]) {
            data = rest;
        }
        let [kind, hi, lo, ..] = *data else {
            return None;
        };
        let end = 1 + usize::from(u16::from_be_bytes([hi, lo]));
        let body = data.get(3..end)?;
        data = &data[end..];
        match kind {
            0xc2 if ids.is_empty() => {
                let [8, yh, yl, xh, xl, count @ (1 | 3), ..] = *body else {
                    return None;
                };
                if u32::from(u16::from_be_bytes([yh, yl])) != height
                    || u32::from(u16::from_be_bytes([xh, xl])) != width
                    || body.len() != 6 + usize::from(count) * 3
                {
                    return None;
                }
                for &[id, sampling, table] in body[6..].as_chunks::<3>().0 {
                    if ids.contains(&id)
                        || !matches!(sampling, 0x11 | 0x12 | 0x21 | 0x22)
                        || table > 3
                    {
                        return None;
                    }
                    ids.push(id);
                }
            }
            0xda if !ids.is_empty() && scans < 24 => {
                let [count @ (1..=3), .., start, end, precision] = *body else {
                    return None;
                };
                let (high, low) = (precision >> 4, precision & 15);
                if body.len() != 4 + 2 * usize::from(count)
                    || start > end
                    || end > 63
                    || (start == 0 && end != 0)
                    || (start != 0 && count != 1)
                    || low > 13
                    || (high != 0 && high != low + 1)
                {
                    return None;
                }
                for &[id, tables] in body[1..body.len() - 3].as_chunks::<2>().0 {
                    let channel = ids.iter().position(|v| *v == id)?;
                    if tables & 0xcc != 0 || (start != 0 && bits[channel][0] == u8::MAX) {
                        return None;
                    }
                    for bit in &mut bits[channel][usize::from(start)..=usize::from(end)] {
                        if *bit != if high == 0 { u8::MAX } else { high } {
                            return None;
                        }
                        *bit = low;
                    }
                }
                data = after_scan(data, restart)?;
                scans += 1;
                if data.is_empty() {
                    return bits[..ids.len()]
                        .iter()
                        .flatten()
                        .all(|&b| b == 0)
                        .then_some(());
                }
            }
            0xdd if body.len() == 2 => restart = body != [0, 0],
            0xe2 if body.starts_with(b"MPF\0") => return None,
            0xc4 | 0xdb | 0xe0..=0xef | 0xfe => (),
            _ => return None,
        }
    }
    None
}

// Skip byte-stuffing and only accept restart markers in the expected order.
// The final EOI has already been checked and removed.
fn after_scan(data: &[u8], restart: bool) -> Option<&[u8]> {
    let mut i = 0;
    let mut expected = 0xd0;
    while i < data.len() {
        if data[i] == 0xff {
            match *data.get(i + 1)? {
                0x00 => i += 1,
                marker if restart && marker == expected => {
                    expected = 0xd0 + ((expected + 1) & 7);
                    i += 1;
                }
                _ => break,
            }
        }
        i += 1;
    }
    (i > 0).then_some(&data[i..])
}
