//! Some GDI TextRenderer bitmaps have subpixel edges blended against black
//! even on a white surface. A dark stroke then has still darker fringes on
//! both sides that can completely fill the counter of a small letter.

/// Strided RGBA8, starting at the first pixel. Returns a corrected copy
/// with unchanged stride only if several strokes have the
/// reversed colour gradient; ordinary ClearType and greyscale stay intact.
pub fn repair(data: &[u8], width: u32, stride: usize) -> Option<Vec<u8>> {
    let row_bytes = (width as usize).checked_mul(4)?;
    let width = width as usize;
    if width < 4 || stride < row_bytes {
        return None;
    }
    let mut repaired: Option<Vec<u8>> = None;
    let mut first = Vec::new();
    for (y, bytes) in data.chunks(stride).enumerate() {
        let row = bytes.get(..row_bytes)?.as_chunks::<4>().0;
        let mut x = 1;
        while x + 1 < width {
            if !dark(row[x]) || row[x - 1][1] < 175 {
                x += 1;
                continue;
            }
            let start = x;
            let mut peak = row[x][1];
            while x < width && dark(row[x]) {
                peak = peak.max(row[x][1]);
                x += 1;
            }
            if x == width || !(2..=64).contains(&(x - start)) {
                continue;
            }
            let (left, right) = (row[start - 1], row[x]);
            if left[3] != 255
                || right[3] != 255
                || (0..3).any(|c| left[c].min(right[c]) < 175 || left[c].abs_diff(right[c]) > 10)
            {
                continue;
            }
            let (a, b) = (row[start], row[x - 1]);
            // On a light background normal ClearType has a red left edge
            // and blue right edge. Black-matted fringes reverse this.
            let blue = |p: [u8; 4]| i16::from(p[2]) - i16::from(p[0]);
            if blue(a) - blue(b) < 4 || peak < 17 || peak - a[1].min(b[1]) < 6 {
                continue;
            }
            let span = (y * stride + start * 4..y * stride + x * 4, left[1], peak);
            if let Some(ref mut out) = repaired {
                recover(out, span);
            } else {
                // A lone colour transition might just be an icon.
                first.push(span);
                if first.len() == 4 {
                    let mut out = data.to_vec();
                    for span in first.drain(..) {
                        recover(&mut out, span);
                    }
                    repaired = Some(out);
                }
            }
        }
    }
    repaired
}

fn dark([r, g, b, a]: [u8; 4]) -> bool {
    g < 110 && r < 110 && b < 110 && a == 255
}

fn recover(out: &mut [u8], (range, paper, ink): (std::ops::Range<usize>, u8, u8)) {
    // The central (green) subpixel gives coverage between GDI's near-black
    // floor and the local ink peak. Composite it onto the actual background.
    for p in out[range].chunks_exact_mut(4) {
        let coverage = f32::from(p[1].saturating_sub(10)) / f32::from(ink - 10);
        let value = f32::from(paper) - coverage * f32::from(paper - ink);
        p[..3].fill(value as u8);
    }
}
