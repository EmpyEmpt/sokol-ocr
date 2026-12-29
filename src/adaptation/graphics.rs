//! Some control outlines survive layout and decode as short,
//! uncertain words. Verify a visual explanation before discarding any text.
use crate::layout::Surface;
use crate::{Frame, Line};

type Pixel = [u8; 4];

#[inline]
fn delta(a: Pixel, b: Pixel) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
}

const COLS: usize = 13;
const ROWS: usize = 11;
type Mask = [u16; ROWS];

// Horizontal shaft, empty shoulders and a taller knob. In particular,
// don't reject subtraction, values or short labels on aspect ratio alone.
fn slider(mask: &Mask) -> bool {
    let ends = |rows: &[u16]| rows.iter().fold(0, |a, &r| a | r);
    let above = ends(&mask[..3]);
    let below = ends(&mask[8..]);
    let knob = above | below;
    // Both arms must extend past the knob. An equals sign beside a
    // short dash also forms two bars, but these reach one end.
    let shoulders = 0b1100000000011;
    above != 0
        && below != 0
        && knob & shoulders == 0
        && (2..=7).contains(&knob.count_ones())
        && mask[4..7].iter().any(|r| r.count_ones() >= 10)
}

// A descending chevron can decode as a slash. Its two arms start
// apart and end together, unlike a diagonal punctuation stroke.
fn chevron(mask: &Mask) -> bool {
    let head = mask[..5].iter().fold(0, |a, &r| a | r);
    let foot = mask[7..].iter().fold(0, |a, &r| a | r);
    let center = 0b0000011100000;
    let left = 0b0000000001111;
    let right = 0b1111000000000;
    head & center == 0
        && head & left != 0
        && head & right != 0
        && foot & (left | right) == 0
        && foot & center != 0
}

// A row of bars has gaps, varied heights and a common solid baseline.
// Each occupied column has at most one rising edge.
fn chart(mask: &Mask) -> bool {
    let mut occupied = 0u16;
    let mut short = 0;
    let mut broken = 0;
    for x in 0..COLS {
        let bit = 1 << x;
        let mut count = 0;
        let mut starts = 0;
        let mut previous = false;
        for row in mask {
            let ink = row & bit != 0;
            starts += u32::from(ink && !previous);
            previous = ink;
            count += u32::from(ink);
        }
        if count > 0 {
            occupied |= bit;
        }
        short += u32::from((2..=5).contains(&count));
        broken += u32::from(starts > 1);
    }
    let base = mask[9] | mask[10];
    let runs = occupied & !(occupied << 1);
    occupied.count_ones() >= 4
        && runs.count_ones() >= 3
        && short >= 2
        && broken <= 1
        && (occupied & !base).count_ones() <= 1
}

// A small image thumbnail can be routed to a connected script. It
// has a rectangular frame and a solid lower band under a sparse sky.
// Require the whole border, not just a word-sized rectangle.
fn thumbnail(mask: &Mask) -> bool {
    let edges = 1 | (1 << (COLS - 1));
    let full = (1 << COLS) - 1;
    mask[..2]
        .iter()
        .any(|row| row.count_ones() >= (COLS - 2) as u32)
        && mask[2..ROWS - 2].iter().all(|row| row & edges == edges)
        && mask[2..ROWS / 2].iter().any(|row| row.count_ones() <= 4)
        && mask[ROWS - 3..].iter().filter(|&&row| row == full).count() >= 2
}

pub(super) fn graphic(frame: Frame<'_>, line: &Line) -> bool {
    if histogram(frame, line) || trace(frame, line) {
        return true;
    }
    let b = line.rect;
    let (w, h) = (b.width, b.height);
    if line.confidence >= 0.92
        || w < 5
        || h < 5
        || b.y == 0
        || b.bottom() >= frame.height
        || b.right() > frame.width
    {
        return false;
    }
    let n = line.text.chars().count();
    let rail = w > 2 * h
        && h <= 24
        && n <= 4
        && line.text.chars().any(char::is_alphabetic)
        && !line.text.chars().any(char::is_numeric);
    let arrow = n == 1
        && w * 4 >= h * 5
        && w * 5 <= h * 12
        && !line.text.chars().any(|c| {
            // Keep actual arrows and mathematical operators even when
            // their shape agrees with a disclosure control.
            c.is_alphanumeric() || matches!(c as u32, 0x2190..=0x22ff | 0x27c0..=0x2aff)
        });
    let plot = n >= 6 && h >= 12 && w >= 5 * h && line.text.chars().any(char::is_alphabetic);
    let image = (2..=4).contains(&n)
        && (8..=32).contains(&h)
        && w > h
        && w <= 2 * h
        && line.text.chars().all(char::is_alphabetic);
    if !(rail || arrow || plot || image) {
        return false;
    }
    let mut matched = 0;
    let columns: [u32; COLS] =
        std::array::from_fn(|i| b.x + (2 * i as u32 + 1) * w / (2 * COLS as u32));
    let bg = frame.pixel(columns[0], b.y - 1);
    for x in columns {
        let a = frame.pixel(x, b.y - 1);
        let z = frame.pixel(x, b.bottom());
        if a[3] < 250 || z[3] < 250 {
            return false;
        }
        matched += u32::from(delta(a, z) < 10);
    }
    if matched < 11 {
        return false;
    }
    let mut levels = [[0u8; COLS]; ROWS];
    let mut peak = 0;
    for (j, row) in levels.iter_mut().enumerate() {
        let y = b.y + (2 * j as u32 + 1) * h / (2 * ROWS as u32);
        for (out, x) in row.iter_mut().zip(columns) {
            let p = frame.pixel(x, y);
            if p[3] < 250 {
                return false;
            }
            *out = delta(p, bg);
            peak = peak.max(*out);
        }
    }
    let floor = (u16::from(peak) * 2).div_ceil(5).max(32) as u8;
    let mask = levels.map(|row| {
        row.into_iter()
            .enumerate()
            .fold(0u16, |bits, (i, p)| bits | (u16::from(p >= floor) << i))
    });
    (rail && slider(&mask))
        || (arrow && chevron(&mask))
        || (plot && matched == 13 && chart(&mask))
        || (image && matched == 13 && thumbnail(&mask))
}

// A sparse grid can alias a regular row of narrow bars into a series
// of letter stems. Sample enough columns to recover the bar widths
// and pitch, then require a common baseline and varying top edges.
fn histogram(frame: Frame<'_>, line: &Line) -> bool {
    let b = line.rect;
    let (w, h) = (b.width, b.height);
    if h < 8
        || w < 3 * h
        || line.confidence >= 0.97
        || line.weakest >= 0.85
        || b.y == 0
        || b.bottom() >= frame.height
        || b.right() > frame.width
        || line.text.chars().nth(3).is_none()
        || !line.text.chars().any(char::is_alphabetic)
        || line.text.chars().any(char::is_numeric)
    {
        return false;
    }
    let nx = w.min(128);
    let ny = h.min(24);
    let col = |i: u32| b.x + (2 * i + 1) * w / (2 * nx);
    let bg = frame.pixel(col(0), b.y - 1);
    let mut matched = 0;
    for i in 0..nx {
        let x = col(i);
        let (a, z) = (frame.pixel(x, b.y - 1), frame.pixel(x, b.bottom()));
        if a[3] < 250 || z[3] < 250 {
            return false;
        }
        matched += u32::from(delta(a, bg) < 10 && delta(z, bg) < 10);
    }
    if matched * 10 < 9 * nx {
        return false;
    }
    let mut peak = 0;
    let mut columns = [[0u8; 24]; 128];
    for (i, column) in columns[..nx as usize].iter_mut().enumerate() {
        for (j, p) in column[..ny as usize].iter_mut().enumerate() {
            let q = frame.pixel(col(i as u32), b.y + (2 * j as u32 + 1) * h / (2 * ny));
            if q[3] < 250 {
                return false;
            }
            *p = delta(bg, q);
            peak = peak.max(*p);
        }
    }
    let floor = (u16::from(peak) * 2 / 5).max(32) as u8;
    let mut heights = [0u32; 129];
    let (mut active, mut broken, mut short) = (0, 0, 0);
    for (column, height) in columns[..nx as usize].iter().zip(&mut heights) {
        let mut bits = 0u32;
        for &p in &column[..ny as usize] {
            bits = bits * 2 + u32::from(p >= floor);
        }
        if bits == 0 {
            continue;
        }
        active += 1;
        *height = bits.count_ones();
        broken += u32::from((bits & !(bits << 1)).count_ones() > 1);
        short += u32::from(bits & 3 == 0);
    }
    if active * 20 < 3 * nx || active * 10 > 9 * nx || 16 * broken > active || 8 * short > active {
        return false;
    }
    let (mut start, mut high, mut groups, mut last, mut widest) = (0, 0, 0, 0, 0u32);
    let (mut min_pitch, mut max_pitch, mut levels) = (u32::MAX, 0, 0u32);
    for (x, &tall) in heights[..=nx as usize].iter().enumerate() {
        let x = x as u32;
        if tall != 0 {
            if high == 0 {
                start = x;
            }
            high = high.max(tall);
        } else if high != 0 {
            let center = start + x;
            if groups > 0 {
                min_pitch = min_pitch.min(center - last);
                max_pitch = max_pitch.max(center - last);
            }
            groups += 1;
            levels |= 1 << high;
            widest = widest.max(x - start);
            high = 0;
            last = center;
        }
    }
    let high = levels.ilog2();
    (5..=40).contains(&groups)
        && max_pitch - min_pitch <= 5
        && widest * groups <= 2 * active + groups
        && high * 4 >= ny * 3
        && levels.count_ones() >= 4
        && levels.trailing_zeros() * 3 <= high * 2
}

// A price trace is a single-valued function of x. Letter stems and bowls
// cross one column at two levels, or leave gaps between letters. Protect
// repeated W-like shapes by requiring irregular heights at the turns.
fn trace(frame: Frame<'_>, line: &Line) -> bool {
    let b = line.rect;
    let (w, h) = (b.width, b.height);
    if line.confidence >= 0.94
        || line.weakest >= 0.85
        || !(9..=64).contains(&h)
        || !(20..=320).contains(&w)
        || w * 4 < 7 * h
        || b.y == 0
        || b.bottom() >= frame.height
        || b.right() > frame.width
        || line.text.chars().nth(1).is_none()
        || line.text.chars().any(char::is_numeric)
        || !line.text.chars().any(char::is_alphabetic)
    {
        return false;
    }
    let bg = frame.pixel(b.x, b.y - 1);
    let mut matched = 0;
    for i in 0..16 {
        let x = b.x + (2 * i + 1) * w / 32;
        let (a, z) = (frame.pixel(x, b.y - 1), frame.pixel(x, b.bottom()));
        if a[3] < 250 || z[3] < 250 {
            return false;
        }
        matched += u32::from(delta(a, bg) < 10 && delta(z, bg) < 10);
    }
    if matched < 15 {
        return false;
    }
    let mut peaks = [(u32::MAX, 0u32); 2];
    let (mut reversals, mut ink, mut wide) = (0, 0, 0);
    let (mut previous, mut direction) = (0, 0);
    let mut total = 0;
    let mut gap = false;
    for x in b.x..b.right() {
        let mut bits = 0u64;
        for y in b.y..b.bottom() {
            let p = frame.pixel(x, y);
            if p[3] < 250 {
                return false;
            }
            bits = (bits << 1) | u64::from(delta(p, bg) >= 40);
        }
        if bits == 0 {
            gap = ink != 0;
            continue;
        }
        if gap || (bits & !(bits << 1)).count_ones() > 1 {
            return false;
        }
        let width = bits.count_ones();
        if width * 5 >= 4 * h {
            return false;
        }
        wide += u32::from(width * 2 >= h);
        let y = bits.trailing_zeros() * 2 + width;
        total += width;
        ink += 1;
        if ink == 1 {
            previous = y;
            continue;
        }
        let sign = if y >= previous { 1 } else { -1 };
        if sign != direction {
            if 3 * y.abs_diff(previous) < h {
                continue;
            }
            if direction != 0 {
                let peak = &mut peaks[usize::from(direction > 0)];
                peak.0 = peak.0.min(previous);
                peak.1 = peak.1.max(previous);
                reversals += 1;
            }
            direction = sign;
        }
        previous = y;
    }
    ink * 10 >= 9 * w
        && wide * 4 <= ink
        && total * 3 < ink * h
        && reversals >= 3
        && peaks.iter().any(|&(lo, hi)| hi.saturating_sub(lo) * 2 >= h)
}
