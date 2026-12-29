//! Recover a separately painted line number when the word pass joined
//! it to code. Never infer a missing digit, use only existing OCR words.
use crate::{Frame, Line, Rect, engine::MAX_LINES, layout::Surface};

fn decimal(s: &str) -> Option<u32> {
    if s.len() > 6 || s.starts_with('0') || !s.as_bytes().iter().all(u8::is_ascii_digit) {
        return None;
    }
    s.parse().ok()
}

// Only intact numeric lines count as anchors. Check independent positions
// above and below against the same right edge and approximately equal pitch.
fn sequence(anchors: &[(u32, Rect)], value: u32, b: Rect) -> bool {
    let mut steps = [0u32; 32];
    let mut n = 0;
    for &(k, a) in anchors {
        let d = k.abs_diff(value);
        if !(1..=16).contains(&d)
            || (k < value) != (a.y < b.y)
            || a.right().abs_diff(b.right()) > (b.height / 8).max(2)
            || a.height.abs_diff(b.height) > b.height.div_ceil(4)
        {
            continue;
        }
        let dy = (2 * a.y + a.height).abs_diff(2 * b.y + b.height);
        if dy < 2 * d * b.height || dy > 8 * d * b.height {
            continue;
        }
        // One slot per distinct neighbor, independent of duplicate detections.
        let i = if k > value { 16 + d - 1 } else { 16 - d };
        n += u32::from(steps[i as usize] == 0);
        steps[i as usize] = dy * 8 / d;
    }
    n >= 3
        && steps.iter().filter(|&&s| s > 0).any(|&p| {
            steps
                .iter()
                .filter(|&&s| s.abs_diff(p) * 6 <= p)
                .take(3)
                .count()
                == 3
        })
}

fn number(frame: Frame<'_>, line: &Line) -> Option<(u32, Rect, u32)> {
    let [first, next, ..] = line.words.as_slice() else {
        return None;
    };
    let value = decimal(&first.text)?;
    let b = line.rect;
    let h = b.height;
    if !(8..=64).contains(&h)
        || b.right() > frame.width
        || b.bottom() > frame.height
        || first.rect.x.abs_diff(b.x) > 2
        || first.rect.width > 4 * h
        || next.rect.x >= b.right()
        || first.rect.right() + 3 > next.rect.x
        || next.rect.x > b.x + 6 * h
        || first.confidence < 0.7
        || !line.text.strip_prefix(&first.text)?.starts_with(' ')
        || !line.text.contains(['{', '}', '(', ')', '[', ']', ';', '='])
    {
        return None;
    }
    // CTC word boxes span the entire row height. Locate the true digit
    // top and bottom, then require a real blank gap and a smaller type size.
    let center = (first.rect.right() + next.rect.x) / 2;
    let bg = frame.pixel(center, b.y);
    let mut left = center;
    let mut right = 0;
    let mut top = b.bottom();
    let mut bottom = b.y;
    let mut body = b.right();
    let mut numeral = bg;
    let dist = |a: [u8; 4], b: [u8; 4]| {
        a[0].abs_diff(b[0])
            .max(a[1].abs_diff(b[1]))
            .max(a[2].abs_diff(b[2]))
    };
    for x in b.x..(next.rect.x + h).min(b.right()) {
        for y in b.y..b.bottom() {
            let p = frame.pixel(x, y);
            if p[3] < 250 {
                return None;
            }
            if (0..3).all(|c| p[c].abs_diff(bg[c]) < 16) {
                continue;
            }
            if x >= center {
                body = x;
                break;
            }
            if dist(p, bg) > dist(numeral, bg) {
                numeral = p;
            }
            left = left.min(x);
            right = right.max(x + 1);
            top = top.min(y);
            bottom = bottom.max(y + 1);
        }
        if body < b.right() {
            break;
        }
    }
    if right <= left
        || bottom <= top
        || body >= b.right()
        || body >= next.rect.right()
        || body.abs_diff(next.rect.x) > h / 3
        || right.abs_diff(first.rect.right()) > h / 3
        || 3 * (body - right) < h
        || 10 * (bottom - top) > 9 * h
        || 3 * (bottom - top) < h
    {
        return None;
    }
    // A plain numbered list is normally painted in one ink. The gutter
    // must use visibly different, dimmer ink than the beginning of the row.
    let mut paint = bg;
    for x in body..(body + 3 * h).min(b.right()) {
        for y in b.y..b.bottom() {
            let p = frame.pixel(x, y);
            if p[3] < 250 {
                return None;
            }
            if dist(p, bg) > dist(paint, bg) {
                paint = p;
            }
        }
    }
    if dist(paint, numeral) < 28
        || u16::from(dist(numeral, bg)) * 10 >= 9 * u16::from(dist(paint, bg))
    {
        return None;
    }
    Some((
        value,
        Rect::new(left, top, right - left, bottom - top),
        body,
    ))
}

pub(super) fn split(frame: Frame<'_>, lines: &mut Vec<Line>) {
    let anchors: Vec<_> = lines
        .iter()
        .filter(|r| r.confidence >= 0.75 && r.text.len() <= 6)
        .filter_map(|line| Some((decimal(&line.text)?, line.rect)))
        .collect();
    if anchors.len() < 3 {
        return;
    }
    let mut checks = 1usize << 16;
    for i in 0..lines.len() {
        if lines.len() >= MAX_LINES {
            break;
        }
        let line = &mut lines[i];
        let Some((value, rect, x)) = number(frame, line) else {
            continue;
        };
        let Some(left) = checks.checked_sub(anchors.len()) else {
            break;
        };
        checks = left;
        if !sequence(&anchors, value, rect) {
            continue;
        }
        let mut word = line.words.remove(0);
        word.rect = rect;
        let cut = line.text[word.text.len()..].trim_start();
        line.text.drain(..line.text.len() - cut.len());
        line.rect = Rect::new(x, line.rect.y, line.rect.right() - x, line.rect.height);
        let start = &mut line.words[0].rect;
        start.width = start.right().saturating_sub(x);
        start.x = x;
        lines.push(Line {
            text: word.text.clone(),
            rect,
            confidence: word.confidence,
            weakest: word.confidence,
            words: vec![word],
        });
    }
}
