//! Local corrections for the optional East Asian recognizers.
use super::{Glyph, H, PAD, STRIDE};

pub(super) fn refine(language: &str, glyphs: &mut Vec<Glyph>, pixels: &[f32], width: usize) {
    if matches!(language, "ja" | "zh") {
        kana(glyphs);
        digit_width(glyphs, pixels, width);
    } else if language == "ko"
        && glyphs.len() >= 3
        && let Some(last) = glyphs.last()
        && matches!(last.ch, '가'..='힣')
        && let Some(step) = terminal_dot(pixels, width, last.step)
    {
        glyphs.push(Glyph {
            ch: '.',
            step,
            confidence: last.confidence,
        });
    }
}

// The Han/kana reader can return an ASCII number even when a Japanese font
// sets it on the full em grid. Require one uncertain isolated digit in prose.
// A wide gap alone is ambiguous next to narrow characters or tracked text.
fn digit_width(glyphs: &mut [Glyph], pixels: &[f32], width: usize) {
    let stop = glyphs.last().is_some_and(|g| g.ch == '。');
    let body = &glyphs[..glyphs.len() - usize::from(stop)];
    let Some(i) = body.iter().position(|g| g.ch.is_ascii_digit()) else {
        return;
    };
    if body.len() < 7
        || i + 2 >= body.len()
        || body[i].confidence >= 0.95
        || !body
            .iter()
            .enumerate()
            .all(|(j, g)| i == j || matches!(g.ch, '一'..='鿿' | 'ぁ'..='ゖ' | 'ァ'..='ヺ' | 'ー'))
        || body
            .iter()
            .filter(|g| matches!(g.ch, 'ぁ'..='ゖ' | 'ァ'..='ヺ'))
            .count()
            < 2
    {
        return;
    }
    // A final ideographic stop normally has only the left half of its cell
    // inside the trimmed line. The rest of the text must fit a regular grid.
    let cells = body.len() as f32 + if stop { 0.5 } else { 0.0 };
    let pitch = (width - 2 * PAD) as f32 / cells;
    if !(32.0..=48.0).contains(&pitch) {
        return;
    }
    let boundary = |n: usize| {
        if n == 0 {
            return (PAD, PAD);
        }
        let left = body[n - 1].step * STRIDE + STRIDE / 2;
        let right = (body[n].step * STRIDE + STRIDE / 2).min(width - PAD);
        let mut start = left;
        let mut gap = (left, left);
        for x in left..right {
            if (0..H).any(|y| pixels[y * width + x] < 0.42) {
                if x - start > gap.1 - gap.0 {
                    gap = (start, x);
                }
                start = x + 1;
            }
        }
        gap
    };
    let left = boundary(i);
    let right = boundary(i + 1);
    let ink = right.0.saturating_sub(left.1) as f32 / pitch;
    let aligned = |span: usize, gap: (usize, usize)| {
        let neighbor = span as f32 / pitch;
        let blank = (gap.1 - gap.0) as f32 / pitch;
        let distance = 0.5 * (ink + neighbor) + blank;
        (0.7..=1.05).contains(&neighbor) && blank >= 0.16 && (0.95..=1.05).contains(&distance)
    };
    if (0.5..=0.7).contains(&ink)
        && aligned(boundary(i + 2).0.saturating_sub(right.1), right)
        && (i == 0 || aligned(left.0.saturating_sub(boundary(i - 1).1), left))
    {
        glyphs[i].ch = char::from_u32(body[i].ch as u32 + 0xfee0).unwrap();
    }
}

// Both Japanese and Chinese use the Han/Kana reader. Only the visually
// identical pairs may switch scripts, and both adjacent kana must provide
// independent evidence. Keep the hiragana particle へ between foreign words.
fn kana(glyphs: &mut [Glyph]) {
    fn script(c: char) -> Option<bool> {
        match c {
            'へ' | 'べ' | 'ぺ' | 'ヘ' | 'ベ' | 'ペ' => None,
            'ぁ'..='ゖ' => Some(false),
            'ァ'..='ヶ' => Some(true),
            _ => None,
        }
    }
    for i in 1..glyphs.len().saturating_sub(1) {
        let Some(katakana) = script(glyphs[i - 1].ch) else {
            continue;
        };
        if script(glyphs[i + 1].ch) != Some(katakana) {
            continue;
        }
        glyphs[i].ch = match (katakana, glyphs[i].ch) {
            (false, 'ヘ') => 'へ',
            (false, 'ベ') => 'べ',
            (false, 'ペ') => 'ぺ',
            (true, 'べ') => 'ベ',
            (true, 'ぺ') => 'ペ',
            (_, c) => c,
        };
    }
}

// A Korean period can occupy just a few antialiased pixels. Measure the
// rightmost component at half of its own peak contrast in the normalized
// 38-pixel ink strip, and require it to lie beyond the last syllable.
fn terminal_dot(pixels: &[f32], width: usize, last_step: usize) -> Option<usize> {
    let end = width - PAD;
    let edge = end.saturating_sub(5)..end;
    let contrast = |x: usize, y: usize| 1.0 - pixels[y * width + x];
    let peak = edge
        .clone()
        .flat_map(|x| (0..H).map(move |y| contrast(x, y)))
        .fold(0.0, f32::max);
    if peak < 0.4 {
        return None;
    }
    let ink = |x, y| contrast(x, y) > peak * 0.5;
    let occupied = |x| (0..H).any(|y| ink(x, y));
    let right = edge.rev().find(|&x| occupied(x))?;
    let left = (0..right).rfind(|&x| !occupied(x))? + 1;
    let w = right + 1 - left;
    if !(3..=7).contains(&w) || left < (last_step + 2) * STRIDE || occupied(left - 2) {
        return None;
    }
    let row = |y: &usize| (left..=right).any(|x| ink(x, *y));
    let top = (0..H).find(row)?;
    let bottom = (0..H).rfind(row)?;
    let h = bottom + 1 - top;
    // Reject taller comma tails, midline bullets and sparse fragments.
    if !(3..=7).contains(&h) || w.abs_diff(h) > 2 || top < 31 || bottom < 36 {
        return None;
    }
    let count = (top..=bottom)
        .flat_map(|y| (left..=right).map(move |x| ink(x, y)))
        .filter(|&v| v)
        .count();
    (count * 2 > w * h).then_some((left + right) / (2 * STRIDE))
}
