//! Use the same normalized ink the recognizer saw. Keep these checks local
//! to an uncertain CTC peak, where the image supplies independent evidence.
use super::{ALPHABET, Prepared, STRIDE, Token, partition};
use std::f32::consts::LN_10;

pub(super) struct Glyph {
    pub top: usize,
    pub height: usize,
    lo: usize,
    hi: usize,
    pub mass: f32,
}

// Measure a single contiguous column run around the CTC spike. Merged
// glyphs and missing components carry no useful size evidence.
pub(super) fn measure(token: &Token, prep: &Prepared) -> Option<Glyph> {
    let ink = |x: usize| prep.data.chunks_exact(prep.width).any(|row| row[x] > -0.5);
    let center = token.center();
    let x = (center.saturating_sub(STRIDE)..(center + STRIDE + 1).min(prep.width))
        .filter(|&x| ink(x))
        .min_by_key(|x| x.abs_diff(center))?;
    let (mut lo, mut hi) = (x, x + 1);
    while lo > 0 && ink(lo - 1) {
        lo -= 1;
    }
    while hi < prep.width && ink(hi) {
        hi += 1;
    }
    if hi - lo > 24 {
        return None;
    }
    let (mut top, mut bottom, mut mass) = (usize::MAX, 0, 0.0);
    for (y, row) in prep.data.chunks_exact(prep.width).enumerate() {
        for &v in &row[lo..hi] {
            mass += (v + 1.0) * 0.5;
            if v > -0.5 {
                top = top.min(y);
                bottom = y;
            }
        }
    }
    Some(Glyph {
        top,
        height: bottom + 1 - top,
        lo,
        hi,
        mass,
    })
}

pub(super) fn dot(tokens: &[Token], i: usize, logits: &[f32], prep: &Prepared) -> Option<usize> {
    if i < 2 || i + 2 >= tokens.len() || tokens[i - 1].ch() != ' ' || tokens[i + 1].ch() != ' ' {
        return None;
    }
    let t = &tokens[i];
    let class = t.alternative(logits, '·', LN_10)?;
    let g = measure(t, prep)?;
    // Middle dots are small compared both to the line (24 pixels of ink)
    // and to the surrounding spaces. A small bullet can satisfy just one.
    let size = g.height.max(g.hi - g.lo);
    if !(9..=17).contains(&g.top) || size > 6 || g.mass > 20.0 {
        return None;
    }
    let clear = |&x: &usize| prep.data.chunks_exact(prep.width).all(|row| row[x] <= -0.5);
    let before = (0..g.lo).rev().take_while(clear).count();
    let after = (g.hi..prep.width).take_while(clear).count();
    (before + after >= 4 * size).then_some(class)
}

// A euro sign has two crossbars where a capital Ukrainian Ye has one.
// Check for two peaks of horizontal ink with a valley between them.
pub(super) fn euro(tokens: &[Token], logits: &[f32], prep: &Prepared) -> Option<usize> {
    let number = tokens.get(if tokens.get(1)?.ch() == ' ' { 2 } else { 1 }..)?;
    if !(4..=9).contains(&number.len())
        || !number.iter().enumerate().all(|(i, t)| {
            if i + 3 == number.len() {
                matches!(t.ch(), ',' | '.')
            } else {
                t.ch().is_ascii_digit()
            }
        })
    {
        return None;
    }
    let class = tokens[0].alternative(logits, '€', 3.0 * LN_10)?;
    let g = measure(&tokens[0], prep)?;
    if g.height < 15 {
        return None;
    }
    let row = |y: usize| {
        prep.data[y * prep.width + g.lo..y * prep.width + g.hi]
            .iter()
            .map(|&v| (1.0 + v) * 0.5)
            .sum::<f32>()
    };
    let third = g.height / 3;
    let mid = g.top + g.height / 2;
    let upper = (g.top + third..mid).map(row).fold(0.0, f32::max);
    let lower = (mid + 1..g.top + g.height - third)
        .map(row)
        .fold(0.0, f32::max);
    (upper.min(lower) > row(mid) + 1.5).then_some(class)
}

// A dotted monospace zero can lose to CTC blank even across a full glyph.
// Only restore it in an unclaimed gap when both cross sections show two
// outer strokes enclosing a separate central dot.
pub(super) fn recover_zeros(tokens: &mut Vec<Token>, logits: &[f32], prep: &Prepared) {
    let Some(zero) = ALPHABET.iter().position(|&c| c == '0') else {
        return;
    };
    for i in (0..=tokens.len()).rev() {
        let start = if i == 0 { 0 } else { tokens[i - 1].end };
        let end = tokens
            .get(i)
            .map_or(logits.len() / ALPHABET.len(), |t| t.start);
        if end.saturating_sub(start) < 3 {
            continue;
        }
        let mut best = -3.0 * LN_10;
        let mut peak = None;
        for time in start..end {
            let row = &logits[time * ALPHABET.len()..];
            let score = row[zero] - row[0];
            if score > best {
                best = score;
                peak = Some(time);
            }
        }
        let Some(peak) = peak else {
            continue;
        };
        let mut t = Token {
            class: zero,
            start: peak,
            end: peak + 1,
            peak,
            probability: 0.0,
        };
        let Some(g) = measure(&t, prep) else {
            continue;
        };
        let w = g.hi - g.lo;
        if g.height < 15
            || w < 9
            || 5 * w > 4 * g.height
            || 2 * w < g.height
            || i > 0 && tokens[i - 1].center() + STRIDE >= g.lo
            || tokens
                .get(i)
                .is_some_and(|next| next.center() <= g.hi + STRIDE)
        {
            continue;
        }
        let ink = |x: usize, y: usize| prep.data[y * prep.width + x] > -0.25;
        let (x, y) = (g.lo + w / 2, g.top + g.height / 2);
        let strokes = |start: usize, len: usize, horizontal: bool| {
            let (mut n, mut prev) = (0, false);
            for k in start..start + len {
                let active = if horizontal { ink(k, y) } else { ink(x, k) };
                n += usize::from(active && !prev);
                prev = active;
            }
            n
        };
        if ink(x, y) && strokes(g.lo, w, true) == 3 && strokes(g.top, g.height, false) == 3 {
            let row = &logits[peak * ALPHABET.len()..(peak + 1) * ALPHABET.len()];
            t.probability = best.exp() / partition(row, row[0]);
            tokens.insert(i, t);
        }
    }
}
