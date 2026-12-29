//! Isolated currency prefixes outside the embedded CTC alphabet.
//! Only a high-margin visual classification can change a lookalike
//! at the start of an otherwise complete numeric amount.
use super::{Line, Prepared};
#[path = "weights.rs"]
mod weights;
use weights::*;

// A detached leading symbol must have visible separation from the amount.
// Work on the exact normalized grayscale crop used for text prediction.
const SIDE: usize = 12;
const INPUTS: usize = SIDE * SIDE + 2;
fn window(row: &Prepared) -> Option<[f32; INPUTS]> {
    let n = row.ink_width.min(44);
    if n < 9 || row.left + n > row.width {
        return None;
    }
    let mut peaks = [0u32; 44];
    for (y, line) in row.data.chunks_exact(row.width).enumerate() {
        for (c, &v) in peaks[..n].iter_mut().zip(&line[row.left..]) {
            *c |= u32::from(v > -0.20) << y;
        }
    }
    let x = peaks[..n].iter().position(|&p| p != 0)?;
    let w = peaks[x..n].iter().position(|&p| p == 0)?;
    if x > 6 || !(7..=37).contains(&w) {
        return None;
    }
    let mask = peaks[x..x + w].iter().fold(0, |a, b| a | b);
    let y = mask.trailing_zeros() as usize;
    let h = 32 - mask.leading_zeros() as usize - y;
    if !(13..=25).contains(&h) || w * 2 > h * 3 + 5 || mask.count_ones() < 12 {
        return None;
    }
    let axis = |span: usize, i: usize| {
        let v = (((i as f32 + 0.5) * span as f32) / SIDE as f32 - 0.5).max(0.);
        let a = v as usize;
        (a, (a + 1).min(span - 1), v - a as f32)
    };
    let mut inputs = [0.; INPUTS];
    for j in 0..SIDE {
        let (a, b, t) = axis(h, j);
        let sample = |i| {
            let at = |dy| row.data[(y + dy) * row.width + row.left + x + i];
            at(a) * (1. - t) + at(b) * t
        };
        for i in 0..SIDE {
            let (l, r, s) = axis(w, i);
            inputs[j * SIDE + i] = sample(l) * (1. - s) + sample(r) * s;
        }
    }
    inputs[INPUTS - 2] = w as f32 / h as f32 - 1.;
    inputs[INPUTS - 1] = h as f32 / 12. - 1.;
    Some(inputs)
}

fn score<const N: usize>(inputs: &[f32; N], coeffs: &[i8; N], scale: f32, bias: f32) -> f32 {
    let raw = inputs
        .iter()
        .zip(coeffs)
        .map(|(x, &w)| x * w as f32)
        .sum::<f32>();
    raw * scale + bias
}

fn identify(crop: &Prepared) -> Option<(&'static str, f32)> {
    let x = window(crop)?;
    let hidden: [f32; 32] =
        std::array::from_fn(|i| score(&x, &LAYER_0[i], SCALE_0, BIAS_0[i]).max(0.));
    let logits: [f32; 11] =
        std::array::from_fn(|i| score(&hidden, &LAYER_1[i], SCALE_1, BIAS_1[i]));
    let best = (0..3).max_by(|&i, &j| logits[i].total_cmp(&logits[j]))?;
    let residual = logits.iter().map(|x| (x - logits[best]).exp()).sum::<f32>();
    let confidence = 1. / residual;
    // The single-bar yen is particularly easy to confuse with a
    // Kazakh letter. Abstain when the competing shape has support.
    let minimum = [0.999, 0.995, 0.995][best];
    (confidence >= minimum).then_some((["¥", "₩", "₹"][best], confidence))
}

fn amount(text: &str) -> bool {
    let value = text.strip_prefix(' ').unwrap_or(text);
    if value.is_empty() || value.len() > 19 {
        return false;
    }
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if digits(value) {
        return (3..=12).contains(&value.len());
    }
    let Some((head, last)) = value.rsplit_once([',', '.']) else {
        return false;
    };
    if !digits(last) {
        return false;
    }
    if last.len() == 3 && digits(head) {
        return head.len() <= 3;
    }
    if last.len() != 2 {
        return false;
    }
    if digits(head) {
        return head.len() <= 12;
    }
    let group = if value.as_bytes()[head.len()] == b',' {
        '.'
    } else {
        ','
    };
    let mut groups = head.split(group);
    let first = groups.next().unwrap_or_default();
    first.len() <= 3 && digits(first) && groups.all(|g| g.len() == 3 && digits(g))
}

pub(crate) fn resolve(mut line: Line, crop: &Prepared, literal: bool) -> Line {
    if !literal
        && let Some(prefix) = line.text.chars().next()
        && matches!(
            prefix,
            'Ұ' | 'ұ' | 'Y' | 'Ү' | 'A' | 'А' | 'W' | 'w' | '#' | '№' | 't' | 'ĩ' | 'ž' | 'Ť' | 'Z'
        )
        && amount(&line.text[prefix.len_utf8()..])
        && let Some(first) = line.words.first_mut()
        && first.text.starts_with(prefix)
        && let Some((symbol, confidence)) = identify(crop)
    {
        line.text.replace_range(..prefix.len_utf8(), symbol);
        first.text.replace_range(..prefix.len_utf8(), symbol);
        first.confidence = first.confidence.min(confidence);
        line.confidence = line.confidence.min(confidence);
        line.weakest = line.weakest.min(confidence);
    }
    line
}
