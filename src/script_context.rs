//! Look for a missing final Devanagari nasal dot in the actual image.
//! Weights come from random glyph sequences. See models/context/README.md.
use super::PAD;
use crate::Line;

const PARAMS: [f32; 473] = {
    let bytes: &[u8; 473 * 4] = include_bytes!("../models/context/nasal.f32");
    let mut weights = [0.0; 473];
    let mut i = 0;
    while i < weights.len() {
        let p = 4 * i;
        weights[i] = f32::from_le_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]]);
        i += 1;
    }
    weights
};

// A 3x3 convolution with stride two, one-pixel padding and ReLU. Both
// layers use channel-first storage, matching the training checkpoint.
fn conv<const C: usize, const H: usize, const W: usize>(
    input: &[f32],
    output: &mut [f32],
    kernel: &[f32],
    bias: &[f32],
) {
    for (out, &offset) in bias.iter().enumerate() {
        for y in 0..H / 2 {
            for x in 0..W / 2 {
                let mut value = offset;
                for ch in 0..C {
                    let k = (out * C + ch) * 9;
                    for dy in 0..3 {
                        let iy = (2 * y + dy).wrapping_sub(1);
                        if iy >= H {
                            continue;
                        }
                        for dx in 0..3 {
                            let ix = (2 * x + dx).wrapping_sub(1);
                            if ix < W {
                                value += input[(ch * H + iy) * W + ix] * kernel[k + dy * 3 + dx];
                            }
                        }
                    }
                }
                output[(out * (H / 2) + y) * (W / 2) + x] = value.max(0.0);
            }
        }
    }
}

fn nasal_logit(pixels: &[f32], width: usize) -> f32 {
    // Keep the 2px top margin used by the Hindi reader. Exclude right padding.
    let mut patch = [0.0; 20 * 28];
    let right = width - PAD;
    let n = right.min(28);
    for (row, dst) in pixels
        .chunks_exact(width)
        .zip(patch.as_chunks_mut::<28>().0)
    {
        for (src, out) in row[right - n..right].iter().zip(&mut dst[28 - n..]) {
            *out = (1.0 - src) * 0.5;
        }
    }
    let mut a = [0.0; 4 * 10 * 14];
    let mut b = [0.0; 6 * 5 * 7];
    conv::<1, 20, 28>(&patch, &mut a, &PARAMS[..36], &PARAMS[36..40]);
    conv::<4, 10, 14>(&a, &mut b, &PARAMS[40..256], &PARAMS[256..262]);
    b.iter()
        .zip(&PARAMS[262..472])
        .fold(PARAMS[472], |sum, (x, w)| sum + x * w)
}

pub(super) fn refine(lang: &str, line: &mut Line, pixels: &[f32], width: usize) {
    if lang != "hi"
        || line.confidence < 0.65
        || !line.text.ends_with('\u{0947}')
        || line.text.chars().count() < 3
        || !line
            .text
            .chars()
            .all(|c| matches!(c, ' ' | '\u{0901}'..='\u{0963}'))
    {
        return;
    }
    // The dot often has no emitted CTC frame. Require a strong pixel score
    // and leave all original confidences and projected word spans intact.
    if nasal_logit(pixels, width) >= 5.3
        && let Some(last) = line.words.last_mut()
    {
        last.text.push('\u{0902}');
        line.text.push('\u{0902}');
    }
}
