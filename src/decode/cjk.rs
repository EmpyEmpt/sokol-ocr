//! Geometry and script evidence for the joint 8192-class model.
use super::{Prepared, Token};

fn han(c: char) -> bool {
    matches!(c, '一'..='鿿')
}
fn katakana(c: char) -> bool {
    matches!(c, 'ァ'..='ヺ')
}

pub(super) fn resolve(tokens: &mut Vec<Token>, prep: &Prepared, alphabet: &[char]) {
    let ch = |t: &Token| alphabet[t.class];
    let pure_han = tokens
        .iter()
        .all(|t| han(ch(t)) || matches!(ch(t), 'ー' | '。' | '，' | '、'))
        && tokens.iter().filter(|t| han(ch(t))).count() >= 4;
    for i in 1..tokens.len().saturating_sub(1) {
        let a = ch(&tokens[i - 1]);
        let b = ch(&tokens[i + 1]);
        // The Japanese prolonged vowel mark normally follows kana. The
        // Korean jamo mieum can be visually identical to katakana ro.
        let candidate = match ch(&tokens[i]) {
            'ー' if pure_han && han(a) && han(b) => '一',
            'ㅁ' if katakana(a) && katakana(b) => 'ロ',
            _ => continue,
        };
        if let Some(id) = alphabet.iter().position(|&c| c == candidate) {
            tokens[i].class = id;
        }
    }
    digit(tokens, prep, alphabet);
}

// Only infer digit width in Japanese prose. Side bearings on a full-em
// digit can look like word breaks. The ink centers of both neighbors must
// lie on the same grid, excluding short labels, codes and loose spacing.
fn digit(tokens: &mut Vec<Token>, prep: &Prepared, alphabet: &[char]) {
    let ch = |t: &Token| alphabet[t.class];
    let Some(index) = tokens.iter().position(|t| ch(t).is_ascii_digit()) else {
        return;
    };
    let mut body = Vec::new();
    let mut kana = 0;
    let mut stop = false;
    for (i, t) in tokens.iter().enumerate() {
        let c = ch(t);
        match c {
            ' ' if i.abs_diff(index) == 1 => continue,
            '。' if i + 1 == tokens.len() => {
                stop = true;
                continue;
            }
            'ぁ'..='ゖ' | 'ァ'..='ヺ' => kana += 1,
            _ if han(c) || c == 'ー' || i == index => (),
            _ => return,
        }
        body.push(t);
    }
    let i = body.iter().position(|t| ch(t).is_ascii_digit()).unwrap();
    if body.len() < 7 || i + 2 >= body.len() || kana < 2 {
        return;
    }
    let pitch = prep.ink_width as f32 / (body.len() as f32 + if stop { 0.5 } else { 0. });
    if !(20.0..=30.0).contains(&pitch) {
        return;
    }
    let boundary = |n: usize| {
        if n == 0 {
            return (prep.left, prep.left);
        }
        let left = body[n - 1].center();
        let right = body[n].center().min(prep.width);
        let mut start = left;
        let mut gap = (left, left);
        for x in left..right {
            if prep.data.chunks_exact(prep.width).any(|row| row[x] > -0.42) {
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
        (0.7..=1.05).contains(&neighbor) && blank >= 0.15 && (0.95..=1.05).contains(&distance)
    };
    if (0.5..=0.7).contains(&ink)
        && aligned(boundary(i + 2).0.saturating_sub(right.1), right)
        && (i == 0 || aligned(left.0.saturating_sub(boundary(i - 1).1), left))
        && let Some(id) = alphabet
            .iter()
            .position(|&c| c as u32 == ch(&tokens[index]) as u32 + 0xfee0)
    {
        tokens[index].class = id;
        tokens.retain(|t| ch(t) != ' ');
    }
}
