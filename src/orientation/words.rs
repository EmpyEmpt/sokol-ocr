//! Some staircases have a level baseline inside each word. The regular reader
//! can already read those words, so retain their spelling and exact boxes.
use super::{
    geometry::{Axis, Point, union},
    ink::Ink,
    quality,
};
use crate::{Frame, Line, Rect, language};

fn anchor(l: &Line) -> bool {
    let r = l.rect;
    r.width * 4 >= 5 * r.height
        && r.width <= 8 * r.height
        && quality(l) >= 0.8
        && !l.text.contains(char::is_whitespace)
        && l.text
            .chars()
            .filter(|ch| ch.is_alphabetic())
            .nth(1)
            .is_some()
}

fn step(a: Rect, b: Rect) -> Option<f32> {
    let gap = b.x.checked_sub(a.right())? as f32;
    let h = (a.height + b.height) as f32 * 0.5;
    let dy = Point::center(b).1 - Point::center(a).1;
    (a.height.max(b.height) * 5 <= 8 * a.height.min(b.height)
        && (0.20..=0.80).contains(&(gap / h))
        && (0.70..=1.65).contains(&(dy.abs() / h)))
    .then_some(dy)
}

fn ink(frame: Frame<'_>, r: Rect) -> Option<Ink> {
    Ink::new(
        frame,
        Axis {
            center: Point::center(r),
            unit: Point(1., 0.),
            width: r.width as f32,
            height: r.height as f32,
        },
    )
}

// A clear margin must surround the word pair. A label in a neighboring
// row or column is stronger evidence for a grid than for a staircase.
fn isolated(lines: &[Line], a: usize, b: usize) -> bool {
    let r = union(lines[a].rect, lines[b].rect);
    let pad = lines[a].rect.height.min(lines[b].rect.height) / 2;
    let area = Rect::new(
        r.x.saturating_sub(pad),
        r.y.saturating_sub(pad),
        r.width + 2 * pad,
        r.height + 2 * pad,
    );
    !lines.iter().enumerate().any(|(i, l)| {
        i != a
            && i != b
            && area
                .intersection(l.rect)
                .is_some_and(|x| x.area() * 2 > l.rect.area())
    })
}

// Connected scripts can be stacked by word instead of by glyph. Require
// independent evidence of upright text nearby, so a table or paragraph
// does not become a single label just because its rows are centered.
fn column(a: Rect, b: Rect, upright: &[Rect]) -> Option<f32> {
    let h = (a.height + b.height) as f32 * 0.5;
    let c = Point::center(a);
    let d = Point::center(b) - c;
    let near = |r: &Rect| {
        let v = Point::center(*r) - c;
        v.0.abs() < 12. * h && v.1.abs() < 2. * h + 0.5 * r.height as f32
    };
    (a.height.max(b.height) * 5 <= 9 * a.height.min(b.height)
        && d.0.abs() * 4. < h
        && (1.0..=3.0).contains(&(d.1 / h))
        && upright.iter().any(near))
    .then_some(d.1)
}

pub(super) fn join(frame: Frame<'_>, lines: &mut Vec<Line>, upright: &[Rect]) {
    connect(frame, lines, &[]);
    if upright.len() >= 3 {
        connect(frame, lines, upright);
    }
}

fn connect(frame: Frame<'_>, lines: &mut Vec<Line>, upright: &[Rect]) {
    if lines.len() < 2 || lines.len() > 512 {
        return;
    }
    let mut ids: Vec<_> = (0..lines.len()).filter(|&i| anchor(&lines[i])).collect();
    let vertical = !upright.is_empty();
    ids.sort_unstable_by_key(|&i| {
        if vertical {
            lines[i].rect.y
        } else {
            lines[i].rect.x
        }
    });
    let mut chain = Vec::new();
    for (k, &start) in ids.iter().enumerate() {
        if lines[start].text.is_empty() {
            continue;
        }
        let mut last = lines[start].rect;
        let mut rise: f32 = 0.;
        chain.clear();
        chain.push(start);
        let mut script = "";
        for &i in &ids[k + 1..] {
            let r = lines[i].rect;
            let next = if vertical {
                if r.y > last.bottom() + 4 * last.height {
                    break;
                }
                column(last, r, upright)
            } else {
                if r.x > last.right() + 2 * last.height {
                    break;
                }
                step(last, r)
            };
            let Some(dy) = next else { continue };
            if lines[i].text.is_empty()
                || rise * dy < 0.
                || !isolated(lines, *chain.last().unwrap(), i)
            {
                continue;
            }
            let (Some(a), Some(b)) = (ink(frame, last), ink(frame, r)) else {
                continue;
            };
            if !a.matches(&b) {
                continue;
            }
            script = language::detect(&lines[start].text).script;
            if matches!(script, "Zzzz" | "Zyyy")
                || (vertical && !matches!(script, "Arab" | "Hebr" | "Deva" | "Beng"))
                || language::detect(&lines[i].text).script != script
            {
                continue;
            }
            chain.push(i);
            rise = dy;
            last = r;
        }
        if chain.len() == 1 {
            continue;
        }
        if !vertical && matches!(script, "Arab" | "Hebr") {
            chain.reverse();
        }
        let mut joined = std::mem::take(&mut lines[chain[0]]);
        for &i in &chain[1..] {
            let mut word = std::mem::take(&mut lines[i]);
            let (a, b) = (
                joined.text.chars().count() as f32,
                word.text.chars().count() as f32,
            );
            joined.confidence = (joined.confidence * a + word.confidence * b) / (a + b);
            joined.weakest = joined.weakest.min(word.weakest);
            joined.rect = union(joined.rect, word.rect);
            if !matches!(script, "Jpan" | "Hans" | "Thai") {
                joined.text.push(' ');
            }
            joined.text.push_str(&word.text);
            joined.words.append(&mut word.words);
        }
        lines[start] = joined;
    }
    lines.retain(|l| !l.text.is_empty());
}
