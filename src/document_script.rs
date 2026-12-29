//! Optional whole-document pass. No state persists across requests.
//! A line's neighbors may nominate a native reader, but the new text must
//! independently match that script and improve the model confidence.
use crate::{Frame, Line, Options, Profile, Rect, multilingual::Packs};
use std::collections::HashMap;
use std::time::Instant;

// Same indices as the eight-way visual router. Count letters, leaving
// punctuation and digits neutral. Slot zero also covers weak evidence.
fn script(text: &str) -> usize {
    let mut counts = [0usize; 8];
    let mut total = 0;
    for ch in text.chars().filter(|ch| ch.is_alphabetic()) {
        let group = match ch as u32 {
            0x3040..=0x30ff | 0x3400..=0x9fff => 1,
            0xac00..=0xd7af => 2,
            0x0600..=0x06ff => 3,
            0x0900..=0x097f => 4,
            0x0980..=0x09ff => 5,
            0x0e00..=0x0e7f => 6,
            0x0590..=0x05ff => 7,
            _ => 0,
        };
        counts[group] += 1;
        total += 1;
    }
    (1..8)
        .find(|&i| counts[i] >= 2 && counts[i] * 2 > total)
        .unwrap_or(0)
}

fn center(r: Rect) -> u32 {
    r.y + r.height / 2
}

struct Anchor {
    rect: Rect,
    index: usize,
    script: usize,
}

fn nearby(index: usize, r: Rect, anchors: &[Anchor], support: &[usize; 8]) -> u8 {
    let y = center(r);
    let distance = 12 * r.height.max(10);
    let lo = anchors.partition_point(|a| center(a.rect) < y.saturating_sub(distance));
    let hi = anchors.partition_point(|a| center(a.rect) <= y + distance);
    // Dense grids and decorative clusters provide poor paragraph evidence.
    if hi - lo > 256 {
        return 0;
    }
    let mut nearest = [(u32::MAX, 0); 6];
    for a in &anchors[lo..hi] {
        let b = a.rect;
        if index == a.index || 2 * r.height.min(b.height) < r.height.max(b.height) {
            continue;
        }
        let overlap = r.right().min(b.right()).saturating_sub(r.x.max(b.x));
        if 4 * overlap < r.width.min(b.width) {
            continue;
        }
        let d = center(b).abs_diff(y);
        if d >= nearest[5].0 {
            continue;
        }
        let slot = nearest.partition_point(|&(old, _)| old <= d);
        nearest.copy_within(slot..5, slot + 1);
        nearest[slot] = (d, a.script);
    }
    let mut allowed = 0u8;
    for (_, s) in nearest {
        if s != 0 && support[s] >= 2 {
            allowed |= 1 << s;
        }
    }
    allowed
}

pub(super) fn recover(
    packs: &Packs,
    frame: Frame<'_>,
    lines: &mut [Line],
    stats: &mut Profile,
) -> Result<(), String> {
    if !lines.iter().any(|line| line.confidence < 0.96) {
        return Ok(());
    }
    let start = Instant::now();
    let mut anchors = Vec::new();
    let mut support = [0usize; 8];
    for (index, line) in lines.iter().enumerate() {
        if line.confidence >= 0.94 && frame.crop(line.rect).is_some() {
            let script = script(&line.text);
            support[script] += 1;
            anchors.push(Anchor {
                rect: line.rect,
                index,
                script,
            });
        }
    }
    if !support[1..].iter().any(|&v| v >= 2) {
        stats.route_us += start.elapsed().as_micros() as u64;
        return Ok(());
    }
    anchors.sort_unstable_by_key(|a| (center(a.rect), a.index));
    let mut jobs: [Vec<Rect>; 8] = std::array::from_fn(|_| Vec::new());
    let mut pending = HashMap::new();
    for (i, line) in lines.iter().enumerate() {
        let r = line.rect;
        if line.confidence >= 0.96 {
            continue;
        }
        let length = line.text.chars().count();
        if length < 3
            || !(5..=6144).contains(&r.width)
            || !(4..=192).contains(&r.height)
            || frame.crop(r).is_none()
        {
            continue;
        }
        let allowed = nearby(i, r, &anchors, &support) & !(1u8 << script(&line.text));
        if allowed == 0 || pending.contains_key(&r) {
            continue;
        }
        for (reader, mask) in [(1, 0b0000_0110), (3, 0b1000_1000), (4, 0b0111_0000)] {
            if allowed & mask != 0 && packs.native_model(reader) {
                stats.expert_regions[reader] += 1;
                jobs[reader].push(r);
                pending.insert(r, (i, allowed, line.confidence, length));
            }
        }
    }
    stats.route_us += start.elapsed().as_micros() as u64;
    if pending.is_empty() {
        return Ok(());
    }
    let mut answers = Vec::new();
    packs.recognize(frame, &jobs, Options::default(), stats, &mut answers)?;
    let start = Instant::now();
    for answer in answers {
        let Some(&(i, allowed, prior, length)) = pending.get(&answer.rect) else {
            continue;
        };
        let group = script(&answer.text);
        // Uneven paper can suppress confidence on every CJK character.
        // Require strong evidence from the whole document as well as a
        // nearby anchor before accepting a less certain correction.
        let dominant = matches!(group, 1 | 2)
            && support[group] >= 6
            && support[group] * 4 >= anchors.len() * 3
            && prior < 0.90;
        let size = answer.text.chars().count();
        let sufficient = (answer.confidence >= 0.82 && size * 5 >= length * 3)
            || (dominant && answer.confidence >= 0.60 && size * 2 >= length);
        if sufficient
            && answer.confidence > lines[i].confidence
            && answer.confidence >= prior + 0.015
            && allowed & (1 << group) != 0
        {
            lines[i] = answer;
        }
    }
    stats.decode_us += start.elapsed().as_micros() as u64;
    Ok(())
}
