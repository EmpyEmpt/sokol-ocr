//! Geometric support for uncertain learned regions and split text.
//! Use the original detector only as independent evidence at source scale.

use super::Detection;
use crate::Rect;

#[derive(Default)]
struct Group {
    members: Vec<usize>,
    ambiguous: bool,
    covered: u64,
}

fn aligned(a: Rect, b: Rect) -> bool {
    let center = |r: Rect| 2 * r.y + r.height;
    let h = a.height.max(b.height);
    20 * center(a).abs_diff(center(b)) <= 13 * h && 20 * a.height.min(b.height) >= 9 * h
}

// Recover compact labels only beside other, independently accepted
// compact labels in the same row or column. A recovered label must never
// become evidence for the next one.
fn nearby(r: Rect, accepted: &[Rect], mut required: u32) -> bool {
    for &a in accepted {
        if let Some(common) = r.intersection(a)
            && 3 * common.area() >= r.area().min(a.area())
        {
            return false;
        }
        let h = a.height.max(r.height);
        if required == 0 || a.width * 2 > a.height * 5 || 20 * a.height.min(r.height) <= 11 * h {
            continue;
        }
        let dx = (2 * a.x + a.width).abs_diff(2 * r.x + r.width);
        let dy = (2 * a.y + a.height).abs_diff(2 * r.y + r.height);
        let edge = a.x.abs_diff(r.x).min(a.right().abs_diff(r.right()));
        if (dx <= 48 * h && 20 * dy <= 13 * h) || (dy <= 20 * h && 20 * dx.min(2 * edge) <= 13 * h)
        {
            required -= 1;
        }
    }
    required == 0
}

// A detached mark at the end of a compact field can vanish at model
// resolution. Use the source span only in a column with repeated margins.
// Require independent full-span learned proposals on other rows. Source
// geometry alone can include a repeated bullet or navigation icon.
fn complete_column(native: Rect, learned: Rect, lines: &[Detection]) -> bool {
    let h = native.height;
    if h < 6
        || native.width > 10 * h
        || 2 * learned.width < 3 * h
        || 2 * learned.width < native.width
        || 3 * h.abs_diff(learned.height) > h
    {
        return false;
    }
    let left = native.x.abs_diff(learned.x);
    let right = native.right().abs_diff(learned.right());
    let extension = native.width.saturating_sub(learned.width);
    if 3 * left.min(right) > h || 2 * extension < h || extension > 2 * h {
        return false;
    }
    lines
        .iter()
        .filter(|d| {
            let r = d.rect;
            let distance = r.y.abs_diff(native.y);
            (h..=20 * h).contains(&distance)
                && 4 * h.abs_diff(r.height) <= h
                && 2 * native.x.abs_diff(r.x) <= h
                && 2 * native.right().abs_diff(r.right()) <= h
        })
        .nth(1)
        .is_some()
}

pub(super) fn mix(lines: &[Detection], geometric: &[Rect], weak: &[Detection]) -> Vec<Rect> {
    let mut groups: Vec<Group> = (0..geometric.len()).map(|_| Group::default()).collect();
    let mut supported = Vec::with_capacity(lines.len());
    let mut scores = Vec::new();
    let mut links = Vec::new();
    for (i, d) in lines.iter().enumerate() {
        let r = d.rect;
        let mut matched = false;
        let mut coverage = 0;
        links.clear();
        for (k, &g) in geometric.iter().enumerate() {
            if !aligned(r, g) {
                continue;
            }
            let Some(common) = r.intersection(g) else {
                continue;
            };
            let overlap = common.area();
            coverage += overlap;
            if 10 * overlap >= 3 * (r.area() + g.area() - overlap) {
                matched = true;
            }
            if 2 * overlap >= r.area().min(g.area()) {
                links.push((k, overlap));
            }
        }
        if matched {
            scores.push(d.confidence);
        }
        supported.push(matched || 20 * coverage >= 11 * r.area());
        // A learned region touching multiple plausible native lines cannot
        // safely be assigned to any one of them.
        for &(k, overlap) in &links {
            let group = &mut groups[k];
            if links.len() != 1 || 5 * overlap < 4 * r.area() {
                group.ambiguous = true;
            } else {
                group.members.push(i);
                group.covered += overlap;
            }
        }
    }

    // A page's supported lines calibrate the expected center score.
    // Keep broad text at lower scores, even without geometric cues.
    let cutoff = if scores.len() > 5 {
        let n = scores.len() / 2;
        (*scores.select_nth_unstable_by(n, f32::total_cmp).1 - 0.19).clamp(0.55, 0.65)
    } else {
        0.61
    };
    let mut keep: Vec<_> = lines
        .iter()
        .zip(supported)
        .map(|(d, anchor)| {
            anchor
                || d.confidence >= cutoff
                || (d.rect.width >= 4 * d.rect.height && d.confidence >= 0.52)
        })
        .collect();

    let mut result = Vec::new();
    for (mut group, &rect) in groups.into_iter().zip(geometric) {
        if let [i] = group.members[..]
            && !group.ambiguous
            && keep[i]
            && complete_column(rect, lines[i].rect, lines)
        {
            keep[i] = false;
            result.push(rect);
            continue;
        }
        if group.ambiguous || group.members.len() < 2 || group.covered * 100 < 46 * rect.area() {
            continue;
        }
        // Reunite a number and its units, or other same-baseline fragments,
        // only if their spacing is consistent with a single native line.
        group.members.sort_unstable_by_key(|&i| lines[i].rect.x);
        if group
            .members
            .iter()
            .any(|&i| 5 * lines[i].rect.width > 4 * rect.width)
            || group
                .members
                .windows(2)
                .any(|p| lines[p[1]].rect.x >= lines[p[0]].rect.right() + rect.height)
        {
            continue;
        }
        for i in group.members {
            keep[i] = false;
        }
        result.push(rect);
    }
    result.extend(
        lines
            .iter()
            .zip(keep)
            .filter_map(|(d, keep)| keep.then_some(d.rect)),
    );
    let anchored = result.len();
    let compact = result
        .iter()
        .filter(|a| a.width * 2 <= a.height * 5)
        .count();
    if compact >= 3 {
        let grid = compact * 5 >= anchored;
        for &Detection { rect, confidence } in weak {
            // In a grid, one narrow character can be nearly invisible at
            // model scale. Require two neighbors for these marginal peaks
            // and for isolated candidates outside a grid.
            let peers = if confidence >= 0.01 {
                if grid || rect.width < rect.height {
                    1
                } else {
                    2
                }
            } else if grid && rect.width < rect.height {
                2
            } else {
                continue;
            };
            if nearby(rect, &result[..anchored], peers) {
                result.push(rect);
            }
        }
    }
    result.sort_unstable_by_key(|r| (r.y, r.x));
    result
}
