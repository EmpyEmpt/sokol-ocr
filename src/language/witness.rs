//! Optional, page-local corrections to uncertain decisions.
//! Only a verified heading/caption relation can displace an ambiguous
//! label that is the last local representative of its language.

use super::{CYRILLIC, Detection, Evidence, HAN, KANA, LANGUAGES, LATIN, OTHER};
use crate::Line;

fn group(row: &Evidence) -> usize {
    if row.family == KANA { HAN } else { row.family }
}

fn anchor(row: &Evidence) -> Option<usize> {
    row.winner.filter(|_| !row.detection.ambiguous)
}

// Include rivals within one native confidence scale of the winner.
fn plausible(row: &Evidence) -> u32 {
    let (range, scale) = match row.family {
        LATIN => (0..14, 12),
        CYRILLIC => (14..16, 12),
        HAN => (16..18, 5),
        _ => return 0,
    };
    let peak = range.clone().map(|k| row.scores[k % 16]).max().unwrap_or(0);
    range
        .filter(|&k| peak - row.scores[k % 16] <= scale)
        .fold(0u32, |mask, k| mask | (1 << k))
}

#[derive(Clone, Copy)]
struct Link {
    gap: u64,
    a: usize,
    b: usize,
}

// Compute reciprocal neighbors for relative gap and absolute center
// displacement in one pass. Both require overlap on the other axis.
fn pairs(lines: &[Line], order: &mut [usize], horizontal: bool) -> [Vec<Link>; 2] {
    let rect = |i: usize| {
        let r = lines[i].rect;
        if horizontal {
            (r.x, r.right(), r.y, r.bottom())
        } else {
            (r.y, r.bottom(), r.x, r.right())
        }
    };
    order.sort_unstable_by_key(|&i| rect(i).0);
    let mut previous = vec![[(u64::MAX, usize::MAX); 2]; lines.len()];
    let mut next = previous.clone();
    for (pos, &i) in order.iter().enumerate() {
        let (origin_i, end, start, stop) = rect(i);
        for &j in order[pos + 1..].iter().take(32) {
            let (origin, end_j, x, y) = rect(j);
            if origin < end {
                continue;
            }
            let overlap = stop.min(y).saturating_sub(start.max(x));
            if overlap == 0 || overlap.saturating_mul(2) < (stop - start).min(y - x) {
                continue;
            }
            let h = lines[i]
                .rect
                .height
                .saturating_add(lines[j].rect.height)
                .max(1);
            let aligned = start
                .abs_diff(x)
                .min(stop.abs_diff(y))
                .min((start / 2 + stop / 2).abs_diff(x / 2 + y / 2));
            // Normalize the whitespace gap for reading-order votes. When
            // comparing the same translation across different positions,
            // use center spacing directly. A large rotated heading further
            // away must not jump over a small caption in between.
            let gap = (2 * u64::from(origin - end) + u64::from(aligned)) * 16 / u64::from(h);
            let center = u64::from(origin - origin_i) + u64::from(end_j - end) + u64::from(aligned);
            for (p, cost) in [gap, center].into_iter().enumerate() {
                next[i][p] = next[i][p].min((cost, j));
                previous[j][p] = previous[j][p].min((cost, i));
            }
        }
    }
    let mut links = [Vec::new(), Vec::new()];
    for (a, row) in next.into_iter().enumerate() {
        for (p, (gap, b)) in row.into_iter().enumerate() {
            if b != usize::MAX && previous[b][p].1 == a {
                links[p].push(Link { gap, a, b });
            }
        }
    }
    links
}

// The closest script or trusted-language disagreement defines a
// hard boundary. Require positive independent support in distinct
// languages at smaller spacings before using any uncertain link.
fn votes(edges: &[Link], rows: &[Evidence], labels: &[Detection], ballots: &mut [u32]) {
    let mut boundary = u64::MAX;
    let mut agreement = Vec::new();
    for &Link { gap, a, b } in edges {
        if group(&rows[a]) != group(&rows[b]) {
            boundary = boundary.min(gap);
        } else if let (Some(x), Some(y)) = (anchor(&rows[a]), anchor(&rows[b])) {
            if x == y {
                agreement.push((gap, x));
            } else {
                boundary = boundary.min(gap);
            }
        }
    }
    let mut counts = [0usize; LANGUAGES.len()];
    let mut links = 0usize;
    // Distinct permutations of the matching endpoints equal the
    // multinomial coefficient. Cap at twenty arrangements. Fewer
    // permutations provide too little diversity for an edit.
    const MIN_ARRANGEMENTS: usize = 20;
    let mut permutations = 1usize;
    let mut radius = 0;
    for (gap, k) in agreement {
        if gap < boundary {
            counts[k] += 1;
            links += 1;
            permutations = (permutations * links / counts[k]).min(MIN_ARRANGEMENTS);
            radius = radius.max(gap);
        }
    }
    if permutations < MIN_ARRANGEMENTS {
        return;
    }
    for &Link { gap, a, b } in edges {
        if gap <= radius {
            for (i, j) in [(a, b), (b, a)] {
                if let Some(k) = anchor(&rows[j]) {
                    ballots[i] |= 1 << k;
                } else if rows[i].detection.ambiguous {
                    // An uncertain neighbor can vote only if its own
                    // plausible set is a singleton that survived the
                    // original contextual decision.
                    let choices = plausible(&rows[j]);
                    if choices.is_power_of_two()
                        && plausible(&rows[i]) & choices != 0
                        && labels[j].language == LANGUAGES[choices.trailing_zeros() as usize]
                    {
                        ballots[i] |= choices;
                    }
                }
            }
        }
    }
}

// Infer a repeated distance from the active anchors in reading order.
// A single contradiction disqualifies the entire relation.
fn recurring(order: &[usize], rows: &[Evidence]) -> Vec<Link> {
    let mut previous = [None; LANGUAGES.len()];
    let mut repetitions = vec![0u32; order.len()];
    for (n, &i) in order.iter().enumerate() {
        if let Some(k) = anchor(&rows[i])
            && let Some(last) = previous[k].replace(n)
        {
            repetitions[n - last] |= 1 << k;
        }
    }
    let Some((lag, _)) = repetitions
        .iter()
        .enumerate()
        .rev()
        .filter(|(_, bits)| bits.count_ones() >= 2)
        .max_by_key(|(_, bits)| bits.count_ones())
    else {
        return Vec::new();
    };
    order
        .iter()
        .zip(&order[lag..])
        .map(|(&a, &b)| Link { a, b, gap: 0 })
        .collect()
}

pub(super) fn resolve(
    lines: &[Line],
    rows: &[Evidence],
    prior: &[f32; LANGUAGES.len()],
    hints: &[Option<usize>],
    labels: &mut [Detection],
) {
    let mut stable = 0u32;
    let mut order = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        if let Some(k) = anchor(row) {
            stable |= 1 << k;
        }
        if row.letters > 0 && row.family != OTHER && row.detection.language != "mul" {
            order.push(i);
        }
    }
    if stable.count_ones() < 2 {
        return;
    }
    let mut ballots = vec![0u32; rows.len()];
    votes(&recurring(&order, rows), rows, labels, &mut ballots);
    let mut matches = vec![(0u32, 0.75f32); rows.len()];
    for horizontal in [false, true] {
        let [edges, repeated] = pairs(lines, &mut order, horizontal);
        votes(&edges, rows, labels, &mut ballots);
        aligned(lines, rows, &repeated, horizontal, &mut matches);
    }
    let mut protect = [None; LANGUAGES.len()];
    for (i, label) in labels.iter().enumerate() {
        if let Some(k) = LANGUAGES.iter().position(|&s| s == label.language)
            && protect[k].is_none_or(|j: usize| labels[j].confidence < label.confidence)
        {
            protect[k] = Some(i);
        }
    }
    for (i, ((row, &votes), label)) in rows.iter().zip(&ballots).zip(labels.iter_mut()).enumerate()
    {
        if !votes.is_power_of_two() || !row.detection.ambiguous || row.family > HAN {
            continue;
        }
        let k = votes.trailing_zeros() as usize;
        if label.language == LANGUAGES[k] {
            continue;
        }
        // Lock the strongest incumbent of every active language and
        // abstain when an established column supports the current label.
        if protect.contains(&Some(i))
            || hints
                .get(i)
                .copied()
                .flatten()
                .is_some_and(|hint| hint != k && label.language == LANGUAGES[hint])
        {
            continue;
        }
        // Avoid self-reinforcement. The neighbor must suffice without
        // page context, and the full decision cannot reduce confidence.
        let independent = row.contextual(&[0.0; LANGUAGES.len()], Some(k));
        let contextual = row.contextual(prior, Some(k));
        if independent.language == LANGUAGES[k]
            && contextual.language == independent.language
            && contextual.confidence >= label.confidence
        {
            *label = contextual;
        }
    }

    // A repeated caption relationship has direct support outside this
    // pair. It may displace a singleton, but never a firm local decision
    // or a competing column-supported label.
    for (i, &(votes, confidence)) in matches.iter().enumerate() {
        if !votes.is_power_of_two() || !rows[i].detection.ambiguous || rows[i].family > HAN {
            continue;
        }
        let k = votes.trailing_zeros() as usize;
        if hints
            .get(i)
            .copied()
            .flatten()
            .is_some_and(|h| h != k && labels[i].language == LANGUAGES[h])
        {
            continue;
        }
        if labels[i].language != LANGUAGES[k] {
            labels[i] = Detection {
                language: LANGUAGES[k],
                script: super::SCRIPTS[super::script_for(k)],
                confidence,
                ambiguous: true,
            };
        }
    }
}

// Some UIs pair captions with headings at a similar offset even when
// the headings are rotated or use a different font. Fit this relation
// only to the current page, regardless of spacing or reading direction.
fn aligned(
    lines: &[Line],
    rows: &[Evidence],
    links: &[Link],
    horizontal: bool,
    matches: &mut [(u32, f32)],
) {
    // Bound the quadratic comparison on large documents.
    if !(3..=192).contains(&links.len()) {
        return;
    }
    let center = |i: usize| {
        let r = lines[i].rect;
        if horizontal {
            r.x.saturating_add(r.width / 2)
        } else {
            r.y.saturating_add(r.height / 2)
        }
    };
    let delta = |link: Link| center(link.a).abs_diff(center(link.b));
    let larger = |link: Link| {
        let a = lines[link.a].rect.height;
        let b = lines[link.b].rect.height;
        if a.saturating_mul(5) > b.saturating_mul(6) {
            1
        } else if b.saturating_mul(5) > a.saturating_mul(6) {
            -1
        } else {
            0
        }
    };
    // Highly uncertain transcripts do not constitute evidence for or
    // against a precise alignment. Require two independently readable labels.
    let clear = |link: Link| {
        [link.a, link.b]
            .into_iter()
            .all(|i| lines[i].confidence >= 0.8 && rows[i].letters >= 2)
    };
    let trusted = |row: &Evidence| row.winner.filter(|_| row.detection.confidence >= 0.7);
    let mut witnesses = Vec::with_capacity(links.len());
    let mut languages = 0u32;
    for &link in links {
        let (a, b) = (&rows[link.a], &rows[link.b]);
        let known = if group(a) != group(b) {
            0
        } else if let (Some(q), Some(r)) = (trusted(a), trusted(b)) {
            if q == r { 1 << q } else { 0 }
        } else {
            continue;
        };
        languages |= known;
        witnesses.push((delta(link), known, larger(link), clear(link), link));
    }
    if languages.count_ones() < 3 {
        return;
    }
    for &link in links {
        let (a, b) = (&rows[link.a], &rows[link.b]);
        if group(a) != group(b)
            || group(a) > HAN
            || (!a.detection.ambiguous && !b.detection.ambiguous)
        {
            continue;
        }
        let target = delta(link);
        let tolerance = (target / 5).max(3);
        // Interleaved groups can have almost the same period in opposite
        // roles. Use the smaller text size to estimate center jitter.
        let small = lines[link.a].rect.height.min(lines[link.b].rect.height);
        let jitter = tolerance.min((small / 4).max(2));
        let mut repeated = 0u32;
        let mut opposed_close = false;
        let mut agree = 0;
        let mut disagree = 0;
        let mut support = 0u32;
        let role = larger(link);
        let mut opposed = 0;
        let mut roles = 0u32;
        for &(d, mask, side, readable, other) in &witnesses {
            // Require agreement elsewhere. Consecutive pairs could otherwise
            // vote for themselves through a shared endpoint.
            if link.a == other.a || link.a == other.b || link.b == other.a || link.b == other.b {
                continue;
            }
            if d.abs_diff(target) <= jitter && readable {
                repeated |= mask;
                opposed_close |= mask == 0;
            }
            if d.abs_diff(target) <= tolerance {
                if role == side && side != 0 {
                    if mask == 0 {
                        opposed += 1;
                    } else {
                        roles |= mask;
                    }
                }
                if mask == 0 {
                    disagree += 1;
                } else {
                    agree += 1;
                    support |= mask;
                }
            }
        }
        // Neighboring groups can have the same baseline separation.
        // If spacing alone is inconclusive, require unanimous evidence
        // with the same change in text height.
        let broad = support.count_ones() >= 3 && agree >= 4 && 5 * disagree <= agree;
        let specific = roles.count_ones() >= 3 && opposed == 0;
        let precise = repeated.count_ones() >= 3
            && !opposed_close
            && clear(link)
            && lines[link.a].weakest.min(lines[link.b].weakest) >= 0.8;
        if !broad && !specific && !precise {
            continue;
        }
        for (i, j) in [(link.a, link.b), (link.b, link.a)] {
            if !rows[i].detection.ambiguous {
                continue;
            }
            if let Some(k) = anchor(&rows[j]) {
                matches[i].0 |= 1 << k;
            } else if precise && let Some(k) = corroborated(&rows[i], &rows[j]) {
                matches[i].0 |= 1 << k;
                matches[i].1 = matches[i].1.min(rows[j].detection.confidence);
            }
        }
    }
}

// A weaker peer may help only if the two independently computed
// language profiles agree when pooled. Do not copy page priors,
// suggest a third language or overrule a stronger local margin.
fn corroborated(row: &Evidence, peer: &Evidence) -> Option<usize> {
    let k = peer.winner?;
    if row.family != peer.family
        || peer.letters < 2
        || peer.detection.confidence < 0.5
        || peer.detection.confidence <= row.detection.confidence
    {
        return None;
    }
    let (range, scale) = match row.family {
        LATIN => (0..14, 12),
        CYRILLIC => (14..16, 12),
        HAN => (16..18, 5),
        _ => return None,
    };
    let pair = |j: usize| row.scores[j % 16].saturating_add(peer.scores[j % 16]);
    range
        .filter(|&j| j != k)
        .all(|j| pair(k) >= pair(j).saturating_add(scale))
        .then_some(k)
}
