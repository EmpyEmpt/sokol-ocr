//! Separate neighboring UI fields after assembling physical rows.
//! A blank gap alone is weak evidence: code, units and punctuation may
//! use even more horizontal space than two distinct controls.
use super::field_model;
use super::{Bounds, Rect, Span, Surface, distance, pixel};

pub(super) struct Fields(Vec<Span>);

fn center(s: &Span) -> u32 {
    s.b.top + s.b.bottom
}

impl Fields {
    // Preserve the smaller units before the word pass loses their
    // individual ink heights, counts and baselines.
    pub(super) fn new(parts: &[Span]) -> Self {
        if parts.len() > 16384 {
            return Self(Vec::new());
        }
        let mut words = parts.to_vec();
        words.sort_unstable_by_key(center);
        Self(words)
    }

    pub(super) fn split(self, frame: impl Surface, rows: &mut Vec<Rect>) {
        if self.0.len() < 2 || rows.is_empty() {
            return;
        }
        // Field separation is optional. Exhausting this budget leaves
        // the remaining rows intact, even on a dense terminal page.
        let mut budget = 1usize << 19;
        let mut words = Vec::new();
        let mut blocks = Vec::<Span>::new();
        let mut labels = Vec::new();
        let mut paragraph_rows = rows
            .iter()
            .copied()
            .filter(|r| r.width >= 10 * r.height && r.height >= 8)
            .collect::<Vec<_>>();
        paragraph_rows.sort_unstable_by_key(|r| r.y);
        for row in rows.iter_mut() {
            if !(7..=76).contains(&row.height) || row.width * 2 < 5 * row.height {
                continue;
            }
            let start = self.0.partition_point(|s| center(s) < row.y * 2);
            let stop = self.0.partition_point(|s| center(s) <= row.bottom() * 2);
            let Some(rest) = budget.checked_sub(stop - start) else {
                break;
            };
            budget = rest;
            words.clear();
            words.extend(self.0[start..stop].iter().copied().filter(|s| {
                let b = s.b;
                b.left >= row.x
                    && b.right <= row.right()
                    && b.top >= row.y
                    && b.bottom <= row.bottom()
            }));
            if !(2..=128).contains(&words.len()) {
                continue;
            }
            words.sort_unstable_by_key(|s| s.b.left);
            blocks.clear();
            let gutter = (row.height * 2).div_ceil(5);
            for &word in &words {
                if let Some(last) = blocks.last_mut()
                    && word.b.left < last.b.right + gutter
                {
                    last.add(word);
                } else {
                    blocks.push(word);
                }
            }
            if !(2..=32).contains(&blocks.len()) {
                continue;
            }
            // Missing end strokes normally indicate a reclaimed sign, a
            // cursor, or a separately attached operator. Preserve the row.
            if blocks[0].b.left > row.x + 2 || blocks.last().unwrap().b.right + 2 < row.right() {
                continue;
            }
            if let Some(gutter) = badge_strip(frame, &blocks, *row)
                && !paragraph(&paragraph_rows, *row)
            {
                let mut first = 0;
                for i in 1..blocks.len() {
                    if blocks[i].b.left - blocks[i - 1].b.right >= gutter {
                        labels.push(union(&blocks[first..i]));
                        first = i;
                    }
                }
                *row = union(&blocks[first..]);
                continue;
            }
            let mut first = 0;
            let old_len = labels.len();
            for i in 1..blocks.len() {
                let l = blocks[i - 1].b;
                let r = blocks[i].b;
                if 2 * l.height() < row.height
                    || 2 * r.height() < row.height
                    || 3 * l.width() < row.height
                    || 3 * r.width() < row.height
                    || 2 * (l.right - blocks[first].b.left) < row.height
                    || 2 * (row.right() - r.left) < row.height
                {
                    continue;
                }
                // Keep narrow operators inside expressions and leave
                // deliberately bridged gaps (e.g. numeric changes) alone.
                if (r.left - l.right) * 4 > row.height * 5
                    || 10 * r.width() < 9 * row.height
                    || (i > 1 && 10 * l.width() < 9 * row.height)
                {
                    continue;
                }
                let f = features(frame, &blocks, i, row.height);
                // Two adjacent columns can leave less than a line
                // height of whitespace. Look for an aligned start,
                // a larger gap than inside either field, and a real
                // height change. Equal-height values often belong to
                // the same code expression or sequence of numbers.
                let aligned = i == 1
                    && blocks[i].column
                    && l.width() >= 4 * row.height
                    && 2 * r.width() >= 3 * row.height
                    && row.right() - r.left >= 3 * row.height
                    && (r.left - l.right) * 2 >= row.height
                    && l.height().abs_diff(r.height()) * 12 >= row.height
                    && f[26] < 128;
                if aligned || field_model::separate(&f) {
                    // Justification can produce unusually wide spaces.
                    // Preserve long rows aligned with nearby text of the
                    // same measure, unless a change of ink gives evidence
                    // for separate fields.
                    if f[16] < 28 && paragraph(&paragraph_rows, *row) {
                        continue;
                    }

                    labels.push(union(&blocks[first..i]));
                    first = i;
                }
            }
            let partial = labels.len() > old_len;
            if labels.len() - old_len + 1 < blocks.len()
                && (partial || blocks.len() >= 4)
                && selected(frame, &blocks, *row, partial, &paragraph_rows)
            {
                labels.truncate(old_len);
                labels.extend(blocks[1..].iter().map(|p| union(std::slice::from_ref(p))));
                *row = union(&blocks[..1]);
                continue;
            }
            if partial {
                *row = union(&blocks[first..]);
                continue;
            }

            // Trim a single unambiguous ornament. Two apparent controls
            // facing each other can instead be an enclosed expression.
            let mut shortened = None;
            for leading in [true, false] {
                if let Some((f, _, body)) = edge(frame, &blocks, row.height, leading)
                    && control(&f, &blocks, leading)
                {
                    if shortened.is_some() {
                        shortened = None;
                        break;
                    }
                    shortened = Some(body);
                }
            }
            if let Some(body) = shortened {
                *row = body;
            }
        }
        rows.extend(labels);
    }
}

// Look for a strip of labels next to a selected pill. The gaps between
// the labels should match the whitespace up to the edge of its fill.
// Preserve smaller spaces inside a translated or multi-word label.
fn badge_strip(frame: impl Surface, parts: &[Span], row: Rect) -> Option<u32> {
    let (h, y) = (row.height, row.y);
    if !(3..=8).contains(&parts.len()) || row.width > 24 * h || row.width > 768 {
        return None;
    }
    let gaps = parts.windows(2).map(|p| p[1].b.left - p[0].b.right);
    let max = gaps.clone().max()?;
    if 2 * max < h || 4 * max > 5 * h {
        return None;
    }
    let gutter = (max * 3).div_ceil(4).max(h.div_ceil(2));
    let mut shortest = max;
    let mut count = 0;
    let mut field = parts[0].b;
    let label = |b: Bounds| b.width() * 2 >= 3 * h && b.width() <= 10 * h && b.height() * 2 >= h;
    for (gap, p) in gaps.zip(&parts[1..]) {
        if gap >= gutter {
            if !label(field) {
                return None;
            }
            count += 1;
            shortest = shortest.min(gap);
            field = p.b;
        } else if gap * 3 > max * 2 {
            return None;
        } else {
            field.extend(p.b);
        }
    }
    if count < 2 || !label(field) || 5 * shortest < 3 * h {
        return None;
    }
    let left = parts[0].b;
    let right = parts.last()?.b;
    let ref_x = left.right + (parts[1].b.left - left.right) / 2;
    let bg = pixel(frame, ref_x, y + h / 2);
    let limit = (3 * h / 2).min(96);
    let furthest = (max + 1).min(limit);
    let pad = (h / 6).max(2);
    for before in [true, false] {
        if (before && left.left < limit) || (!before && right.right + limit > frame.width()) {
            continue;
        }
        let sample = |i: u32, j: u32| {
            pixel(
                frame,
                if before {
                    left.left - 1 - i
                } else {
                    right.right + i
                },
                y + j,
            )
        };
        let Some(start) =
            (2..=furthest.min(limit - pad)).find(|&i| distance(bg, sample(i, h / 2)) >= 8)
        else {
            continue;
        };
        if start + 1 < shortest
            || (1..start - 1).any(|x| (0..h).any(|j| distance(bg, sample(x, j)) > 12))
        {
            continue;
        }
        for x in start..=start + 1 {
            if x + pad > limit {
                continue;
            }
            let fill = sample(x, h / 2);
            let saturation = |p: [u8; 4]| p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
            let level = |p: [u8; 4]| (p[0] as u16 + p[1] as u16 + p[2] as u16).abs_diff(382);
            if !(8..=102).contains(&distance(fill, bg))
                || saturation(fill).saturating_sub(saturation(bg)) < 8
                || level(fill) >= level(bg)
            {
                continue;
            }
            let covered = (0..h)
                .filter(|&j| (x..x + pad).all(|i| distance(fill, sample(i, j)) <= 4))
                .count() as u32;
            // A border or a colored card outside the row is insufficient.
            // Look for both padding and ink inside the filled control.
            if covered * 4 >= h * 3
                && (x + pad..limit).any(|i| (1..h - 1).any(|j| distance(fill, sample(i, j)) >= 64))
            {
                let (_, contrast) = foreground(frame, left, bg, true);
                return (!fixed_pitch(frame, row, bg, contrast)).then_some(gutter);
            }
        }
    }
    None
}

// A uniform character grid can produce convincing gaps between unrelated
// code tokens. Check a short column projection at candidate cell pitches
// spanning 0.56–1.14 text heights. At each pitch, fold ink onto eight
// phase bins and compare its first harmonic with the projection variance.
fn fixed_pitch(frame: impl Surface, row: Rect, bg: [u8; 4], contrast: u8) -> bool {
    let n = row.width;
    let h = row.height;
    if n > 768 || n > 24 * h || contrast < 48 {
        return true;
    }
    let mut xs = [0u32; 768];
    let mut ink = 0;
    for x in 0..n {
        if (row.y..row.bottom()).any(|j| distance(pixel(frame, row.x + x, j), bg) >= contrast / 2) {
            xs[ink] = 4 * x;
            ink += 1;
        }
    }
    // Half a cycle of frequency resolution across the row. The cosine
    // and sine weights approximate 10 and 10/sqrt(2), respectively.
    let cutoff = 100 * ink as i32 * (n as i32 - ink as i32);
    (7 * n / (4 * h)..=(25 * n).div_ceil(7 * h)).any(|k| {
        let mut a = [0i32; 8];
        for &x in &xs[..ink] {
            a[((x * k / n) % 8) as usize] += 1;
        }
        let c = 10 * (a[0] - a[4]) + 7 * (a[1] - a[3] - a[5] + a[7]);
        let s = 10 * (a[2] - a[6]) + 7 * (a[1] + a[3] - a[5] - a[7]);
        16 * (c * c + s * s) >= cutoff
    })
}

// A selected tab can differ from its neighbors in both color and weight.
// A long row of uniformly spaced labels supplies stronger evidence
// than a short one. Three labels also require an independent split.
fn selected(
    frame: impl Surface,
    parts: &[Span],
    row: Rect,
    partial: bool,
    paragraph_rows: &[Rect],
) -> bool {
    let h = row.height;
    if !(3..=7).contains(&parts.len())
        || parts.iter().any(|p| {
            let b = p.b;
            5 * b.width() < 6 * h || b.width() > 8 * h || 5 * b.height() < 3 * h
        })
        || parts[1..].iter().any(|p| p.column)
    {
        return false;
    }
    let mut lo = u32::MAX;
    let mut hi = 0;
    for pair in parts.windows(2) {
        let g = pair[1].b.left - pair[0].b.right;
        lo = lo.min(g);
        hi = hi.max(g);
    }
    if lo * 2 < h || hi * 4 > lo * 5 || hi * 4 > 5 * h {
        return false;
    }
    // A heading may contain a colored word too. Require a stronger
    // selected label against consistently muted neighboring labels.
    let mut colors = [([0; 4], 0u8); 7];
    for (p, sample) in parts.iter().zip(colors.iter_mut()) {
        let b = p.b;
        let bg = pixel(frame, b.left - 1, b.top - 1);
        *sample = foreground(frame, b, bg, true);
    }
    let end = parts.len() - 1;
    let plain = colors[1].0;
    let active = if distance(colors[0].0, plain) > distance(colors[end].0, plain) {
        0
    } else {
        end
    };
    let (fg, peak) = colors[active];
    if peak < 32 || distance(fg, plain) < 36 {
        return false;
    }
    let mut muted = true;
    for (j, &(color, strength)) in colors[..parts.len()].iter().enumerate() {
        if j == active {
            continue;
        }
        if strength < 32 || distance(color, plain) > 18 {
            return false;
        }
        muted &= 8 * strength as u32 <= 7 * peak as u32;
    }
    let chroma = |p: [u8; 4]| p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
    let regular = parts.len() >= 4
        && lo * 5 >= 3 * h
        && hi * 5 <= 6 * lo
        && chroma(fg).saturating_sub(chroma(plain)) >= 40;
    let anchored = partial && muted && !paragraph(paragraph_rows, row);
    if !regular && !anchored {
        return false;
    }
    let mut max_weight = 0;
    for (j, p) in parts.iter().enumerate() {
        if j != active {
            max_weight = max_weight.max(stroke(frame, p.b, colors[j].1));
        }
    }
    let weight = stroke(frame, parts[active].b, peak);
    if anchored && weight * 4 >= 5 * max_weight {
        return true;
    }
    if !regular || weight * 3 < 4 * max_weight {
        return false;
    }
    let b = parts[1].b;
    !fixed_pitch(frame, row, pixel(frame, b.left - 1, b.top - 1), colors[1].1)
}

// Ink area divided by the combined number of horizontal and vertical
// stroke crossings is insensitive to the length of the label.
fn stroke(frame: impl Surface, b: Bounds, peak: u8) -> u32 {
    let bg = pixel(frame, b.left - 1, b.top - 1);
    let mut ink = 0;
    let mut runs = 0;
    let mut above = [false; 8 * 76];
    for y in b.top..b.bottom {
        let mut left = false;
        for (dx, up) in above.iter_mut().take(b.width() as usize).enumerate() {
            let on = distance(pixel(frame, b.left + dx as u32, y), bg) >= peak.div_ceil(2);
            if on {
                ink += 1;
                runs += u32::from(!left) + u32::from(!*up);
            }
            left = on;
            *up = on;
        }
    }
    256 * ink / runs.max(1)
}

fn paragraph(rows: &[Rect], line: Rect) -> bool {
    let h = line.height;
    if line.width < 10 * h {
        return false;
    }
    let first = rows.partition_point(|r| r.y + 4 * h < line.y);
    rows[first..]
        .iter()
        .take(32)
        .take_while(|r| r.y <= line.y + 4 * h)
        .any(|r| {
            let baseline = r.bottom().abs_diff(line.bottom());
            baseline >= h
                && baseline < 4 * h
                && r.height.abs_diff(h) * 3 <= h
                && r.x.abs_diff(line.x) <= 2 * h
                && r.width.abs_diff(line.width) <= 4 * h
        })
}

fn union(parts: &[Span]) -> Rect {
    let mut b = parts[0].b;
    for s in &parts[1..] {
        b.extend(s.b);
    }
    if b.height() < 10 {
        b.with_margin()
    } else {
        b.rect()
    }
}

// Compare the strongest strokes adjacent to a candidate gutter, with
// a fixed sampling cost on large controls.
fn foreground(frame: impl Surface, b: Bounds, bg: [u8; 4], right: bool) -> ([u8; 4], u8) {
    let w = b.width().min(20);
    let x = if right { b.left } else { b.right - w };
    let mut best = 0;
    let mut fg = bg;
    for y in (b.top..b.bottom).step_by(b.height().div_ceil(16) as usize) {
        for u in x..x + w {
            let p = pixel(frame, u, y);
            let d = distance(p, bg);
            if d > best {
                best = d;
                fg = p;
            }
        }
    }
    (fg, best)
}

pub(super) const N: usize = 32;
type Features = [u8; N];

fn features(frame: impl Surface, parts: &[Span], i: usize, h: u32) -> Features {
    let a = parts[i - 1];
    let b = parts[i];
    let l = a.b;
    let r = b.b;
    let gap = r.left - l.right;
    let lo = l.height().min(r.height());
    let hi = l.height().max(r.height());
    let bg = pixel(
        frame,
        l.right + gap / 2,
        (l.top.max(r.top) + l.bottom.min(r.bottom)) / 2,
    );
    let (a_ink, da) = foreground(frame, l, bg, false);
    let (b_ink, db) = foreground(frame, r, bg, true);
    let mut low = u32::MAX;
    let mut high = 0u32;
    let mut even = 0u8;
    let mut narrow = 0u8;
    let mut long = 0u8;
    for (j, p) in parts.iter().enumerate() {
        narrow += u8::from(2 * p.b.width() <= h * 3);
        long += u8::from(p.b.width() >= h * 7);
        if j > 0 && j != i {
            let g = p.b.left - parts[j - 1].b.right;
            high = high.max(g);
            low = low.min(g);
            even += u8::from(gap.abs_diff(g) * 4 <= gap.max(g));
        }
    }
    if low == u32::MAX {
        low = 0
    }
    let chroma = |p: [u8; 4]| p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
    let ratio = |n: u32, d: u32| (128 * n / d.max(1)).min(255) as u8;
    let scale = |n| ratio(n, h);
    let width = |n| ratio(n, h * 8);
    let density = |p: Span| ratio(p.ink, p.b.width() * p.b.height());
    let runs = |p: Span| ratio(p.runs, 4 * p.b.width());
    let count = |p: Span| ratio(p.count * h, 4 * p.b.width());
    [
        scale(gap),
        ratio(gap, lo),
        ratio(gap, hi),
        width(l.width()),
        width(r.width()),
        scale(l.height()),
        scale(r.height()),
        ratio(lo, hi),
        scale(l.top.abs_diff(r.top)),
        scale(l.bottom.abs_diff(r.bottom)),
        density(a),
        density(b),
        runs(a),
        runs(b),
        count(a),
        count(b),
        distance(a_ink, b_ink),
        da.abs_diff(db),
        ratio(da.min(db).into(), da.max(db).into()),
        chroma(a_ink).abs_diff(chroma(b_ink)),
        parts.len() as u8,
        narrow,
        long,
        even,
        scale(low),
        scale(high),
        ratio(high, gap),
        u8::from(i == 1),
        u8::from(i + 1 == parts.len()),
        width(l.right - parts[0].b.left),
        width(parts.last().unwrap().b.right - r.left),
        u8::from(b.column),
    ]
}

// Icons can precede their labels at either end. Require either the
// existing color/outline cue or two strong sides and a wide cap
// around a hollow center. A narrow or solid final glyph stays put.
fn control(f: &[u8; 48], blocks: &[Span], leading: bool) -> bool {
    let candidate = (84..=190).contains(&f[34]) && f[0] >= 55 && f[35] >= 64;
    // A letter or currency symbol commonly sits on exactly the same
    // baseline as the word beside it. Leave those hard cases intact.
    let framed = candidate
        && f[9] != 0
        && f[36] >= 32
        && f[37] < 88
        && f[39] >= 100
        && f[40] >= 52
        && f[41] >= 12
        && f[44] <= 2;
    if !framed && !ornament(f) {
        return false;
    }
    if field_model::control(f) {
        return true;
    }
    if leading || !candidate {
        return false;
    }
    // Mirror just the paired descriptors to read the gap from the
    // other end. Keep the actual pixels and the same decision margin.
    let mut reversed = *f;
    for i in [3, 5, 10, 12, 14, 27, 29] {
        reversed.swap(i, i + 1);
    }
    reversed[31] = u8::from(blocks[blocks.len() - 2].column);
    reversed[32] = 1;
    field_model::control(&reversed)
}

// A high score alone is insufficient for a solitary glyph, initial,
// bullet or operator drawn in the same color as a label. Look for a
// different fill, several strokes separated into multiple components,
// or a nearly rectangular outline with a hollow center.
fn ornament(f: &[u8; 48]) -> bool {
    let contrast = f[16];
    let components = f[33];
    let aspect = f[34];
    let hollow = f[37] < 80;
    let rectangular =
        (104..=180).contains(&aspect) && f[35] >= 100 && f[40] > 65 && f[42] >= 82 && f[44] <= 1;
    contrast >= 36 || components > 1 || (hollow && rectangular)
}

// Status lights, hollow pictograms and navigation controls can have
// the same baseline and foreground as text. Use their actual shape,
// not the gap alone. Limit this scan to one compact part at each end.
fn edge(
    frame: impl Surface,
    parts: &[Span],
    h: u32,
    first: bool,
) -> Option<([u8; 48], Rect, Rect)> {
    let n = parts.len();
    let (a, b, body, i) = if first {
        (parts[0], parts[1], &parts[1..], 1)
    } else {
        (parts[n - 1], parts[n - 2], &parts[..n - 1], n - 1)
    };
    let p = a.b;
    let (w, t) = (p.width(), p.height());
    if w * 2 > 3 * h || t * 3 < h || w * 6 < h || a.count > 4 || b.b.height() * 2 < h {
        return None;
    }
    let text = union(body);
    if text.width * 4 < 5 * h || text.height * 2 < h {
        return None;
    }
    let mut f = [0u8; 48];
    f[..32].copy_from_slice(&features(frame, parts, i, h));
    let bg = pixel(frame, p.left - 1, p.top - 1);
    let (fg, contrast) = foreground(frame, p, bg, first);
    let mut ink = 0;
    let mut center = 0;
    let mut central = 0;
    let mut runs = 0;
    let mut longest = 0;
    let mut strokes = 0;
    let mut solid = 0;
    let mut lo = u32::MAX;
    let mut hi = 0;
    let mut corners = 0;
    for y in 0..t {
        let mut run = 0;
        let mut count = 0;
        let mut thickness = 0;
        let mut left = w;
        let mut right = 0;
        for x in 0..w {
            let yes = distance(pixel(frame, p.left + x, p.top + y), bg) >= contrast / 2;
            if yes {
                ink += 1;
                count += u32::from(run == 0);
                run += 1;
                longest = longest.max(run);
                thickness += 1;
                left = left.min(x);
                right = right.max(x + 1);
            } else {
                run = 0
            }
            if w <= 3 * (2 * x + 1)
                && 3 * (2 * x + 1) <= 5 * w
                && t <= 3 * (2 * y + 1)
                && 3 * (2 * y + 1) <= 5 * t
            {
                central += 1;
                center += u32::from(yes);
            }
            if (x == 0 || x + 1 == w) && (y == 0 || y + 1 == t) {
                corners += u8::from(yes);
            }
        }
        runs += count;
        strokes += u32::from(count > 1);
        solid += u32::from(4 * thickness >= 3 * w);
        let width = right.saturating_sub(left);
        if width > 0 {
            lo = lo.min(width);
            hi = hi.max(width);
        }
    }
    let ratio = |n: u32, d: u32| (128 * n / d.max(1)).min(255) as u8;
    let chroma = fg[0].max(fg[1]).max(fg[2]) - fg[0].min(fg[1]).min(fg[2]);
    f[32..].copy_from_slice(&[
        u8::from(first),
        a.count as u8,
        ratio(w, t),
        ratio(t, h),
        ratio(ink, w * t),
        ratio(center, central),
        ratio(runs, t * 3),
        ratio(longest, w),
        ratio(strokes, t),
        ratio(solid, t),
        ratio(lo.min(w), w),
        ratio(hi, w),
        corners,
        chroma,
        contrast,
        ratio(a.runs, 3 * t),
    ]);
    Some((f, p.rect(), text))
}
