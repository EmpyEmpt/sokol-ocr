//! Conservative arc rectification. Fit a low-order baseline to local
//! top and bottom envelopes, then read the original pixels along its
//! normals. The source column map also projects all word boxes back.
use super::{
    geometry::{Axis, Group, Point, principal},
    ink::Ink,
    patch::{self, Patch, Projection},
};
use crate::{Frame, Rect};

pub(super) fn restore(cols: &[(Point, Point)], r: Rect, clip: Rect) -> Rect {
    let a = (r.x as usize).min(cols.len());
    let b = (r.right() as usize).min(cols.len());
    let (mut x0, mut y0, mut x1, mut y1) = (f32::INFINITY, f32::INFINITY, 0f32, 0f32);
    for &(p, step) in &cols[a..b] {
        for y in [r.y, r.bottom()] {
            let pt = p + step.times(y as f32);
            x0 = x0.min(pt.0);
            y0 = y0.min(pt.1);
            x1 = x1.max(pt.0);
            y1 = y1.max(pt.1);
        }
    }
    let x = (x0 - 0.5).floor() as u32;
    let y = (y0 - 0.5).floor() as u32;
    Rect::new(
        x,
        y,
        ((x1 + 0.5).ceil() as u32).saturating_sub(x),
        ((y1 + 0.5).ceil() as u32).saturating_sub(y),
    )
    .intersection(clip)
    .unwrap_or(clip)
}

struct Bend {
    a: f32,
    b: f32,
    c: f32,
    half: f32,
}

impl Bend {
    fn height(&self, x: f32) -> f32 {
        let t = x / self.half;
        (self.a * t + self.b) * t + self.c
    }

    fn slope(&self, x: f32) -> f32 {
        (2. * self.a * x / self.half + self.b) / self.half
    }

    // One point per horizontal slice. Dense letters cannot dominate
    // just because they contain many disconnected strokes.
    fn estimate(axis: Axis, points: &[Point]) -> Option<Self> {
        const N: usize = 12;
        let half = axis.width * 0.5;
        let mut bins = [(f32::INFINITY, f32::NEG_INFINITY, 0); N];
        for &p in points {
            let d = p - axis.center;
            let x = d.dot(axis.unit);
            let y = d.dot(axis.unit.normal());
            let i = (((x + half) * N as f32 / axis.width) as usize).min(N - 1);
            bins[i].0 = bins[i].0.min(y);
            bins[i].1 = bins[i].1.max(y);
            bins[i].2 += 1;
        }
        let mut xy = [(0f32, 0f32); N];
        let mut n = 0;
        for (i, (low, high, hits)) in bins.into_iter().enumerate() {
            if hits >= 4 && high - low >= 3. {
                xy[n] = ((i as f32 + 0.5) * 2. / N as f32 - 1., 0.5 * (low + high));
                n += 1;
            }
        }
        if n < 9 {
            return None;
        }
        let xy = &xy[..n];
        let count = n as f32;
        let (mut xmean, mut ymean, mut qmean) = (0., 0., 0.);
        for &(x, y) in xy {
            xmean += x;
            ymean += y;
            qmean += x * x;
        }
        xmean /= count;
        ymean /= count;
        qmean /= count;
        let (mut xx, mut xq, mut qq, mut qy, mut sy) = (0., 0., 0., 0., 0.);
        for &(x, y) in xy {
            let q = x * x - qmean;
            let x = x - xmean;
            let y = y - ymean;
            xx += x * x;
            xq += x * q;
            qq += q * q;
            qy += q * y;
            sy += x * y;
        }
        let det = xx * qq - xq * xq;
        if det < 0.01 {
            return None;
        }
        let a = (xx * qy - xq * sy) / det;
        let b = (qq * sy - xq * qy) / det;
        let c = ymean - a * qmean - b * xmean;
        if a.abs() < 3.
            || a.abs() < axis.height * 0.20
            || a.abs() > axis.width * 0.28
            || b.abs() > axis.width * 0.20
        {
            return None;
        }
        let error = xy
            .iter()
            .map(|&(x, y)| ((a * x + b) * x + c - y).powi(2))
            .sum::<f32>();
        if error > count * (a.abs() * 0.32).powi(2) {
            return None;
        }
        Some(Self { a, b, c, half })
    }

    // Locate the nearest normal through each ink point with two
    // projections onto the local tangent.
    fn project(&self, x: f32, y: f32) -> (f32, f32) {
        let mut u = x;
        for _ in 0..2 {
            let t = self.slope(u);
            u += (x - u + t * (y - self.height(u))) / (1. + t * t);
        }
        let t = self.slope(u);
        let v = (y - self.height(u)) * (1. + t * t).sqrt();
        (u, v)
    }
}

pub(super) fn curved(
    frame: Frame<'_>,
    group: &Group,
    budget: &mut u64,
) -> Option<(Axis, [Patch; 2])> {
    let bounds = group.bounds;
    if bounds.width.max(bounds.height) < 48
        || bounds.width.min(bounds.height) < 10
        || group.points.len() < 48
    {
        return None;
    }
    let axis = principal(&group.points);
    if axis.width < 2.1 * axis.height
        || axis.width > 10. * axis.height
        || axis.height < 12.
        || axis.width > 1400.
    {
        return None;
    }
    let bend = Bend::estimate(axis, &group.points)?;
    let normal = axis.unit.normal();
    let (mut u0, mut v0, mut u1, mut v1) = (
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    );
    for &p in &group.points {
        let d = p - axis.center;
        let (u, v) = bend.project(d.dot(axis.unit), d.dot(normal));
        u0 = u0.min(u);
        u1 = u1.max(u);
        v0 = v0.min(v);
        v1 = v1.max(v);
    }
    let height = v1 - v0;
    if !(7.0..=144.).contains(&height)
        || height > axis.height * 0.91
        || u1 - u0 < height * 3.0
        || bend.slope(u0).abs().max(bend.slope(u1).abs()) > 1.3
    {
        return None;
    }
    let scale = if height < 20. { 2. } else { 1. };
    let h = ((height + 4.) * scale).ceil() as u32;
    let mut cols = Vec::new();
    // Tiny punctuation may lack an independent contour. Sample a
    // short extension along the tangent before normalizing the strip.
    let margin = (0.45 * height).clamp(2., 18.);
    let mut u = u0 - margin;
    while u < u1 + margin && cols.len() < 4096 {
        let t = bend.slope(u);
        let inv = 1. / (1. + t * t).sqrt();
        let c = axis.center + axis.unit.times(u) + normal.times(bend.height(u));
        let n = (normal - axis.unit.times(t)).times(inv);
        cols.push((c + n.times(v0 - 2.), n.times(1. / scale)));
        u += inv / scale;
    }
    let w = cols.len() as u32;
    let area = u64::from(w) * u64::from(h);
    if area > *budget || w >= 4096 {
        return None;
    }
    *budget -= area;
    let ink = Ink::new(frame, axis)?;
    let mut data = Vec::with_capacity(area as usize);
    for j in 0..h {
        for &(p, step) in &cols {
            data.push(ink.level(patch::sample(frame, p + step.times(j as f32 + 0.5))));
        }
    }
    let rev = cols
        .iter()
        .rev()
        .map(|&(p, d)| (p + d.times(h as f32), d.times(-1.)))
        .collect();
    let front = patch::prepare(data.clone(), w, h, Projection::Curved(cols))?;
    data.reverse();
    let back = patch::prepare(data, w, h, Projection::Curved(rev))?;
    Some((axis, [front, back]))
}

// The straight grouping stage can split a curved word when the last
// characters turn away from the original tangent. Collect nearby
// fragments without modifying the straight-line hypotheses.
pub(super) fn chains(groups: &[Group]) -> Vec<Group> {
    let mut chains = Vec::new();
    if groups.len() < 2 || groups.len() > 96 {
        return chains;
    }
    let mut taken = vec![false; groups.len()];
    let scale = groups
        .iter()
        .map(|g| principal(&g.points).height.clamp(6., 96.))
        .collect::<Vec<_>>();
    let mut order = (0..groups.len()).collect::<Vec<_>>();
    order.sort_unstable_by_key(|&i| std::cmp::Reverse(groups[i].bounds.area()));
    for i in order {
        if taken[i] || groups[i].bounds.width.max(groups[i].bounds.height) < 28 {
            continue;
        }
        taken[i] = true;
        let mut cluster = vec![i];
        let mut g: Option<Group> = None;
        let mut count = 0;
        while count < cluster.len() && cluster.len() < 12 {
            let k = cluster[count];
            count += 1;
            let a = groups[k].bounds;
            for (j, h) in groups.iter().enumerate() {
                if taken[j] || h.points.len() < 4 {
                    continue;
                }
                let b = h.bounds;
                let dx =
                    a.x.saturating_sub(b.right())
                        .max(b.x.saturating_sub(a.right())) as f32;
                let dy =
                    a.y.saturating_sub(b.bottom())
                        .max(b.y.saturating_sub(a.bottom())) as f32;
                let gap = scale[k].max(scale[j]) * 1.15;
                if dx * dx + dy * dy > gap * gap {
                    continue;
                }
                let current = g.as_ref().unwrap_or(&groups[i]);
                if current.points.len() + h.points.len() > 32768 {
                    continue;
                }
                g = Some(Group::joined(current, h));
                taken[j] = true;
                cluster.push(j);
                if cluster.len() >= 12 {
                    break;
                }
            }
        }
        if let Some(g) = g {
            chains.push(g);
        }
    }
    chains
}
