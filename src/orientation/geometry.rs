//! Group nearby contours before estimating an independent baseline for each label.
//! A contour may cover one stroke, a letter, or a complete word at small sizes.
use super::edges;
use crate::Rect;

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Point(pub f32, pub f32);

impl Point {
    pub fn dot(self, p: Self) -> f32 {
        self.0 * p.0 + self.1 * p.1
    }
    pub fn normal(self) -> Self {
        Self(-self.1, self.0)
    }
    pub fn times(self, v: f32) -> Self {
        Self(self.0 * v, self.1 * v)
    }
    pub fn center(r: Rect) -> Self {
        Self(
            (r.x + r.right()) as f32 * 0.5,
            (r.y + r.bottom()) as f32 * 0.5,
        )
    }
}
impl std::ops::Add for Point {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self(self.0 + b.0, self.1 + b.1)
    }
}
impl std::ops::Sub for Point {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self(self.0 - b.0, self.1 - b.1)
    }
}

pub(super) fn union(a: Rect, b: Rect) -> Rect {
    let x = a.x.min(b.x);
    let y = a.y.min(b.y);
    Rect::new(
        x,
        y,
        a.right().max(b.right()) - x,
        a.bottom().max(b.bottom()) - y,
    )
}

pub(super) struct Group {
    pub bounds: Rect,

    ink: usize,
    pub(super) points: Vec<Point>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Axis {
    pub center: Point,
    pub unit: Point,
    pub width: f32,
    pub height: f32,
}

fn extent(points: &[Point], unit: Point) -> (f32, f32) {
    points
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &p| {
            let v = p.dot(unit);
            (lo.min(v), hi.max(v))
        })
}

pub(super) fn project(points: &[Point], unit: Point) -> Axis {
    let (a, b) = extent(points, unit);
    let (c, d) = extent(points, unit.normal());
    let center = unit.times((a + b) * 0.5) + unit.normal().times((c + d) * 0.5);
    Axis {
        center,
        unit,
        width: b - a,
        height: d - c,
    }
}

pub(super) fn principal(points: &[Point]) -> Axis {
    let mean = points
        .iter()
        .fold(Point::default(), |a, &p| a + p)
        .times(1.0 / points.len() as f32);
    let (mut xx, mut xy, mut yy) = (0., 0., 0.);
    for &p in points {
        let Point(x, y) = p - mean;
        xx += x * x;
        xy += x * y;
        yy += y * y;
    }
    let (s, c) = (0.5 * (2.0 * xy).atan2(xx - yy)).sin_cos();
    project(points, Point(c, s))
}

impl Group {
    pub(super) fn joined(a: &Self, b: &Self) -> Self {
        Self {
            bounds: union(a.bounds, b.bounds),
            ink: a.ink + b.ink,
            points: a.points.iter().chain(&b.points).copied().collect(),
        }
    }
    pub(super) fn dense(&self) -> bool {
        self.ink as u64 * 5 >= self.bounds.area() && self.ink >= 5 * self.bounds.width as usize
    }

    // Refine the direction from the second moments by minimizing the strip
    // enclosing the ink. Always include the exact axes to avoid resampling
    // straight text, especially compressed 90 degree chart labels.
    pub fn axis(&self) -> Option<Axis> {
        let rough = principal(&self.points);
        if rough.width < 14. || rough.width < rough.height * 1.6 {
            return None;
        }
        let theta = rough.unit.1.atan2(rough.unit.0);
        let mut unit = if rough.unit.0 > rough.unit.1.abs() {
            Point(1., 0.)
        } else {
            Point(0., 1.)
        };
        let (a, b) = extent(&self.points, unit.normal());
        let mut best = b - a;
        for i in -18..=18 {
            let (s, c) = (theta + f32::to_radians(i as f32 * 0.5)).sin_cos();
            let (a, b) = extent(&self.points, Point(-s, c));
            if b - a + 0.05 < best {
                best = b - a;
                unit = Point(c, s);
            }
        }
        if unit.0.abs() < 0.065 && (self.bounds.width as f32) < best * 1.3 {
            unit = Point(0., 1.);
        }
        let axis = project(&self.points, unit);
        // Short labels such as a pair of square characters have little
        // elongation. Require denser strokes and a clear tilt for those.
        // Long, widely spaced vertical columns have fewer edge pixels
        // per unit length than words set on a continuous baseline.
        (axis.height >= 6.
            && axis.height <= 144.
            && (axis.width >= 2.6 * axis.height
                || (axis.width >= 1.8 * axis.height
                    && axis.unit.1.abs() > 0.2
                    && self.ink as f32 >= 4.0 * axis.width))
            && axis.width <= 40. * axis.height
            && axis.width <= 2048.
            && (self.ink as f32 >= 2.5 * axis.width
                || (axis.unit.0.abs() < 0.05
                    && axis.width >= axis.height * 6.
                    && self.ink as f32 >= 1.65 * axis.width)))
            .then_some(axis)
    }
}

struct Piece {
    bounds: Rect,
    axis: Axis,
    scale: f32,
    points: Vec<Point>,
    parent: usize,
    ink: usize,
}

#[derive(Clone, Copy)]
struct Gap {
    // Distance between centers, including the glyphs themselves.
    vertical: f32,
    word_space: bool,
}

impl Piece {
    fn new(contour: edges::Contour, parent: usize) -> Option<Self> {
        let edges::Contour {
            bounds: r,
            points,
            ink,
        } = contour;
        let axis = principal(&points);
        if axis.height < 1. || axis.width > 40. * axis.height {
            return None;
        }
        // Ignore elongated empty frames such as outlined UI controls.
        if axis.width > 2. * axis.height
            && (axis.height > 18. || axis.width > 7. * axis.height)
            && points
                .iter()
                .filter(|&&p| (p - axis.center).dot(axis.unit.normal()).abs() < axis.height * 0.25)
                .count()
                * 5
                < points.len()
        {
            return None;
        }
        let scale = if axis.width < axis.height * 1.65 {
            axis.width
        } else {
            axis.height
        };
        Some(Self {
            bounds: r,
            axis,
            scale,
            points,
            parent,
            ink,
        })
    }

    fn gap(&self, b: &Piece) -> Option<Gap> {
        let h = self.scale.max(b.scale);
        let a = self.bounds;
        let r = b.bounds;
        let dx =
            a.x.saturating_sub(r.right())
                .max(r.x.saturating_sub(a.right())) as f32;
        let dy =
            a.y.saturating_sub(r.bottom())
                .max(r.y.saturating_sub(a.bottom())) as f32;
        if a.intersection(r)
            .is_some_and(|v| v.area() * 4 > 3 * a.area().min(r.area()))
        {
            return None;
        }
        // Vertically set glyphs often have wider gaps than horizontal
        // text, but should have nearly coincident center columns.
        if a.width * 5 <= 6 * a.height
            && r.width * 5 <= 6 * r.height
            && a.height.max(r.height) <= 2 * a.height.min(r.height)
            && (Point::center(a).0 - Point::center(r).0).abs()
                < 0.22 * a.height.max(r.height) as f32
            && dy < 4.5 * a.height.max(r.height) as f32
        {
            return Some(Gap {
                vertical: (Point::center(a).1 - Point::center(r).1).abs(),
                word_space: dy > 2.05 * a.height.max(r.height) as f32,
            });
        }
        if dx > h * 1.05 || dy > h * 1.15 {
            return None;
        }
        if self.scale.min(b.scale) * 3. < h && self.axis.width.min(b.axis.width) < h * 0.45 {
            return None;
        }
        let delta = b.axis.center - self.axis.center;
        for p in [self, b] {
            if p.axis.width > 2.5 * p.axis.height
                && p.axis.height >= 5.
                && p.axis.height >= h * 0.5
                && p.axis.width > 1.8 * h
                && delta.dot(p.axis.unit.normal()).abs()
                    > h * 0.75 + 0.15 * delta.dot(p.axis.unit).abs()
            {
                return None;
            }
        }
        Some(Gap {
            vertical: (Point::center(a).1 - Point::center(r).1).abs(),
            word_space: false,
        })
    }
}

// Connect tight neighbors first. Once an axis emerges, do not let an
// accidental contact between the ends of two lines fuse the entire pair.
#[derive(Clone, Copy)]
struct Chain {
    largest_step: f32,
    a: Point,
    b: Point,
    scale: f32,
}
impl Chain {
    fn new(p: &Piece) -> Self {
        let d = if p.axis.width > 2.5 * p.axis.height && p.axis.height > 6. {
            p.axis.unit.times(p.axis.width * 0.5)
        } else {
            Point::default()
        };
        Self {
            largest_step: 0.0,
            a: p.axis.center - d,
            b: p.axis.center + d,
            scale: p.scale,
        }
    }
    fn contains(self, other: Self) -> bool {
        let v = self.b - self.a;
        let length = v.dot(v).sqrt();
        let h = self.scale.max(other.scale);
        if length < 2.1 * h {
            return true;
        }
        let u = v.times(1. / length);
        [other.a, other.b].iter().all(|&p| {
            let d = p - (self.a + self.b).times(0.5);
            d.dot(u.normal()).abs() < h * 0.74 + d.dot(u).abs() * 0.16
        })
    }
    // Both sides of a putative word space must already show compatible
    // vertical spacing. This keeps neighboring rows of controls separate.
    fn bridges(self, other: Self, gap: f32) -> bool {
        let step = |chain: Self| {
            let d = chain.a - chain.b;
            (d.0.abs() < chain.scale * 0.5 && d.1.abs() > chain.scale).then_some(chain.largest_step)
        };
        let (Some(a), Some(b)) = (step(self), step(other)) else {
            return false;
        };
        let lower = a.min(b);
        let upper = a.max(b);
        upper <= lower * 1.35 && gap >= 1.35 * upper && gap <= 2.5 * lower
    }

    fn merged(self, other: Self, gap: Gap) -> Self {
        let mut out = self;
        out.largest_step = self.largest_step.max(other.largest_step);
        if !gap.word_space {
            out.largest_step = out.largest_step.max(gap.vertical);
        }
        out.scale = self.scale.max(other.scale);
        let mut l = 0.;
        let points = [self.a, self.b, other.a, other.b];
        for i in 0..3 {
            for j in i + 1..4 {
                let d = points[j] - points[i];
                let len = d.dot(d);
                if len > l {
                    l = len;
                    out.a = points[i];
                    out.b = points[j];
                }
            }
        }
        out
    }
}

fn root(pieces: &mut [Piece], mut i: usize) -> usize {
    while pieces[i].parent != i {
        pieces[i].parent = pieces[pieces[i].parent].parent;
        i = pieces[i].parent;
    }
    i
}

pub(super) fn groups(mut boxes: Vec<edges::Contour>) -> Vec<Group> {
    boxes.sort_unstable_by_key(|c| (c.bounds.x, c.bounds.y));
    let mut pieces = Vec::new();
    for c in boxes {
        let Some(p) = Piece::new(c, pieces.len()) else {
            continue;
        };
        if p.scale > 144. || (p.ink as f32) < 3.0 * p.axis.width && p.axis.width > 64. {
            continue;
        }
        pieces.push(p);
        if pieces.len() >= 4096 {
            break;
        }
    }
    let mut links = Vec::new();
    let mut chains = pieces.iter().map(Chain::new).collect::<Vec<_>>();
    'scan: for i in 0..pieces.len() {
        for j in i + 1..pieces.len() {
            if pieces[j].bounds.x > pieces[i].bounds.right() + 144 {
                break;
            }
            if let Some(gap) = pieces[i].gap(&pieces[j]) {
                let d = pieces[i].axis.center - pieces[j].axis.center;
                let scale = pieces[i].scale.max(pieces[j].scale);
                links.push((d.dot(d) / (scale * scale), i, j, gap));
                if links.len() >= 65536 {
                    break 'scan;
                }
            }
        }
    }
    links.sort_unstable_by(|a, b| {
        a.3.word_space
            .cmp(&b.3.word_space)
            .then_with(|| a.0.total_cmp(&b.0))
    });
    for (_, i, j, gap) in links {
        let a = root(&mut pieces, i);
        let b = root(&mut pieces, j);
        if gap.word_space && !chains[a].bridges(chains[b], gap.vertical) {
            continue;
        }
        if a != b && chains[a].contains(chains[b]) && chains[b].contains(chains[a]) {
            pieces[b].parent = a;
            chains[a] = chains[a].merged(chains[b], gap);
        }
    }
    let mut groups = Vec::new();
    let mut group_ids = vec![None; pieces.len()];
    for i in 0..pieces.len() {
        let j = root(&mut pieces, i);
        let group = &mut pieces[j];
        let id = group_ids[j].get_or_insert_with(|| {
            groups.push(Group {
                bounds: group.bounds,
                points: Vec::new(),
                ink: 0,
            });
            groups.len() - 1
        });
        let dst = &mut groups[*id];

        dst.ink += pieces[i].ink;
        dst.bounds = union(dst.bounds, pieces[i].bounds);
        dst.points.append(&mut pieces[i].points);
    }
    groups
}
