//! Closed paper contour. The four sides determine a projective map;
//! residual variation of the long edges accounts for mild folds.
use crate::{Frame, Rect};

#[derive(Clone, Copy, Debug, Default)]
struct Point {
    x: f32,
    y: f32,
}

struct Edge {
    points: Vec<Point>,
    brighter: bool,
    radius: f32,
    straight: Option<(f32, f32)>,
}

impl Edge {
    fn trace(frame: Frame<'_>, across: bool, reverse: bool) -> Option<Self> {
        Self::scan(frame, across, reverse, 9).or_else(|| Self::scan(frame, across, reverse, 4))
    }
    fn scan(frame: Frame<'_>, across: bool, reverse: bool, level: i32) -> Option<Self> {
        let (width, height) = if across {
            (frame.width, frame.height)
        } else {
            (frame.height, frame.width)
        };
        let mut samples = Vec::new();
        const N: u32 = 96;
        for i in 0..N {
            let x = (width * (2 * i + 1)) / (2 * N);
            let at = |y: u32| {
                let y = if reverse { height - 1 - y } else { y };
                let (u, v) = if across { (x, y) } else { (y, x) };
                frame.pixels[v as usize * frame.stride + u as usize * 4 + 1] as i32
            };
            for y in (4..height / 3).step_by(2) {
                let a = at(y - 3);
                let b = at(y + 2);
                if (b - a).abs() < level - 1 {
                    continue;
                }
                let c = at(y - 2);
                let d = at(y + 3);
                let left = a + c;
                let right = b + d;
                if (right - left).abs() < 2 * level || (a - c).abs() > 8 || (b - d).abs() > 10 {
                    continue;
                }
                let sign = (right - left).signum();
                if (at(y + 5) * 2 - left) * sign < level + 2 {
                    continue;
                }
                let mid = (left + right) as f32 * 0.25;
                let mut v = y as f32;
                for k in y - 3..y + 2 {
                    let p = at(k) as f32;
                    let q = at(k + 1) as f32;
                    if (p - mid) * (q - mid) <= 0. && p != q {
                        v = k as f32 + 0.5 + (mid - p) / (q - p);
                        break;
                    }
                }
                if v >= height as f32 * 0.010 {
                    let p = Point {
                        x: x as f32 + 0.5,
                        y: if reverse { height as f32 - v } else { v },
                    };
                    samples.push((p, sign > 0));
                }
                break;
            }
        }
        let brighter = samples.iter().filter(|s| s.1).count() * 2 >= samples.len();
        let candidates: Vec<_> = samples
            .into_iter()
            .filter_map(|(p, sign)| (sign == brighter).then_some(p))
            .collect();
        let mut points = Vec::new();
        let radius = width as f32 * 0.055;
        for &p in &candidates {
            let count = candidates
                .iter()
                .filter(|q| {
                    let dx = (q.x - p.x).abs();
                    dx <= radius && (q.y - p.y).abs() <= 0.32 * dx + 1.5
                })
                .count();
            if count >= 4 {
                points.push(p);
            }
        }
        // A ray may see a letter or a speck before reaching the edge.
        // Keep the longest coherent boundary instead of extrapolating it.
        let mut lengths = vec![1usize; points.len()];
        let mut prev = vec![0usize; points.len()];
        for (i, p) in points.iter().enumerate() {
            prev[i] = i;
            for j in (0..i).rev() {
                let dx = p.x - points[j].x;
                if dx > width as f32 * 0.14 {
                    break;
                }
                if (p.y - points[j].y).abs() <= 0.38 * dx + 2. && lengths[j] + 1 > lengths[i] {
                    lengths[i] = lengths[j] + 1;
                    prev[i] = j;
                }
            }
        }
        let mut end = lengths.iter().enumerate().max_by_key(|(_, n)| *n)?.0;
        if lengths[end] < N as usize * 2 / 5 {
            return None;
        }
        let mut kept = Vec::new();
        loop {
            kept.push(points[end]);
            if prev[end] == end {
                break;
            }
            end = prev[end];
        }
        kept.reverse();
        let points = kept;
        if points.last()?.x - points[0].x < 0.49 * width as f32 {
            return None;
        }
        let straight = if level < 8 { Self::line(&points) } else { None };
        Some(Self {
            straight,
            points,
            brighter,
            radius,
        })
    }

    // Measure straight edges globally so local JPEG ringing or one dirty
    // corner cannot steer a whole row. Retain the local fit for real folds.
    fn line(points: &[Point]) -> Option<(f32, f32)> {
        let half = points.len() / 2;
        let mut slopes: Vec<_> = points
            .iter()
            .zip(&points[half..])
            .map(|(a, b)| (b.y - a.y) / (b.x - a.x))
            .collect();
        let n = slopes.len();
        let slope = *slopes.select_nth_unstable_by(n / 2, f32::total_cmp).1;
        let mut intercepts: Vec<_> = points.iter().map(|p| p.y - slope * p.x).collect();
        let bias = *intercepts.select_nth_unstable_by(half, f32::total_cmp).1;
        let mut n = 0;
        let (mut sx, mut sy, mut xx, mut xy) = (0., 0., 0., 0.);
        for p in points
            .iter()
            .filter(|p| (p.y - bias - slope * p.x).abs() <= 1.6)
        {
            n += 1;
            sx += p.x;
            sy += p.y;
            xx += p.x * p.x;
            xy += p.x * p.y;
        }
        if n * 5 < points.len() * 4 {
            return None;
        }
        let count = n as f32;
        let slope = ((count * xy - sx * sy) / (count * xx - sx * sx).max(1.)).clamp(-0.4, 0.4);
        Some(((sy - slope * sx) / count, slope))
    }

    fn at(&self, x: f32) -> f32 {
        if let Some((bias, slope)) = self.straight {
            return bias + x * slope;
        }
        let center = x.clamp(self.points[0].x, self.points.last().unwrap().x);
        let mut count = 0.;
        let mut sx = 0.;
        let mut sy = 0.;
        let mut xy = 0.;
        let mut xx = 0.;
        for p in &self.points {
            let dx = p.x - center;
            let w = (1. - (dx / self.radius).abs()).max(0.);
            sx += dx * w;
            sy += p.y * w;
            xy += dx * p.y * w;
            xx += dx * dx * w;
            count += w;
        }
        if count <= 0.1 {
            return self.points[self.points.len() / 2].y;
        }
        let slope = ((xy * count - sx * sy) / (xx * count - sx * sx).max(0.01)).clamp(-0.4, 0.4);
        (sy - slope * sx) / count + slope * (x - center)
    }

    // A picture frame, ruled cell, or colored panel can also look like a
    // sheet. Leave the input intact if the exterior contains discernible ink.
    fn empty_margin(
        &self,
        frame: Frame<'_>,
        across: bool,
        reverse: bool,
        start: f32,
        end: f32,
    ) -> bool {
        let span = end - start;
        let height = if across { frame.height } else { frame.width };
        let mut occupied = 0;
        for i in 1..160 {
            let x = start + i as f32 * span / 160.;
            let at = |y: u32| {
                let y = if reverse { height - 1 - y } else { y };
                let (u, v) = if across { (x as u32, y) } else { (y, x as u32) };
                frame.pixels[v as usize * frame.stride + u as usize * 4 + 1]
            };
            let edge = self.at(x);
            let stop = if reverse { height as f32 - edge } else { edge };
            let mut last = at(0);
            let mut edges = 0;
            for y in 1..((stop - 7.) as u32).min(height) {
                let value = at(y);
                if value.abs_diff(last) >= 28 {
                    edges += 1;
                    if edges >= 2 {
                        occupied += 1;
                        break;
                    }
                }
                last = value;
            }
            if occupied >= 3 {
                return false;
            }
        }
        true
    }

    fn corner(&self, side: &Self, y0: f32) -> Point {
        let mut p = Point { x: 0., y: y0 };
        for _ in 0..4 {
            p.x = side.at(p.y);
            p.y = self.at(p.x);
        }
        p
    }
}

struct Sample {
    x: f32,
    y: f32,
    w: f32,
    start: f32,
    change: f32,
}

pub(super) struct Sheet {
    pub(super) width: u32,
    pub(super) height: u32,
    bounds: Rect,
    columns: Vec<Sample>,
    dx: f32,
    dy: f32,
    dw: f32,
}

impl Sheet {
    pub(super) fn find(frame: Frame<'_>) -> Option<Self> {
        if frame.width < 256 || frame.height < 256 || frame.bounds().area() > 12 * 1024 * 1024 {
            return None;
        }
        let top = Edge::trace(frame, true, false)?;
        let bottom = Edge::trace(frame, true, true)?;
        let left = Edge::trace(frame, false, false)?;
        let right = Edge::trace(frame, false, true)?;
        if [bottom.brighter, left.brighter, right.brighter]
            .iter()
            .any(|&v| v != top.brighter)
        {
            return None;
        }
        let w = frame.width as f32;
        let h = frame.height as f32;
        let a = top.corner(&left, 0.);
        let b = top.corner(&right, 0.);
        let c = bottom.corner(&right, h);
        let d = bottom.corner(&left, h);
        let corners = [a, b, c, d];
        if corners
            .iter()
            .any(|p| p.x < 1. || p.y < 1. || p.x >= w - 1. || p.y >= h - 1.)
            || (b.x - a.x).min(c.x - d.x) < 0.48 * w
            || (d.y - a.y).min(c.y - b.y) < 0.48 * h
            // A flat axis-aligned surround is more likely a panel than a tilted page.
            || (a.x - d.x).abs().max((b.x - c.x).abs()) < 0.005 * h
            || !top.empty_margin(frame, true, false, a.x, b.x)
            || !bottom.empty_margin(frame, true, true, d.x, c.x)
            || !left.empty_margin(frame, false, false, a.y, d.y)
            || !right.empty_margin(frame, false, true, b.y, c.y)
        {
            return None;
        }
        let dx1 = b.x - c.x;
        let dx2 = d.x - c.x;
        let dx3 = a.x - b.x + c.x - d.x;
        let dy1 = b.y - c.y;
        let dy2 = d.y - c.y;
        let dy3 = a.y - b.y + c.y - d.y;
        let determinant = dx1 * dy2 - dx2 * dy1;
        if determinant.abs() < 1. {
            return None;
        }
        let g = (dx3 * dy2 - dx2 * dy3) / determinant;
        let k = (dx1 * dy3 - dx3 * dy1) / determinant;
        if g.abs() + k.abs() > 0.55 {
            return None;
        }
        let dist = |a: Point, b: Point| (a.x - b.x).hypot(a.y - b.y);
        let w0 = dist(a, b);
        let w1 = dist(c, d);
        let h0 = dist(a, d);
        let h1 = dist(b, c);
        let width = (w0.max(w1).ceil() as u32).max(1);
        let height = (h0.max(h1).ceil() as u32).max(1);
        if u64::from(width) * u64::from(height) > 14 * 1024 * 1024
            || width > 65535
            || height > 65535
        {
            return None;
        }
        let du = (b.x * (1. + g) - a.x, b.y * (1. + g) - a.y);
        let dx = d.x * (1. + k) - a.x;
        let dy = d.y * (1. + k) - a.y;
        let mut sheet = Self {
            width,
            height,
            bounds: frame.bounds(),
            columns: Vec::new(),
            dx,
            dy,
            dw: k,
        };
        let sample = |u: f32| {
            let x = a.x + u * du.0;
            let y = a.y + u * du.1;
            let w = 1. + u * g;
            let start = top.at(x / w) - y / w;
            let end = bottom.at((x + dx) / (w + k)) - (y + dy) / (w + k);
            Sample {
                x,
                y,
                w,
                start,
                change: end - start,
            }
        };
        // Preserve the original pixels for large type. Resolve tiny print
        // inside the inverse map itself, keeping the expanded raster under
        // 3.2 megapixels and avoiding a second interpolation.
        if width.max(height) < 4096 && u64::from(width) * u64::from(height) <= 2 * 1024 * 1024 {
            let pitch = sheet.text_height(frame, &sample);
            let area = width * height;
            let scale = match pitch {
                3..=9 if area <= 800 * 1024 => 2.,
                3..=14 if area <= 1450 * 1024 => 1.5,
                3..=14 => 1.25,
                _ => 1.,
            };
            sheet.width = (width as f32 * scale) as u32;
            sheet.height = (height as f32 * scale) as u32;
        }
        let mut bend = 0f32;
        sheet.columns.reserve(sheet.width as usize);
        for i in 0..sheet.width {
            let s = sample((i as f32 + 0.5) / sheet.width as f32);
            bend = bend.max(s.start.abs()).max((s.start + s.change).abs());
            sheet.columns.push(s);
        }
        if bend > 0.08 * h
            || (bend < 1.5 && (a.y - b.y).abs().max((c.y - d.y).abs()) < 2. && (w0 - w1).abs() < 2.)
        {
            return None;
        }
        Some(sheet)
    }

    // Probe a sparse set of camera rays, recording the lengths of vertical
    // contrast runs. The median distinguishes tiny body copy from large titles.
    fn text_height(&self, frame: Frame<'_>, sample: &impl Fn(f32) -> Sample) -> usize {
        let mut hist = [0u32; 41];
        for i in 0..24 {
            let col = sample((2 * i + 1) as f32 / 48.);
            let mut first = 0;
            let mut last = 0;
            let mut n = 0;
            for y in 0..self.height {
                let p = self.map(&col, (y as f32 + 0.5) / self.height as f32);
                let x = (p.x as u32).clamp(12, frame.width - 13) as usize;
                let row = (p.y as u32).min(frame.height - 1) as usize;
                let at = row * frame.stride + 4 * (x - 12) + 1;
                let slice = &frame.pixels[at..at + 96];
                let mut low = 255;
                let mut high = 0;
                for &v in slice.iter().step_by(12) {
                    low = low.min(v);
                    high = high.max(v);
                }
                if high - low > 37 {
                    if n == 0 {
                        first = y;
                    }
                    last = y;
                    n += 1;
                } else if n > 0 && y > last + 1 {
                    if n >= 3 {
                        hist[(1 + last - first).min(40) as usize] += 1;
                    }
                    n = 0;
                }
            }
        }
        let count = hist.iter().sum::<u32>();
        if count < 60 {
            return 0;
        }
        let mut n = 0;
        for (i, &v) in hist.iter().enumerate() {
            n += v;
            if n * 2 >= count {
                return i;
            }
        }
        0
    }
    fn map(&self, s: &Sample, v: f32) -> Point {
        let scale = 1. / (s.w + self.dw * v);
        Point {
            x: (s.x + self.dx * v) * scale,
            y: (s.y + self.dy * v) * scale + s.start + s.change * v,
        }
    }
    pub(super) fn pixels(&self, frame: Frame<'_>) -> Vec<u8> {
        let mut pixels = vec![0u8; self.width as usize * self.height as usize * 4];
        for (i, row) in pixels.chunks_exact_mut(self.width as usize * 4).enumerate() {
            let v = (i as f32 + 0.5) / self.height as f32;
            for (dst, s) in row.as_chunks_mut::<4>().0.iter_mut().zip(&self.columns) {
                let p = self.map(s, v);
                let x = (p.x - 0.5).clamp(0., (frame.width - 1) as f32);
                let y = (p.y - 0.5).clamp(0., (frame.height - 1) as f32);
                let col = (x as u32).min(frame.width - 2);
                let row = (y as u32).min(frame.height - 2);
                let u = ((x - col as f32) * 256.) as u32;
                let t = ((y - row as f32) * 256.) as u32;
                let start = row as usize * frame.stride + col as usize * 4;
                let read = |index: usize| {
                    u32::from_ne_bytes(frame.pixels[index..index + 4].try_into().unwrap())
                };
                let blend = |a: u32, b: u32, t: u32| {
                    let mix = |a: u32, b: u32| {
                        let mask = 0x00ff00ff;
                        (((a & mask) * (256 - t) + (b & mask) * t + 0x00800080) >> 8) & mask
                    };
                    mix(a, b) | (mix(a >> 8, b >> 8) << 8)
                };
                let pair = |i| blend(read(i), read(i + 4), u);
                *dst = blend(pair(start), pair(start + frame.stride), t).to_ne_bytes();
            }
        }
        super::lighting::level(&mut pixels, self.width as usize);
        pixels
    }
    pub(super) fn original(&self, r: Rect) -> Rect {
        let Some(r) = r.intersection(Rect::new(0, 0, self.width, self.height)) else {
            return Rect::default();
        };
        let mut lo = Point {
            x: f32::MAX,
            y: f32::MAX,
        };
        let mut hi = Point::default();
        for s in &self.columns[r.x as usize..r.right() as usize] {
            for y in [r.y, r.bottom()] {
                let p = self.map(s, y as f32 / self.height as f32);
                lo.x = lo.x.min(p.x);
                lo.y = lo.y.min(p.y);
                hi.x = hi.x.max(p.x);
                hi.y = hi.y.max(p.y);
            }
        }
        let x = (lo.x - 0.5).floor() as u32;
        let y = lo.y.floor() as u32;
        let end = ((hi.x + 0.5).ceil() as u32).min(self.bounds.width);
        let bottom = (hi.y.ceil() as u32).min(self.bounds.height);
        Rect::new(x, y, end.saturating_sub(x), bottom.saturating_sub(y))
    }
}
