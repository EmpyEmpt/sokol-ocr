//! Recognize neutral lettering printed over thin, saturated tracks. A mixture
//! of the paper, track and text colors lies in a plane. Remove just the
//! coefficient of the track, preserving antialiased letter edges.
use crate::Frame;

type Color = [u8; 3];
type Vector = [f32; 3];

fn chroma(p: Color) -> u8 {
    p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2])
}
fn delta(a: Color, b: Color) -> Vector {
    std::array::from_fn(|i| f32::from(a[i]) - f32::from(b[i]))
}
fn dot(a: Vector, b: Vector) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[derive(Clone, Copy)]
struct Plane {
    paper: Color,
    route: Vector,
    ink: Vector,
    hue: Vector,
    tone: Vector,
    white: bool,
}

impl Plane {
    fn new(paper: Color, route: Color) -> Option<Self> {
        let white = paper[1] < 128;
        let ink = delta([if white { 255 } else { 0 }; 3], paper);
        let route = delta(route, paper);
        // The inverse of the two-vector Gram matrix gives the coefficients
        // of a measured pixel relative to the local paper color. Nearly
        // parallel colors would amplify noise, so keep those untouched.
        let rr = dot(route, route);
        let ii = dot(ink, ink);
        let ri = dot(route, ink);
        let det = rr * ii - ri * ri;
        if det < 0.03 * rr * ii || rr < 3500. {
            return None;
        }
        let hue = std::array::from_fn(|i| (ii * route[i] - ri * ink[i]) / det);
        let tone = std::array::from_fn(|i| (rr * ink[i] - ri * route[i]) / det);
        Some(Self {
            paper,
            route,
            ink,
            hue,
            tone,
            white,
        })
    }

    fn remove(&self, p: Color) -> Option<(Color, bool, bool)> {
        if chroma(p) < 20 {
            return None;
        }
        // A plausible mixture stays near the paper, track and text triangle.
        // Leave unrelated colors in the same scanline intact.
        let v = delta(p, self.paper);
        let r = dot(v, self.hue);
        let t = dot(v, self.tone);
        if r < 0.055 || t < -0.10 || t + r > 1.17 {
            return None;
        }
        for (i, s) in v.iter().enumerate() {
            if (s - r * self.route[i] - t * self.ink[i]).abs() > 16.0 {
                return None;
            }
        }
        let fixed = std::array::from_fn(|i| (f32::from(p[i]) - r * self.route[i] + 0.5) as u8);
        Some((fixed, r >= 0.65, t >= 0.14 && r >= 0.12))
    }

    fn text(&self, p: Color) -> bool {
        chroma(p) < 40
            && if self.white {
                p[1].saturating_sub(self.paper[1]) >= 80
            } else {
                self.paper[1].saturating_sub(p[1]) >= 80
            }
    }
}

#[derive(Clone, Copy)]
struct Scan<'a> {
    frame: Frame<'a>,
    swap: bool,
}

impl<'a> Scan<'a> {
    fn length(self) -> i32 {
        (if self.swap {
            self.frame.height
        } else {
            self.frame.width
        }) as i32
    }
    fn width(self) -> i32 {
        (if self.swap {
            self.frame.width
        } else {
            self.frame.height
        }) as i32
    }
    fn index(self, u: i32, v: i32) -> usize {
        if self.swap {
            u as usize * self.frame.stride + v as usize * 4
        } else {
            v as usize * self.frame.stride + u as usize * 4
        }
    }
    fn pixel(self, u: i32, v: i32) -> Color {
        let i = self.index(u, v);
        self.frame.pixels[i..i + 3].try_into().unwrap()
    }
    fn pair(self, x: i32, y: i32) -> (i32, i32) {
        if self.swap { (y, x) } else { (x, y) }
    }
    // A cross-section of narrow colored ink with similar paper on both sides.
    fn section(self, x: i32, y: i32) -> Option<(Plane, i32)> {
        let (u, v) = self.pair(x, y);
        let mut a = v;
        let mut b = v;
        let mut peak = self.pixel(u, v);
        while a > 0 && chroma(self.pixel(u, a)) >= 38 {
            a -= 1;
            if v - a > 14 {
                return None;
            }
            let p = self.pixel(u, a);
            if chroma(p) > chroma(peak) {
                peak = p
            }
        }
        while b + 1 < self.width() && chroma(self.pixel(u, b)) >= 38 {
            b += 1;
            if b - a > 15 {
                return None;
            }
            let p = self.pixel(u, b);
            if chroma(p) > chroma(peak) {
                peak = p
            }
        }
        if a < 1 || b + 2 >= self.width() || b - a < 3 {
            return None;
        }
        let l = self.pixel(u, a - 1);
        let r = self.pixel(u, b + 1);
        if chroma(l) > 40 || chroma(r) > 40 || l.iter().zip(r).any(|(a, b)| a.abs_diff(b) > 25) {
            return None;
        }
        let bg = std::array::from_fn(|i| l[i].midpoint(r[i]));
        Some((Plane::new(bg, peak)?, b - a))
    }
}

#[derive(Default)]
struct Track {
    changes: Vec<(usize, Color)>,
    rows: i32,
    dense: i32,
    mixed: i32,
    longest: i32,
    span: i32,
    near: [i32; 2],
}

impl Track {
    fn follows(
        &mut self,
        scan: Scan<'_>,
        plane: Plane,
        x: i32,
        y: i32,
        sign: i32,
        budget: &mut usize,
    ) {
        let (start, v) = scan.pair(x, y);
        let mut u = if sign > 0 { start } else { start - 1 };
        let mut center = v as f32;
        let mut slope = 0.0;
        let mut gap = 1;
        let mut length = 0;
        while u >= 0 && u < scan.length() && *budget > 0 {
            *budget -= 1;
            let guess = (center + slope * gap as f32).round() as i32;
            let range = (8 + gap / 3).min(16);
            let mut first = i32::MAX;
            let mut last = i32::MIN;
            let mut core = false;
            let mut mixed = false;
            let mut nearby = [false; 2];
            let base = self.changes.len();
            for w in (guess - range).max(0)..=(guess + range).min(scan.width() - 1) {
                let p = scan.pixel(u, w);
                if let Some((q, solid, overlap)) = plane.remove(p) {
                    first = first.min(w);
                    last = last.max(w);
                    let (px, py) = scan.pair(u, w);
                    self.changes.push((
                        4 * (py as usize * scan.frame.width as usize + px as usize),
                        q,
                    ));
                    core |= solid;
                    mixed |= overlap;
                } else if plane.text(p) {
                    nearby[usize::from(w > guess)] = true;
                }
            }
            if last != i32::MIN && last - first > 14 {
                self.changes.truncate(base);
                break;
            }
            for (count, seen) in self.near.iter_mut().zip(nearby) {
                *count += i32::from(seen)
            }
            // Letter strokes often have the same color as a plotted line.
            // A route has a continuous, solid cross-section before or
            // after it passes through an annotation.
            let solid = core
                && !mixed
                && last != i32::MIN
                && last - first + 1 == (self.changes.len() - base) as i32;
            length = if solid { length + 1 } else { 0 };
            self.longest = self.longest.max(length);
            if last == i32::MIN {
                gap += 1;
                if gap > 18 {
                    break;
                }
            } else {
                let middle = (first + last) as f32 * 0.5;
                let dx = (middle - center) / (gap as f32);
                slope = (0.7 * slope + 0.3 * dx).clamp(-1.5, 1.5);
                center = middle;
                self.rows += 1;
                self.span += gap;
                self.dense += i32::from(core);
                self.mixed += i32::from(mixed);
                gap = 1;
            }
            u += sign;
        }
    }

    fn valid(&self) -> bool {
        self.rows >= 48
            && self.longest >= 22
            && self.dense * 3 >= self.span * 2
            && self.rows * self.rows >= 8 * self.changes.len() as i32
            && (self.mixed >= 2 || self.near[0].min(self.near[1]) >= 3)
    }
}

pub(crate) fn remove_strokes(frame: Frame<'_>) -> Option<Vec<u8>> {
    if frame.width.min(frame.height) < 24 || frame.bounds().area() > 8 * 1024 * 1024 {
        return None;
    }
    // Bound the search on dense illustrations. Allocate replacement pixels
    // only after a track has enough evidence of contact with text.
    let mut budget = 12_000;
    let mut out: Option<Vec<u8>> = None;
    let width = frame.width as usize;
    let height = frame.height as usize;
    let mut covered = vec![false; width.div_ceil(8) * height.div_ceil(8)];
    let w = width.div_ceil(8);
    let tile = |x: usize, y: usize| (y / 8) * w + (x / 8);
    let mut attempts = 0;
    let direct = Scan { frame, swap: false };
    let across = Scan { frame, swap: true };
    // Deterministic sub-cell jitter avoids missing a thin line parallel
    // to the sampling grid. A successful seed follows the line both ways.
    let mut rng = 7u32;
    const N: usize = 44;
    for j in 0..N {
        for i in 0..N {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            let x = (((i << 8) + ((rng >> 16) & 255) as usize) * width / (N << 8)) as i32;
            let y = (((j << 8) + ((rng >> 24) as usize)) * height / (N << 8)) as i32;
            if covered[tile(x as usize, y as usize)] || chroma(direct.pixel(x, y)) < 76 {
                continue;
            }
            let (scan, plane) = match (direct.section(x, y), across.section(x, y)) {
                (Some((a, m)), Some((_, n))) if m <= n => (direct, a),
                (_, Some((b, _))) => (across, b),
                (Some((a, _)), None) => (direct, a),
                _ => continue,
            };
            let mut track = Track::default();
            for sign in [1, -1] {
                track.follows(scan, plane, x, y, sign, &mut budget);
            }
            for &(idx, _) in &track.changes {
                covered[tile(idx / 4 % width, idx / 4 / width)] = true;
            }
            if track.valid() {
                let paper = out.get_or_insert_with(|| {
                    let mut pixels = Vec::with_capacity(width * height * 4);
                    for y in 0..height {
                        let row = y * frame.stride;
                        pixels.extend_from_slice(&frame.pixels[row..row + 4 * width]);
                    }
                    pixels
                });
                for (idx, q) in track.changes {
                    paper[idx..idx + 3].copy_from_slice(&q);
                }
            }
            attempts += 1;
            if attempts >= 20 || budget == 0 {
                return out;
            }
        }
    }
    out
}
