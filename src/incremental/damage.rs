use super::preflight::{Adaptive, ROWS_PER_MASK};
use crate::{Frame, Line, Rect};

// Bound work on animated, noisy or scrolled frames. Every path still counts
// differing pixels exactly, and broad changes simply get a fresh full read.
const MAX_PATCHES: usize = 96;
const MAX_READS: usize = 4;
// Live frames can also change the alpha mask in four rounded window corners.
const MAX_LIVE_READS: usize = MAX_READS + 4;
const MAX_LIVE_REGIONS: usize = 64;
pub(super) const BLOCK: usize = 32;

// Reduce unequal pixels to a bit for each column. A fixed-size block
// gives the compiler a vectorizable reduction without data-dependent jumps.
fn changed_mask(a: &[[u8; 4]], b: &[[u8; 4]]) -> u32 {
    let mask = |a: &[[u8; 4]], b: &[[u8; 4]]| {
        a.iter()
            .zip(b)
            .enumerate()
            .fold(0u32, |v, (i, (p, q))| v | (u32::from(p != q) << i))
    };
    // Expose the constant length to LLVM except on the final short block.
    if let (Some(a), Some(b)) = (a.first_chunk::<BLOCK>(), b.first_chunk::<BLOCK>()) {
        mask(a, b)
    } else {
        mask(a, b)
    }
}

#[derive(Default)]
pub(super) struct Plan {
    pub changed_pixels: u64,
    pub ignored_pixels: u64,
    pub regions: Vec<Rect>,
    pub replace: Vec<bool>,
    pub damage: Rect,
    targets: Vec<Rect>,
}

impl Plan {
    pub fn full(bounds: Rect, changed_pixels: u64) -> Self {
        Self {
            changed_pixels,
            regions: vec![bounds],
            ..Self::default()
        }
    }

    fn exact(
        frame: Frame<'_>,
        previous: &super::Rows,
        single_line: bool,
        scan: Rect,
        preflight: Option<&mut Adaptive>,
    ) -> Self {
        let bounds = frame.bounds();
        let mut plan = Self::default();
        let mut broad = single_line;
        let x = scan.x as usize;
        let range = x * 4..scan.right() as usize * 4;
        let rows = &previous[scan.y as usize..scan.bottom() as usize];
        let masks = if scan == bounds && !single_line {
            preflight.and_then(|worker| worker.compare(frame, previous))
        } else {
            None
        };
        // Long, solid runs are common above and below text. Check a
        // packed group as one vector reduction when all its rows share
        // the same stored fill. Strided crops stay on the row path.
        for (group, chunk) in rows.chunks(ROWS_PER_MASK).enumerate() {
            let mask = masks.map_or(u16::MAX, |m| {
                m[group].load(std::sync::atomic::Ordering::Acquire)
            });
            if mask == 0 {
                continue;
            }
            let base = scan.y as usize + group * ROWS_PER_MASK;
            let start = base * frame.stride;
            if masks.is_none()
                && range.end == frame.stride
                && x == 0
                && let Some(super::Fill { color, end: 0, .. }) = chunk[0].fill
                && chunk
                    .iter()
                    .all(|r| std::sync::Arc::ptr_eq(&r.bytes, &chunk[0].bytes))
                && super::solid(
                    &frame.pixels[start..start + frame.stride * chunk.len()],
                    color,
                )
            {
                continue;
            }
            for (i, row) in chunk.iter().enumerate() {
                if mask & (1 << i) == 0 {
                    continue;
                }
                let y = base + i;
                let old = &row.bytes[range.clone()];
                let new = &frame.pixels[y * frame.stride..][range.clone()];
                let Some(span) = row.difference(range.start, new) else {
                    continue;
                };
                let x = x + span.start / 4;
                let old = old[span.clone()].as_chunks::<4>().0;
                let new = new[span].as_chunks::<4>().0;
                if broad {
                    plan.changed_pixels +=
                        old.iter().zip(new).filter(|(a, b)| a != b).count() as u64;
                    continue;
                }
                // Skip equal blocks in the few rows that have changed. Keeping
                // separate horizontal runs avoids scanning an entire desktop row
                // for a caret blink or a single counter update.
                for (i, (a, b)) in old.chunks(BLOCK).zip(new.chunks(BLOCK)).enumerate() {
                    if a == b {
                        continue;
                    }
                    let bits = changed_mask(a, b);
                    plan.changed_pixels += u64::from(bits.count_ones());
                    if !broad {
                        let left = bits.trailing_zeros() as usize;
                        let right = BLOCK - bits.leading_zeros() as usize;
                        broad = plan.record(x + i * BLOCK + left, y, right - left, bounds);
                    }
                }
            }
        }
        if broad && plan.changed_pixels != 0 {
            Self::full(bounds, plan.changed_pixels)
        } else {
            plan
        }
    }

    pub fn between(
        frame: Frame<'_>,
        previous: &super::Rows,
        lines: &[Line],
        single_line: bool,
        history: Option<&[Rect]>,
        scan: Rect,
        preflight: Option<&mut Adaptive>,
    ) -> Self {
        let bounds = frame.bounds();
        let mut plan = history
            .and_then(|regions| super::live::damage(frame, previous, regions))
            .unwrap_or_else(|| Self::exact(frame, previous, single_line, scan, preflight));
        if plan.changed_pixels == plan.ignored_pixels || !plan.regions.is_empty() {
            return plan;
        }
        let max_reads = if history.is_some() {
            MAX_LIVE_READS
        } else {
            MAX_READS
        };

        // Only actual damage can invalidate an old line. Do not cascade
        // through a paragraph just because adjacent context margins overlap.
        let patches = plan.targets.len();
        plan.damage = plan
            .targets
            .iter()
            .copied()
            .reduce(union)
            .unwrap_or_default();
        for line in lines {
            let r = line.rect;
            // The new word may be considerably taller than the old text.
            // Allow a word gap at either scale, and room for added marks
            // just above/below the old ink. Layout caps text at 200px.
            let dy = (r.height / 4 + 1).clamp(2, 51);
            let touched = plan.targets[..patches].iter().any(|&p| {
                let height = r.height.max(p.height).min(200);
                let dx = (height * 3 / 2 + 1).max(16);
                p.intersection(expanded(r, dx, dy, bounds)).is_some()
            });
            plan.replace.push(touched);
            if touched {
                plan.targets.push(r);
            }
        }
        // Add whole old lines first. Several distant edits within one line
        // should take one read, even when the fragments outnumber MAX_READS.
        for &target in plan.targets[patches..]
            .iter()
            .chain(&plan.targets[..patches])
        {
            let context = expanded(
                target,
                (target.height * 2).clamp(48, 96),
                (target.height / 2).clamp(24, 48),
                bounds,
            );
            add_region(&mut plan.regions, context);
            if plan.regions.len() > max_reads {
                return Self::full(bounds, plan.changed_pixels);
            }
        }
        for region in &mut plan.regions {
            trim_neighbors(region, &plan.targets, lines, &plan.replace);
        }
        let area: u64 = plan.regions.iter().map(|r| r.area()).sum();
        // A tight field may fit just one line. Keep the actual damage
        // for its template reader even though context fills the image.
        if area * 4 >= bounds.area() * 3 && plan.ignored_pixels == 0 {
            plan.regions = vec![bounds];
            return plan;
        }
        if area * 4 >= bounds.area() * 3
            || (plan.ignored_pixels > 0
                && history.is_some_and(|h| h.len() + plan.regions.len() > MAX_LIVE_REGIONS))
        {
            return Self::full(bounds, plan.changed_pixels);
        }
        plan.regions.sort_unstable_by_key(|r| (r.y, r.x));
        plan
    }

    /// Associate nearby ink runs, including newly appearing text in places
    /// where no old detection exists. Bounding boxes may over-cover, never
    /// under-cover, the set of changed pixels. Return true when the
    /// damage is too broad for further region planning.
    pub(super) fn record(&mut self, x: usize, y: usize, width: usize, bounds: Rect) -> bool {
        let span = Rect::new(x as u32, y as u32, width as u32, 1);
        let neighbor = self.targets.iter_mut().rev().find(|patch| {
            patch.bottom() + 4 >= span.y
                && patch.right() + 32 >= span.x
                && span.right() + 32 >= patch.x
        });
        if let Some(patch) = neighbor {
            *patch = union(*patch, span);
        } else {
            self.targets.push(span);
        }
        self.targets.len() > MAX_PATCHES
            || (self.changed_pixels - self.ignored_pixels) * 3 >= bounds.area()
    }

    pub fn owns(&self, rect: Rect) -> bool {
        self.targets.iter().any(|&p| p.intersection(rect).is_some())
    }

    /// A reader may join text across an unexpectedly large gap. Never
    /// splice a potentially cropped tail onto a cached copy of that line.
    pub fn conflicts(&self, previous: &[Line], fresh: &[Line]) -> bool {
        previous.iter().zip(&self.replace).any(|(old, replace)| {
            !replace
                && fresh.iter().any(|new| {
                    let (a, b) = (old.rect, new.rect);
                    a.intersection(b)
                        .is_some_and(|r| r.height * 2 >= a.height.min(b.height))
                })
        })
    }
}

/// On a menu or in an editor, the margin of one changed row may include
/// several more complete rows. Stop halfway through the gap to a known
/// unchanged neighbor. Never trim a target or its changed pixels.
fn trim_neighbors(region: &mut Rect, targets: &[Rect], lines: &[Line], replace: &[bool]) {
    let Some(core) = targets
        .iter()
        .copied()
        .filter(|&r| r.intersection(*region).is_some())
        .reduce(union)
    else {
        return;
    };
    let (mut top, mut bottom) = (region.y, region.bottom());
    for (line, changed) in lines.iter().zip(replace) {
        let r = line.rect;
        if *changed || r.intersection(*region).is_none() {
            continue;
        }
        if r.bottom() + 2 <= core.y {
            top = top.max(r.bottom().midpoint(core.y));
        } else if core.bottom() + 2 <= r.y {
            bottom = bottom.min(core.bottom().midpoint(r.y));
        }
    }
    if bottom - top >= 16 {
        region.y = top;
        region.height = bottom - top;
    }
}

/// Keep reads disjoint to avoid duplicate observations. Combine nearby
/// regions when the gap costs less than another small recognition request.
fn add_region(regions: &mut Vec<Rect>, mut next: Rect) {
    const JOIN_COST: u64 = 128 * 128;
    let mut i = 0;
    while i < regions.len() {
        let existing = regions[i];
        let joined = union(next, existing);
        if next.intersection(existing).is_some()
            || joined.area() <= next.area() + existing.area() + JOIN_COST
        {
            next = joined;
            regions.swap_remove(i);
            i = 0;
        } else {
            i += 1;
        }
    }
    regions.push(next);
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

fn expanded(r: Rect, dx: u32, dy: u32, bounds: Rect) -> Rect {
    let x = r.x.saturating_sub(dx);
    let y = r.y.saturating_sub(dy);
    Rect::new(
        x,
        y,
        (r.right() + dx).min(bounds.width) - x,
        (r.bottom() + dy).min(bounds.height) - y,
    )
}
