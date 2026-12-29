//! Optional row preflight for large frames. A worker only compares immutable
//! pixels. The caller still plans all edits in display order and performs OCR.

use super::{Frame, Rect, Rows};
use std::sync::atomic::{AtomicU16, Ordering};
use std::time::{Duration, Instant};

pub(super) const ROWS_PER_MASK: usize = u16::BITS as usize;
const PERIOD: u8 = 64;
const SAMPLES: u8 = 3;

#[derive(Default)]
pub(super) struct Adaptive {
    bounds: Rect,
    masks: Vec<AtomicU16>,
    serial: Duration,
    remaining: u8,
    misses: u8,
    samples: u8,
    cooldown: u16,
    penalty: u8,
}

fn mark(frame: Frame<'_>, rows: &Rows, first: usize, masks: &[AtomicU16]) {
    let n = frame.width as usize * 4;
    for (group, mask) in masks.iter().enumerate() {
        let start = (first + group) * ROWS_PER_MASK;
        let end = (start + ROWS_PER_MASK).min(rows.len());
        let mut bits = 0u16;
        for (i, row) in rows[start..end].iter().enumerate() {
            let at = (start + i) * frame.stride;
            if row.difference(0, &frame.pixels[at..at + n]).is_some() {
                bits |= 1 << i;
            }
        }
        mask.store(bits, Ordering::Release);
    }
}

impl Adaptive {
    fn pause(&mut self) {
        self.remaining = 0;
        self.samples = 0;
        self.cooldown = u16::from(PERIOD) << self.penalty;
        self.penalty = (self.penalty + 1).min(2);
    }

    pub(super) fn compare(&mut self, frame: Frame<'_>, rows: &Rows) -> Option<&[AtomicU16]> {
        // Leave small scans to the ordinary inline loop. Never borrow a
        // response time from a previous window size for a new frame.
        let bounds = frame.bounds();
        if self.bounds != bounds {
            *self = Self {
                bounds,
                ..Self::default()
            };
        }
        if bounds.area() < 1024 * 1024 || rows.len() < 128 {
            return None;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return None;
        }

        self.masks
            .resize_with(rows.len().div_ceil(ROWS_PER_MASK), AtomicU16::default);
        let start = Instant::now();
        if self.remaining == 0 {
            // A single descheduled comparison would exaggerate the benefit
            // of a worker. Use the fastest of three serial observations.
            mark(frame, rows, 0, &self.masks);
            let elapsed = start.elapsed();
            if self.samples == 0 || elapsed < self.serial {
                self.serial = elapsed;
            }
            self.samples += 1;
            if self.samples >= SAMPLES {
                self.samples = 0;
                self.remaining = PERIOD;
                self.misses = 0;
            }
        } else {
            if !parallel(frame, rows, &self.masks) {
                self.pause();
                return None;
            }
            self.remaining -= 1;
            // Small savings can disappear into a second pass over changed
            // rows. Back off after two consecutive slow or marginal scans.
            if start.elapsed() >= self.serial - self.serial / 8 {
                self.misses += 1;
                if self.misses >= 2 {
                    self.pause();
                }
            } else {
                self.misses = 0;
                if self.remaining == 0 {
                    self.penalty = 0;
                }
            }
        }
        let count = self
            .masks
            .iter()
            .map(|m| m.load(Ordering::Acquire).count_ones() as usize)
            .sum::<usize>();
        if count * 4 > rows.len() {
            self.pause();
        }
        Some(&self.masks)
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn parallel(_: Frame<'_>, _: &Rows, _: &[AtomicU16]) -> bool {
    false
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn parallel(frame: Frame<'_>, rows: &Rows, masks: &[AtomicU16]) -> bool {
    use std::{ffi::c_void, sync::atomic::AtomicBool};
    unsafe extern "C" {
        fn dispatch_apply_f(
            count: usize,
            queue: *mut c_void,
            context: *mut c_void,
            task: extern "C" fn(*mut c_void, usize),
        );
    }

    struct Scan<'a> {
        frame: Frame<'a>,
        rows: &'a Rows,
        masks: &'a [AtomicU16],
        stride: usize,
        failed: AtomicBool,
    }

    extern "C" fn task(raw: *mut c_void, i: usize) {
        // SAFETY: parallel passes a shared Scan that lives until every task
        // has returned. This callback only writes to the atomic fields.
        let scan = unsafe { &*raw.cast::<Scan<'_>>() };
        if std::panic::catch_unwind(|| {
            let first = i * scan.stride;
            let end = (first + scan.stride).min(scan.masks.len());
            mark(scan.frame, scan.rows, first, &scan.masks[first..end]);
        })
        .is_err()
        {
            scan.failed.store(true, Ordering::Release);
        }
    }

    let scan = Scan {
        frame,
        rows,
        masks,
        stride: masks.len().div_ceil(4),
        failed: AtomicBool::new(false),
    };
    // SAFETY: null requests DISPATCH_APPLY_AUTO. Synchronous dispatch_apply_f
    // joins all tasks before the caller can read or release these borrows.
    unsafe {
        dispatch_apply_f(
            masks.len().div_ceil(scan.stride),
            std::ptr::null_mut(),
            std::ptr::from_ref(&scan).cast_mut().cast(),
            task,
        );
    }
    !scan.failed.load(Ordering::Acquire)
}
