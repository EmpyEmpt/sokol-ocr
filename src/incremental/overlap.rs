//! Speculate on the last changing strip while comparing every other visible
//! pixel. A bad prediction spends a read but cannot change the cache.

use super::{Frame, Incremental, Line, Plan, Rect, Rows, live};

fn stable(frame: Frame<'_>, pixels: &Rows, scan: Rect) -> bool {
    let n = frame.width as usize * 4;
    (0..scan.y as usize)
        .chain(scan.bottom() as usize..pixels.len())
        .all(|y| {
            let at = frame.stride * y;
            pixels[y].difference(0, &frame.pixels[at..at + n]).is_none()
        })
}

impl Incremental {
    /// As [Self::update_live], but speculate on the last changing text region
    /// while checking all other visible pixels in parallel. Use a fixed,
    /// deterministic reader. A second edit outside this strip may cause one
    /// extra discarded read. The reader always runs on the calling thread.
    /// Any reader error aborts the update without changing the reference.
    /// Counter and recent-label sessions use ordinary live updates.
    pub fn update_overlapped<'f, E: From<String>>(
        &mut self,
        frame: Frame<'f>,
        read: impl FnMut(Frame<'f>, Rect) -> Result<Vec<Line>, E>,
    ) -> Result<super::Update<'_>, E> {
        self.refresh(frame, super::Mode::Overlap, read)
    }

    pub(super) fn predict<'f, E>(
        &self,
        frame: Frame<'f>,
        read: &mut impl FnMut(Frame<'f>, Rect) -> Result<Vec<Line>, E>,
        prefetched: &mut Option<Result<Vec<Line>, E>>,
        discarded: &mut u64,
    ) -> Option<Plan> {
        let old = self.last_region?;
        if self.counter.is_some()
            || self.recent.is_some()
            || self.stats.ignored_pixels != 0
            || live::widespread(frame, &self.pixels)
        {
            return None;
        }
        // Keep full rows to accommodate a change of text width and preserve
        // the full scan's damage block boundaries.
        let scan = Rect::new(0, old.y, frame.width, old.height);
        let local = Plan::between(frame, &self.pixels, &self.lines, false, None, scan, None);
        // The transactional fetch consumes only the first result before
        // asking for any other changed fields in display order.
        let &region = local.regions.first()?;
        if region == self.bounds {
            return None;
        }
        let (result, unchanged) = verify(frame, &self.pixels, scan, || read(frame, region))?;
        // Surface errors through the ordinary transactional fetch,
        // even if the worker has also found a second edit.
        if unchanged || result.is_err() {
            *prefetched = Some(result);
            Some(local)
        } else {
            *discarded = region.area();
            None
        }
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn verify<R>(
    frame: Frame<'_>,
    pixels: &Rows,
    scan: Rect,
    read: impl FnOnce() -> R,
) -> Option<(R, bool)> {
    std::thread::scope(|scope| {
        let check = std::thread::Builder::new()
            .spawn_scoped(scope, || stable(frame, pixels, scan))
            .ok()?;
        Some((read(), check.join().unwrap_or(false)))
    })
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn verify<R>(
    frame: Frame<'_>,
    pixels: &Rows,
    scan: Rect,
    read: impl FnOnce() -> R,
) -> Option<(R, bool)> {
    use std::{
        ffi::c_void,
        sync::atomic::{AtomicBool, Ordering},
    };
    unsafe extern "C" {
        fn dispatch_get_global_queue(priority: isize, flags: usize) -> *mut c_void;
        fn dispatch_group_create() -> *mut c_void;
        fn dispatch_group_async_f(
            group: *mut c_void,
            queue: *mut c_void,
            context: *mut c_void,
            task: extern "C" fn(*mut c_void),
        );
        fn dispatch_group_wait(group: *mut c_void, timeout: u64) -> isize;
        fn dispatch_release(object: *mut c_void);
    }

    struct Check<'a> {
        frame: Frame<'a>,
        pixels: &'a Rows,
        scan: Rect,
        ok: AtomicBool,
    }
    extern "C" fn compare(raw: *mut c_void) {
        // SAFETY: the pending group joins before the borrowed data leaves
        // scope. Only this worker writes to the atomic result.
        let check = unsafe { &*raw.cast::<Check<'_>>() };
        if let Ok(true) = std::panic::catch_unwind(|| stable(check.frame, check.pixels, check.scan))
        {
            check.ok.store(true, Ordering::Release);
        }
    }
    struct Pending<'a> {
        group: *mut c_void,
        check: &'a Check<'a>,
    }
    impl Drop for Pending<'_> {
        fn drop(&mut self) {
            // SAFETY: one owned reference to the group. Wait forever even if
            // the caller's reader panics, keeping the worker's borrows valid.
            unsafe {
                dispatch_group_wait(self.group, u64::MAX);
                dispatch_release(self.group);
            }
        }
    }
    let check = Check {
        frame,
        pixels,
        scan,
        ok: AtomicBool::new(false),
    };
    // Only shared immutable rows and pixel data may cross the queue boundary.
    fn context<T: Sync>(value: &T) -> *mut c_void {
        std::ptr::from_ref(value).cast_mut().cast()
    }
    // SAFETY: use the default system concurrent queue. The guard keeps a
    // reference to check across the read and through the group's completion.
    let pending = unsafe {
        let queue = dispatch_get_global_queue(0, 0);
        if queue.is_null() {
            return None;
        }
        let group = dispatch_group_create();
        if group.is_null() {
            return None;
        }
        let pending = Pending {
            group,
            check: &check,
        };
        dispatch_group_async_f(group, queue, context(pending.check), compare);
        pending
    };
    let value = read();
    drop(pending);
    Some((value, check.ok.load(Ordering::Acquire)))
}
