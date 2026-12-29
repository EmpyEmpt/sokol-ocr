//! Lazy, explicit selection of optional on-disk macOS recognition packages.

use crate::{Compute, Frame, Line, Options, Profile, Rect, world};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicUsize, Ordering},
};
use std::thread;
use std::time::Instant;

const MAX_PARALLEL_READERS: usize = 3;
const READERS: [&str; 8] = ["sokol", "zh", "ko", "ar", "hi", "bn", "th", "he"];

// An Auto request should not synchronously specialize an accelerator graph.
// Keep a CPU-only reader until a second request or explicit warm-up justifies
// specialization. The worker receives only paths and models, never pixels.
#[derive(Default)]
struct Slot {
    ready: OnceLock<Result<Arc<world::Reader>, String>>,
    early: Mutex<Option<Arc<world::Reader>>>,
    visits: AtomicUsize,
}

impl Slot {
    fn accelerated(&self, dir: &Path, lang: &'static str) -> Result<(), String> {
        if self.ready.get().is_none() {
            let model = world::Reader::open_with_device(dir, lang, Compute::CoreMl)?;
            model.prepare()?;
            let _ = self.ready.set(Ok(Arc::new(model)));
            if let Ok(mut held) = self.early.lock() {
                *held = None;
            }
        }
        Ok(())
    }

    fn reader(
        self: &Arc<Self>,
        dir: &Path,
        lang: &'static str,
        policy: Compute,
    ) -> Result<Arc<world::Reader>, String> {
        if policy != Compute::Auto {
            return self
                .ready
                .get_or_init(|| world::Reader::open_with_device(dir, lang, policy).map(Arc::new))
                .clone();
        }
        if let Some(model) = self.ready.get() {
            return model.clone();
        }
        let start = {
            let mut slot = self.early.lock().map_err(|_| "Script load lock poisoned")?;
            if let Some(model) = self.ready.get() {
                return model.clone();
            }
            if slot.is_none() {
                *slot = Some(Arc::new(world::Reader::open_with_device(
                    dir,
                    lang,
                    Compute::CoreMlCpu,
                )?));
            }
            Arc::clone(slot.as_ref().unwrap())
        };
        if self.visits.fetch_add(1, Ordering::Relaxed) == 1 {
            let weak = Arc::downgrade(self);
            let dir = dir.to_owned();
            let _ = thread::Builder::new()
                .name("sokol-script".into())
                .spawn(move || {
                    if let Some(slot) = weak.upgrade() {
                        let _ = slot.accelerated(&dir, lang);
                    }
                });
        }
        Ok(start)
    }
}

pub(crate) struct Packs {
    directory: PathBuf,
    policy: Compute,
    cjk: bool,
    indic: bool,
    rtl: bool,
    models: [Arc<Slot>; 8],
}

impl Packs {
    pub(crate) fn native_model(&self, slot: usize) -> bool {
        match slot {
            1 | 2 => self.cjk,
            3 | 7 => self.rtl,
            4..=6 => self.indic,
            _ => false,
        }
    }

    pub(crate) fn open(directory: &Path, policy: Compute) -> Result<Self, String> {
        if !directory.is_dir() {
            return Err(format!(
                "Missing language pack directory: {}",
                directory.display()
            ));
        }
        if matches!(policy, Compute::Cpu | Compute::Metal) {
            return Err("Script routing requires Core ML for the additional readers".into());
        }
        Ok(Self {
            directory: directory.canonicalize().map_err(|e| e.to_string())?,
            policy,
            models: std::array::from_fn(|_| Arc::new(Slot::default())),
            cjk: crate::indic::Family::Cjk.installed(directory)?,
            indic: crate::indic::Family::Indic.installed(directory)?,
            rtl: crate::indic::Family::Rtl.installed(directory)?,
        })
    }

    pub(crate) fn recognize(
        &self,
        frame: Frame<'_>,
        regions: &[Vec<Rect>; 8],
        options: Options,
        stats: &mut Profile,
        lines: &mut Vec<Line>,
    ) -> Result<(), String> {
        let start = Instant::now();
        // A joint Sokol reader batches every script it supports in one call.
        // Old pack directories still use the per-script PP-OCR readers.
        let mut rows = regions.each_ref().map(Vec::as_slice);
        let cjk;
        if self.cjk {
            cjk = regions[1..=2].iter().flatten().copied().collect::<Vec<_>>();
            rows[1] = &cjk;
            rows[2] = &[];
        }
        let merged;
        if self.indic {
            merged = regions[4..=6].iter().flatten().copied().collect::<Vec<_>>();
            rows[4] = &merged;
            rows[5] = &[];
            rows[6] = &[];
        }
        let rtl;
        if self.rtl {
            rtl = regions[3]
                .iter()
                .chain(&regions[7])
                .copied()
                .collect::<Vec<_>>();
            rows[3] = &rtl;
            rows[7] = &[];
        }
        let regions = rows;
        let mut active: Vec<usize> = (1..READERS.len())
            .filter(|&i| !regions[i].is_empty())
            .collect();
        let read = |i: usize| {
            let model = self.models[i].reader(&self.directory, READERS[i], self.policy)?;
            model.regions_profile(frame, regions[i], options)
        };
        // A request may need all seven scripts at once. Keep the queue bounded
        // and count the caller as one worker so a single script stays inline.
        let workers = active.len().min(MAX_PARALLEL_READERS);
        let mut results = if workers < 2 {
            active.into_iter().map(|i| (i, read(i))).collect::<Vec<_>>()
        } else {
            // Start the heavier recognizers first. Han/Kana and Hangul have
            // much larger classifier heads than the other scripts.
            active.sort_unstable_by_key(|&i| {
                std::cmp::Reverse(
                    regions[i].len().div_ceil(2)
                        * match i {
                            1 => 3,
                            2 => 2,
                            _ => 1,
                        },
                )
            });
            let next = AtomicUsize::new(0);
            let drain = || {
                let mut results = Vec::new();
                while let Some(&i) = active.get(next.fetch_add(1, Ordering::Relaxed)) {
                    results.push((i, read(i)));
                }
                results
            };
            thread::scope(|scope| {
                let mut handles = Vec::new();
                for _ in 1..workers {
                    // The caller can finish the queue if a helper cannot start.
                    if let Ok(handle) = thread::Builder::new().spawn_scoped(scope, drain) {
                        handles.push(handle);
                    }
                }
                let mut results = drain();
                for handle in handles {
                    results.extend(handle.join().map_err(|_| "OCR worker panicked")?);
                }
                Ok::<_, String>(results)
            })?
        };
        // Preserve the old model order independent of scheduling.
        results.sort_unstable_by_key(|(i, _)| *i);
        for (_, result) in results {
            let (extra, timing) = result?;
            stats.device = timing.device;
            stats.batches += timing.batches;
            stats.windows += timing.windows;
            lines.extend(extra);
        }
        stats.expert_us += start.elapsed().as_micros() as u64;
        Ok(())
    }
}

impl Packs {
    pub(crate) fn prepare_stream(&self) -> Result<(), String> {
        if self.policy == Compute::Auto || !self.cjk || !self.indic || !self.rtl {
            return Err("Preparing a stream requires all three native readers".into());
        }
        for i in [1, 3, 4] {
            self.models[i]
                .reader(&self.directory, READERS[i], self.policy)?
                .prepare_stream()?;
        }
        Ok(())
    }

    pub(crate) fn prepare(&self, enabled: impl Fn() -> bool) -> Result<(), String> {
        // Specialize in sequence. Auto publishes only successful readers, so
        // a failed specialization leaves the CPU route available.
        for (i, &language) in READERS.iter().enumerate().skip(1) {
            if !enabled() {
                break;
            }
            if self.models[i].ready.get().is_some()
                || (self.cjk && language == "ko")
                || (self.indic && matches!(language, "bn" | "th"))
                || (self.rtl && language == "he")
            {
                continue;
            }
            if self.policy == Compute::Auto {
                self.models[i].accelerated(&self.directory, language)?;
            } else {
                world::Reader::open_with_device(&self.directory, language, self.policy)?
                    .prepare()?;
            }
        }
        Ok(())
    }
}
