//! Optional machine-local device tuning. Only bundled synthetic strips are
//! measured. No screenshots, recognized text or machine identifiers are saved.

use crate::{ALPHABET, Compute, backend::Backend};
use serde::Serialize;
use std::time::Instant;

#[derive(Debug, Serialize)]
pub struct Calibration {
    pub selected: Compute,
    pub saved: bool,
    /// The exact model, inference sources and target features used by the probe.
    pub inference_key: &'static str,
    pub model_step: &'static str,
    pub checkpoint_sha256: &'static str,
    pub devices: Vec<Measurement>,
}

#[derive(Debug, Serialize)]
pub struct Measurement {
    pub device: Compute,
    pub open_ms: f64,
    pub line_us: f64,
    pub panel_us: f64,
    pub dense_us: f64,
    pub matches_cpu: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unavailable: Option<String>,
}

impl Measurement {
    fn cost(&self) -> f64 {
        // Predict the cost of a long-lived reader. A short query, a panel
        // and a dense region carry equal weight in relative speed.
        self.line_us * self.panel_us * self.dense_us
    }
}

fn probe(count: usize, width: usize) -> Vec<f32> {
    const STRIPS: &[u8; 4 * 32 * 256] = include_bytes!("../models/probe.u8");
    let mut dst = vec![-1.; count * width * 32];
    for (row, image) in dst.chunks_exact_mut(width * 32).enumerate() {
        for y in 0..32 {
            for x in 0..width {
                let pattern = (row + x / 256) % 4;
                image[y * width + x] =
                    STRIPS[pattern * 32 * 256 + y * 256 + x % 256] as f32 * (2. / 255.) - 1.;
            }
        }
    }
    dst
}

/// Compare decoded sequences, not raw FP16 roundoff. An accelerator that
/// changes characters on the bundled input does not qualify for Auto.
fn symbols(values: &[f32], width: usize) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    if values.iter().any(|v| !v.is_finite()) {
        return Err("Non-finite calibration output".into());
    }
    for line in values.chunks_exact(ALPHABET.len() * (width / 4)) {
        let mut last = 0;
        for row in line.chunks_exact(ALPHABET.len()) {
            let mut best = 0;
            for k in 1..row.len() {
                if row[k] > row[best] {
                    best = k
                }
            }
            if best > 0 && best != last {
                out.push(best)
            }
            last = best;
        }
        out.push(0);
    }
    Ok(out)
}

fn time_shape(backend: &Backend, count: usize, width: usize) -> Result<(f64, Vec<usize>), String> {
    let image = probe(count, width);
    let mut logits = Vec::new();
    backend.predict(&image, count, width, &mut logits)?;
    let mut times = [0u64; 7];
    for stamp in &mut times {
        let now = Instant::now();
        backend.predict(&image, count, width, &mut logits)?;
        *stamp = now.elapsed().as_nanos() as u64;
    }
    times.sort_unstable();
    Ok((times[3] as f64 / 1000., symbols(&logits, width)?))
}

fn measure(device: Compute) -> Result<(Measurement, Vec<usize>, Backend), String> {
    let start = Instant::now();
    let runtime = Backend::open(device, None)?;
    let open_ms = start.elapsed().as_secs_f64() * 1000.;
    let (line_us, mut labels) = time_shape(&runtime, 1, 256)?;
    let (panel_us, more) = time_shape(&runtime, 8, 256)?;
    labels.extend(more);
    let (dense_us, more) = time_shape(&runtime, 16, 512)?;
    labels.extend(more);
    Ok((
        Measurement {
            device,
            open_ms,
            line_us,
            panel_us,
            dense_us,
            matches_cpu: true,
            unavailable: None,
        },
        labels,
        runtime,
    ))
}

/// Measure sustained inference on this Mac and save a device preference for
/// this OS build and model. This may compile GPU programs. Call off the UI thread.
pub fn calibrate() -> Result<Calibration, String> {
    let (baseline, labels, _) = measure(Compute::Cpu)?;
    let mut report = Calibration {
        selected: Compute::Cpu,
        saved: false,
        inference_key: env!("SOKOL_MODEL_KEY"),
        model_step: crate::MODEL_STEP,
        checkpoint_sha256: crate::CHECKPOINT,
        devices: vec![baseline],
    };
    let mut best = report.devices[0].cost();
    let options: &[Compute] = if cfg!(target_os = "macos") {
        &[
            Compute::CoreMlCpu,
            Compute::Metal,
            Compute::CoreMl,
            Compute::CoreMlGpu,
            Compute::CoreMlNeural,
        ]
    } else {
        &[]
    };
    for &device in options {
        let m = match measure(device) {
            Ok((mut m, decoded, _)) => {
                m.matches_cpu = decoded == labels;
                if m.matches_cpu && m.cost() < best {
                    best = m.cost();
                    report.selected = device;
                }
                m
            }
            Err(message) => Measurement {
                device,
                open_ms: 0.,
                line_us: 0.,
                panel_us: 0.,
                dense_us: 0.,
                matches_cpu: false,
                unavailable: Some(message),
            },
        };
        report.devices.push(m);
    }
    #[cfg(target_os = "macos")]
    {
        save(report.selected)?;
        report.saved = true;
    }
    Ok(report)
}

#[cfg(target_os = "macos")]
fn preference() -> Result<std::path::PathBuf, String> {
    use sha2::{Digest, Sha256};
    let (root, build) = crate::coreml::cache_environment()?;
    let mut model = [0u8; 128];
    let mut n = model.len();
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            old: *mut std::ffi::c_void,
            oldlen: *mut usize,
            new: *mut std::ffi::c_void,
            newlen: usize,
        ) -> i32;
    }
    // SAFETY: hw.model is a public, read-only model identifier. The OS is
    // given the exact size of the local buffer and no write-back input.
    if unsafe {
        sysctlbyname(
            c"hw.model".as_ptr(),
            model.as_mut_ptr().cast(),
            &mut n,
            std::ptr::null_mut(),
            0,
        )
    } != 0
    {
        return Err("Cannot identify the Mac model for tuning".into());
    }
    let id = Sha256::new()
        .chain_update(b"sokol-device-1")
        .chain_update(env!("CARGO_PKG_VERSION"))
        .chain_update(std::env::consts::ARCH)
        .chain_update(build.as_bytes())
        .chain_update(model)
        .chain_update(env!("SOKOL_MODEL_KEY"))
        .finalize();
    Ok(root.join(format!("device-{id:x}")))
}

#[cfg(target_os = "macos")]
fn save(device: Compute) -> Result<(), String> {
    use std::{fs, io::Write, os::unix::fs::OpenOptionsExt};
    let path = preference()?;
    let dir = path.parent().ok_or("Invalid cache directory")?;
    let store = || -> std::io::Result<()> {
        let lock = fs::File::open(dir)?;
        lock.lock()?;
        let temp = dir.join(".device-partial");
        match fs::remove_file(&temp) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&temp)?;
        writeln!(file, "{device}")?;
        file.sync_all()?;
        fs::rename(temp, &path)
    };
    store().map_err(|e| format!("Cannot save calibration: {e}"))
}

#[cfg(target_os = "macos")]
fn selection() -> Option<Compute> {
    let path = preference().ok()?;
    // A user calibration takes precedence. A host-only build may carry a
    // measurement from its isolated build home. Reuse it only for exactly
    // the same Mac model, OS build, compiler features and inference code.
    let item: Compute = match path.symlink_metadata() {
        Ok(m) if m.is_file() && m.len() <= 32 => {
            std::fs::read_to_string(path).ok()?.trim().parse().ok()?
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let (key, device) = option_env!("SOKOL_LOCAL_CALIBRATION")?.split_once(':')?;
            if path.file_name()? != key {
                return None;
            }
            device.parse().ok()?
        }
        _ => return None,
    };
    (item != Compute::Auto).then_some(item)
}

// A cached preference saves the timing sweep. It cannot certify the current
// runtime. Recheck decoded labels while warming its common input shapes.
#[cfg(target_os = "macos")]
fn reopen(device: Compute) -> Option<Backend> {
    let backend = Backend::open(device, None).ok()?;
    let cpu = Backend::open(Compute::Cpu, None).ok()?;
    let mut out = Vec::new();
    for (n, w) in [(1, 256), (8, 256), (16, 512)] {
        let pixels = probe(n, w);
        cpu.predict(&pixels, n, w, &mut out).ok()?;
        let reference = symbols(&out, w).ok()?;
        backend.predict(&pixels, n, w, &mut out).ok()?;
        if symbols(&out, w).ok()? != reference {
            return None;
        }
    }
    Some(backend)
}

/// Keep compilation and every calibration probe off the request path. The
/// engine still owns a working CPU model if any part of selection fails.
#[cfg(target_os = "macos")]
pub(crate) fn prepare() -> Option<Backend> {
    if let Some(device) = selection() {
        if device == Compute::Cpu {
            return None;
        }
        if let Some(ready) = reopen(device) {
            return Some(ready);
        }
        // A stale or broken accelerator preference should not strand every
        // future reader on the portable graph. Keep serving requests on CPU
        // while looking for an alternative that still matches it.
    }
    let (reference, labels, _) = measure(Compute::Cpu).ok()?;
    let mut best = reference.cost();
    let mut winner = None;
    // Include Core ML on CPU for Macs without an Apple GPU. The full
    // --calibrate command also compares more restrictive GPU and Neural
    // Engine profiles, which can require separate compilation.
    let mut available = false;
    for device in [Compute::CoreMl, Compute::Metal, Compute::CoreMlCpu] {
        let Ok((sample, decoded, runtime)) = measure(device) else {
            continue;
        };
        available = true;
        if decoded == labels && sample.cost() < best {
            best = sample.cost();
            winner = Some(runtime);
        }
    }
    if available {
        // A read-only filesystem must never prevent in-memory selection.
        let _ = save(winner.as_ref().map_or(Compute::Cpu, Backend::compute));
    }
    winner
}
