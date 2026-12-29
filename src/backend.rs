//! Runtime selection. All paths use the same alphabet, training step and CTC contract.
use crate::cpu::Cpu;
use std::{fmt, path::Path, str::FromStr};

// Keep the float32 payload after the 32-byte header aligned for direct use.
#[repr(C, align(32))]
struct Aligned<const N: usize>([u8; N]);
pub(crate) static PACKED: &[u8] = &Aligned(*include_bytes!("../models/sokol.bin")).0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Compute {
    /// Use the saved calibration on this machine, or the platform default.
    #[default]
    Auto,
    /// The standalone CNN, independent of Core ML. Uses Accelerate on Mac.
    Cpu,
    /// Sokol's Metal kernels. Requires a supported device.
    Metal,
    /// Let Core ML schedule work on all available compute units.
    #[serde(rename = "coreml")]
    CoreMl,
    #[serde(rename = "coreml-cpu")]
    CoreMlCpu,
    #[serde(rename = "coreml-gpu")]
    CoreMlGpu,
    #[serde(rename = "coreml-neural")]
    CoreMlNeural,
}
impl Compute {
    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::CoreMl => "coreml",
            Self::CoreMlCpu => "coreml-cpu",
            Self::CoreMlGpu => "coreml-gpu",
            Self::CoreMlNeural => "coreml-neural",
        }
    }
    pub(crate) fn default_on_host() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self::CoreMlCpu
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self::Cpu
        }
    }
}
impl fmt::Display for Compute {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(self.name())
    }
}
impl FromStr for Compute {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, String> {
        match value {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "metal" => Ok(Self::Metal),
            "coreml" => Ok(Self::CoreMl),
            "coreml-cpu" => Ok(Self::CoreMlCpu),
            "coreml-gpu" => Ok(Self::CoreMlGpu),
            "coreml-neural" => Ok(Self::CoreMlNeural),
            _ => Err(
                "expected auto, cpu, metal, coreml, coreml-cpu, coreml-gpu or coreml-neural".into(),
            ),
        }
    }
}

pub(crate) enum Backend {
    Cpu(Cpu),
    #[cfg(target_os = "macos")]
    Metal(crate::metal::Metal),
    #[cfg(target_os = "macos")]
    CoreMl(crate::coreml::CoreMl, Compute),
}
impl Backend {
    pub(crate) fn lanes(&self) -> usize {
        match self {
            #[cfg(target_os = "macos")]
            Self::CoreMl(net, _) => net.lanes,
            _ => 0,
        }
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn packed_widths(&self) -> u64 {
        match self {
            Self::CoreMl(net, _) => net.widths,
            _ => 0,
        }
    }

    pub fn compute(&self) -> Compute {
        match self {
            Self::Cpu(_) => Compute::Cpu,
            #[cfg(target_os = "macos")]
            Self::CoreMl(_, c) => *c,
            #[cfg(target_os = "macos")]
            Self::Metal(_) => Compute::Metal,
        }
    }
    pub fn open(compute: Compute, model: Option<&Path>) -> Result<Self, String> {
        let compute = if compute == Compute::Auto {
            match model.and_then(Path::extension).and_then(|ext| ext.to_str()) {
                Some("bin") => Compute::Cpu,
                Some("mlpackage" | "mlmodelc") => Compute::CoreMl,
                _ => Compute::default_on_host(),
            }
        } else {
            compute
        };
        if matches!(compute, Compute::Cpu | Compute::Metal) {
            if compute == Compute::Cpu && model.is_none() {
                return Cpu::embedded(PACKED).map(Self::Cpu);
            }
            let buffer;
            let data = if let Some(path) = model {
                let info = path.metadata().map_err(|e| e.to_string())?;
                if !info.is_file() || info.len() != PACKED.len() as u64 {
                    return Err("Expected a complete Sokol .bin for the CPU or Metal device".into());
                }
                buffer = std::fs::read(path).map_err(|e| e.to_string())?;
                &buffer[..]
            } else {
                PACKED
            };
            if compute == Compute::Cpu {
                return Cpu::from_bytes(data).map(Self::Cpu);
            }
            #[cfg(target_os = "macos")]
            return crate::metal::Metal::from_bytes(data).map(Self::Metal);
        }
        #[cfg(target_os = "macos")]
        {
            use crate::coreml::{Compute as Units, CoreMl};
            let units = match compute {
                Compute::CoreMl => Units::All,
                Compute::CoreMlCpu => Units::Cpu,
                Compute::CoreMlGpu => Units::CpuGpu,
                Compute::CoreMlNeural => Units::CpuNeuralEngine,
                _ => return Err("Invalid Core ML compute units".into()),
            };
            let embedded;
            let path = match model {
                Some(p) => p,
                None => {
                    embedded = package::materialize()?;
                    &embedded
                }
            };
            Ok(Self::CoreMl(CoreMl::load(path, units)?, compute))
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(format!("{compute} requires macOS"))
        }
    }

    pub fn predict(
        &self,
        image: &[f32],
        batch: usize,
        width: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), String> {
        match self {
            Self::Cpu(net) => net.predict(image, batch, width, out),
            #[cfg(target_os = "macos")]
            Self::Metal(net) => net.predict(image, batch, width, out),
            #[cfg(target_os = "macos")]
            Self::CoreMl(net, _) => net.predict(image, batch, width, out),
        }?;
        if out.len() != batch * (width / 4) * crate::ALPHABET.len() {
            return Err("Invalid Sokol output shape".into());
        }
        Ok(())
    }
}

#[cfg(target_os = "macos")]
mod package {
    use sha2::{Digest, Sha256};
    use std::{
        fs, io,
        path::{Path, PathBuf},
    };

    // Keep source weights in the binary. An installation can move, and macOS
    // may evict any compiled result. The application bundle stays read-only.
    const FILES: [(&str, &[u8]); 3] = [
        (
            "Manifest.json",
            include_bytes!("../models/sokol.mlpackage/Manifest.json"),
        ),
        (
            "Data/com.apple.CoreML/model.mlmodel",
            include_bytes!("../models/sokol.mlpackage/Data/com.apple.CoreML/model.mlmodel"),
        ),
        (
            "Data/com.apple.CoreML/weights/weight.bin",
            include_bytes!("../models/sokol.mlpackage/Data/com.apple.CoreML/weights/weight.bin"),
        ),
    ];
    // Reading the weights into a second Vec leaves a multi-megabyte allocation
    // in the system allocator even after opening the model. Compare a page at
    // a time and still reject any trailing bytes if the file changed on disk.
    fn contents_match(path: &Path, expected: &[u8]) -> io::Result<bool> {
        use io::Read;
        let mut file = fs::File::open(path)?;
        let mut buffer = [0; 16 * 1024];
        for chunk in expected.chunks(buffer.len()) {
            let bytes = &mut buffer[..chunk.len()];
            file.read_exact(bytes)?;
            if bytes != chunk {
                return Ok(false);
            }
        }
        Ok(file.read(&mut buffer[..1])? == 0)
    }

    // Reject unexpected files as well as symlinks. A model compiler must never
    // follow paths from a modified manifest in a writable cache.
    fn matches(dir: &Path) -> bool {
        let expected = [
            ("", 2),
            ("Data", 1),
            ("Data/com.apple.CoreML", 2),
            ("Data/com.apple.CoreML/weights", 1),
        ];
        expected.iter().all(|(path, count)| {
            let p = dir.join(path);
            p.symlink_metadata().is_ok_and(|m| m.is_dir())
                && p.read_dir().is_ok_and(|it| it.count() == *count)
        }) && FILES.iter().all(|(name, data)| {
            let path = dir.join(name);
            path.symlink_metadata()
                .is_ok_and(|m| m.is_file() && m.len() == data.len() as u64)
                && contents_match(&path, data).unwrap_or(false)
        })
    }
    fn publish(root: PathBuf) -> io::Result<PathBuf> {
        let mut hash = Sha256::new();
        for (name, data) in FILES {
            hash.update(name);
            hash.update(data);
        }
        let key = format!("{:x}", hash.finalize());
        let target = root.join(format!("source-{key}.mlpackage"));
        let lock = fs::File::open(&root)?;
        lock.lock()?;
        if matches(&target) {
            return Ok(target);
        }
        let stage = root.join(".package-partial");
        for item in [&target, &stage] {
            match item.symlink_metadata() {
                Ok(m) if m.is_dir() => fs::remove_dir_all(item)?,
                Ok(_) => fs::remove_file(item)?,
                Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                Err(err) => return Err(err),
            }
        }
        fs::create_dir_all(stage.join("Data/com.apple.CoreML/weights"))?;
        for (name, data) in FILES {
            fs::write(stage.join(name), data)?;
        }
        fs::rename(&stage, &target)?;
        Ok(target)
    }
    pub fn materialize() -> Result<PathBuf, String> {
        publish(crate::coreml::cache_root()?)
            .map_err(|e| format!("Cannot prepare Sokol model: {e}"))
    }
}
