//! Offline OCR. A process owns one engine, and only --incremental may reuse previous text.

mod support;

use std::{
    borrow::Cow,
    io::{self, BufRead, Read, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    time::{Duration, Instant},
};

use clap::{CommandFactory, Parser, error::ErrorKind};
use serde::{Deserialize, Serialize, Serializer, ser::SerializeSeq};
use serde_json::{Value, json};
use sokol_ocr::language::{self, Detection};
use sokol_ocr::{Compute, Engine, Frame, Incremental, Line, Options, Profile, Rect, UpdateStats};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Parser)]
#[command(
    name = "sokol",
    version,
    long_version = concat!(env!("CARGO_PKG_VERSION"), " (embedded model step ", env!("SOKOL_MODEL_STEP"), ")"),
    about = "Read multilingual text in local screenshots"
)]
#[cfg_attr(
    windows,
    command(after_help = r#"Windows examples (embedded CPU reader):
  sokol.exe window.png --json
  sokol.exe window.png --region 24,60,320,36 --line --literal
  sokol.exe window.png --angles --overlay boxes.png
  sokol.exe first.png second.png --incremental --json
  sokol.exe --stream --incremental

In stream mode send one UTF-8 JSON object per line, for example {"id":1,"path":"window.png","reset":true}.
Use reset when switching sources. Each request yields one JSON reply. EOF closes the engine.
Coordinates are in original image pixels, measured from the top left."#)
)]
#[cfg_attr(
    not(windows),
    command(after_help = r#"Examples:
  sokol window.png --json
  sokol window.png --compact --json
  sokol scan.png --page --json
  sokol label.png --crop --json
  sokol --fast-rows --stream --incremental --warm
  sokol page.png --max-edge 3600 --json
  sokol window.png --world-packs ./packs --angles --json
  sokol label.png --world-packs ./packs --language ko --line
  sokol word.png --scene-en ./scene-en
  sokol photo.jpg --detector ./detector --world-packs ./packs --json
  sokol - --region 24,60,320,36 --line
  sokol frame*.png --incremental --json
  sokol window.png --repeat 5 --profile
  sokol window.png --detect --overlay boxes.png

Stream protocol:
  sokol --stream [--incremental]
  Send one object per line, for example {"id":1,"path":"window.png","region":[24,60,320,36],"line":true}
  Optional fields are id, region, line, literal, reset and dirty. Set reset to true to forget the previous frame.
  With --incremental, dirty can be a list of [x,y,width,height] in region-local coordinates.
  Include every change since the preceding read. Omit dirty to compare all pixels.
  Errors clear the incremental cache. Cache hits retain the backend of the last successful crop.
  One JSON response per request, including errors. EOF closes the engine. No network service.

Bundled SokolPacks are used automatically on macOS with auto or Core ML. Use --embedded to opt out.
Coordinates are pixels in the original image, with an upper-left origin and exclusive right/bottom edges.
Timing includes initialization on the first successful frame and excludes stream idle time, overlays and output.
The runs_ms array times each OCR call after image decoding. The profile describes the last independent run."#)
)]
struct Args {
    /// PNG, JPEG, WebP or TIFF files in order, or - for one image on stdin
    #[arg(value_name = "IMAGE", required_unless_present_any = ["stream", "calibrate"])]
    images: Vec<PathBuf>,

    /// Read a full PNG with bounded decode buffering on the embedded CPU backend
    #[arg(long, conflicts_with_all = ["line", "detect", "incremental", "region", "model",
        "world_packs", "scene_en", "angles", "detector", "overlay", "calibrate"])]
    compact: bool,

    /// Limit OCR resolution on full-page PNGs or macOS JPEGs. Small text may be lost.
    #[arg(long, value_name = "PIXELS", value_parser = clap::value_parser!(u32).range(64..=8192),
        conflicts_with_all = ["line", "scene_en", "incremental", "region", "overlay", "compact", "calibrate"])]
    max_edge: Option<u32>,

    /// Also admit large progressive JPEG pages on macOS. May use hundreds of MB.
    #[cfg(target_os = "macos")]
    #[arg(long, requires = "max_edge")]
    large_progressive: bool,

    /// Read a scan or dense page with the packaged wide reader and line detector (Mac V4)
    #[cfg_attr(windows, arg(hide = true))]
    #[arg(long, conflicts_with_all = ["line", "detect", "incremental", "compact", "embedded",
        "language", "scene_en", "model", "world_packs", "detector", "dense_lines",
        "join_fragments", "fast_rows", "calibrate"])]
    page: bool,

    /// Experimentally read short text crops, using the page profile on larger inputs (Mac V4)
    #[cfg_attr(windows, arg(hide = true))]
    #[arg(long, conflicts_with_all = ["page", "line", "detect", "incremental", "compact", "embedded",
        "language", "scene_en", "model", "world_packs", "detector", "dense_lines", "notation",
        "join_fragments", "fast_rows", "calibrate"])]
    crop: bool,

    /// Use the packaged four-width reader for repeated screen or line requests (Mac V4)
    #[cfg_attr(windows, arg(hide = true))]
    #[arg(long, conflicts_with_all = ["detect", "compact", "embedded", "language", "scene_en",
        "model", "world_packs", "detector", "document", "document_read", "dense_lines", "calibrate"])]
    fast_rows: bool,

    /// Keep the model loaded and accept JSON requests on stdin
    #[arg(long, conflicts_with = "images")]
    stream: bool,

    /// Prepare packed readers up front, increasing startup time and memory (Mac, --device coreml)
    #[cfg_attr(windows, arg(hide = true))]
    #[arg(long, requires = "stream", conflicts_with_all = ["compact", "detect", "language", "scene_en"])]
    warm: bool,

    /// Reuse unchanged text between consecutive frames from the same source
    #[arg(long, conflicts_with_all = ["repeat", "detect"])]
    incremental: bool,

    /// Limit recognition to a rectangle in the input image
    #[arg(long, value_name = "X,Y,W,H", value_parser = parse_region)]
    region: Option<Rect>,

    /// Treat the whole image or region as one horizontal line
    #[arg(long)]
    line: bool,

    /// Keep raw CTC output without contextual corrections
    #[arg(long)]
    literal: bool,

    /// Join closely spaced fragments of a single horizontal UI label
    #[arg(long, conflicts_with_all = ["line", "detect", "incremental", "compact", "literal",
        "document", "document_read", "dense_lines", "detector", "scene_en", "notation", "calibrate"])]
    join_fragments: bool,

    /// Experimentally recover superscript and subscript digits and signs
    #[arg(long, conflicts_with_all = ["line", "detect", "compact", "incremental", "scene_en", "calibrate"])]
    notation: bool,

    /// Only locate possible lines, without loading a recognition model
    #[arg(long, conflicts_with_all = ["line", "literal", "model", "device"])]
    detect: bool,

    /// Compute backend (auto, cpu, metal, coreml, coreml-cpu, coreml-gpu, coreml-neural)
    #[cfg_attr(windows, arg(help = "Compute backend (auto or cpu)"))]
    #[arg(long, default_value_t = Compute::Auto)]
    device: Compute,

    /// Load custom .bin, .mlpackage or .mlmodelc weights
    #[cfg_attr(windows, arg(help = "Load custom .bin weights"))]
    #[arg(long, value_name = "PATH")]
    model: Option<PathBuf>,

    /// Ignore packaged SokolPacks and use the built-in recognizer alone
    #[arg(long, conflicts_with_all = ["world_packs", "language", "model", "scene_en", "calibrate", "detect"])]
    embedded: bool,

    /// Route scripts to the embedded model and optional local Core ML readers (Mac)
    #[cfg_attr(windows, arg(hide = true))]
    #[arg(long, value_name = "DIR", conflicts_with_all = ["detect","calibrate"])]
    world_packs: Option<PathBuf>,

    /// Force one pack (zh, ja, ko, ar, hi, bn, th, he, latin, latin-mobile).
    /// With sokol-cjk.mlpackage and sokol-cjk.json, zh/ja/ko use the joint reader.
    #[cfg_attr(windows, arg(hide = true))]
    #[arg(long, conflicts_with_all = ["model", "compact", "calibrate", "scene_en", "detect"])]
    language: Option<String>,

    /// Use PARSeq Tiny for one tightly cropped English scene word (Mac)
    #[cfg_attr(windows, arg(hide = true))]
    #[arg(long, value_name = "DIR", conflicts_with_all = ["model","world_packs","incremental","detect","calibrate"])]
    scene_en: Option<PathBuf>,

    /// Search for rotated, upright and stepped text on top of horizontal OCR
    #[arg(long, conflicts_with_all = ["line", "detect", "incremental", "language", "scene_en", "detector", "calibrate"])]
    angles: bool,

    /// Reassemble shallow oblique labels using aligned stroke boundaries
    #[arg(long, requires = "angles", conflicts_with_all = ["document", "document_read", "page", "crop", "literal"])]
    tilt: bool,

    /// Straighten scans and recover reading order in multi-column documents
    #[arg(long, conflicts_with_all = ["line", "incremental", "compact", "scene_en", "language", "detector", "calibrate"])]
    document: bool,

    /// Re-read uncertain document rows at alternative scales (slower)
    #[arg(long, conflicts_with_all = ["line", "detect", "incremental", "compact", "scene_en", "language", "detector", "calibrate"])]
    document_read: bool,

    /// Locate text in scenes using a local PP-OCRv6 detector package (Mac)
    #[cfg_attr(windows, arg(hide = true))]
    #[arg(long, value_name = "DIR", conflicts_with_all = ["line", "incremental", "scene_en", "calibrate"])]
    detector: Option<PathBuf>,

    /// Locate horizontal document lines using a local line-core-v1 Core ML model (Mac)
    #[cfg_attr(windows, arg(hide = true))]
    #[arg(long, value_name = "MODEL", conflicts_with_all = ["line", "incremental", "scene_en", "calibrate", "detector", "compact"])]
    dense_lines: Option<PathBuf>,

    /// Also consider nonoverlapping geometric proposals on a document page
    #[cfg_attr(windows, arg(hide = true))]
    #[arg(long, requires = "dense_lines")]
    dense_mix: bool,

    /// Measure local backends and save the fastest correct configuration
    #[cfg_attr(windows, arg(hide = true))]
    #[arg(long, conflicts_with_all = ["images", "stream", "incremental", "region", "line",
        "literal", "detect", "device", "model", "overlay", "repeat", "profile"])]
    calibrate: bool,

    /// Draw cyan outlines and amber word spans on a new PNG (single image)
    #[arg(long, value_name = "OUT.png", conflicts_with = "stream")]
    overlay: Option<PathBuf>,

    /// Time independent runs on each decoded image, returning the last result
    #[arg(long, value_name = "N", default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=10000))]
    repeat: u32,

    /// Print timings to stderr in text mode (included in JSON)
    #[arg(long)]
    profile: bool,

    /// Emit one JSON object per image with text, coordinates and timings
    #[arg(long)]
    json: bool,
}

fn parse_region(value: &str) -> std::result::Result<Rect, &'static str> {
    let parts = value
        .split(',')
        .map(|s| s.trim().parse::<u32>())
        .collect::<Vec<_>>();
    let &[Ok(x), Ok(y), Ok(w), Ok(h)] = parts.as_slice() else {
        return Err("expected four nonnegative integers X,Y,W,H");
    };
    if w == 0 || h == 0 {
        return Err("width and height must be positive");
    }
    Ok(Rect::new(x, y, w, h))
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    #[serde(default)]
    id: Value,
    path: PathBuf,
    region: Option<[u32; 4]>,
    dirty: Option<Vec<[u32; 4]>>,
    line: Option<bool>,
    literal: Option<bool>,
    #[serde(default)]
    reset: bool,
}

#[derive(Default)]
struct Lines<'a> {
    rows: Cow<'a, [Line]>,
    tags: Vec<Detection>,
}

#[derive(Serialize)]
struct TaggedLine<'a> {
    #[serde(flatten)]
    line: &'a Line,
    language: &'static str,
    script: &'static str,
    language_confidence: f32,
    language_ambiguous: bool,
}

impl Serialize for Lines<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.rows.len()))?;
        for (line, tag) in self.rows.iter().zip(&self.tags) {
            seq.serialize_element(&TaggedLine {
                line,
                language: tag.language,
                script: tag.script,
                language_confidence: tag.confidence,
                language_ambiguous: tag.ambiguous,
            })?;
        }
        seq.end()
    }
}

#[derive(Default, Serialize)]
struct Response<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<&'a Value>,
    path: Cow<'a, str>,
    device: Option<Compute>,
    backend: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    model_step: Option<&'static str>,
    width: u32,
    height: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    recognition_size: Option<[u32; 2]>,
    region: Rect,
    text: String,
    recognizer: &'static str,
    detector: &'static str,
    angles: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    language: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    script: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    language_confidence: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    language_ambiguous: Option<bool>,
    lines: Lines<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    detections: Option<Vec<Rect>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    profile: Option<Profile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    joined_fragments: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    notation: Option<sokol_ocr::notation::Stats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache: Option<UpdateStats>,
    timing: Timing,
}

#[derive(Default, Serialize)]
struct Timing {
    init_ms: f64,
    read_ms: f64,
    runs_ms: Vec<f64>,
    language_ms: f64,
    total_ms: f64,
}

fn ms(elapsed: Duration) -> f64 {
    elapsed.as_micros() as f64 / 1000.0
}

enum Reader {
    Embedded(Box<Engine>),
    #[cfg(target_os = "macos")]
    Fixed(sokol_ocr::world::Reader),
    #[cfg(target_os = "macos")]
    Scene(sokol_ocr::scene::Reader),
}

impl Reader {
    fn open(args: &Args) -> Result<Self> {
        #[cfg(target_os = "macos")]
        {
            if let Some(dir) = &args.scene_en {
                return Ok(Self::Scene(sokol_ocr::scene::Reader::open_with_device(
                    dir,
                    args.device,
                )?));
            }
            if let (Some(dir), Some(lang)) = (&args.world_packs, &args.language) {
                return Ok(Self::Fixed(sokol_ocr::world::Reader::open_with_device(
                    dir,
                    lang,
                    args.device,
                )?));
            }
        }
        #[cfg(not(target_os = "macos"))]
        if args.scene_en.is_some() || args.world_packs.is_some() {
            return Err("External recognition packs require macOS".into());
        }
        let engine = if let Some(path) = &args.model {
            Engine::load(path, args.device)?
        } else {
            Engine::embedded(args.device)?
        };
        #[cfg(target_os = "macos")]
        let engine = match &args.world_packs {
            Some(directory) => engine.with_language_packs(directory)?,
            None => engine,
        };
        let engine = if args.tilt {
            engine.with_tilt()
        } else if args.angles {
            engine.with_angles()
        } else {
            engine
        };
        #[cfg(target_os = "macos")]
        if args.warm {
            engine.prepare_stream()?;
        }
        if args.stream {
            engine.warm_up();
        }
        Ok(Self::Embedded(Box::new(engine)))
    }

    fn model(&self, args: &Args) -> &'static str {
        match self {
            Self::Embedded(_) if args.world_packs.is_some() => "sokol+local-packs",
            Self::Embedded(_) => "sokol",
            #[cfg(target_os = "macos")]
            Self::Fixed(r) => r.model(),
            #[cfg(target_os = "macos")]
            Self::Scene(r) => r.model(),
        }
    }

    fn profile(&self, frame: Frame<'_>, options: Options) -> Result<(Vec<Line>, Profile)> {
        Ok(match self {
            Self::Embedded(r) => r.profile(frame, options)?,
            #[cfg(target_os = "macos")]
            Self::Fixed(r) => r.profile(frame, options)?,
            #[cfg(target_os = "macos")]
            Self::Scene(r) => r.profile(frame, options)?,
        })
    }

    #[cfg(target_os = "macos")]
    fn read_boxes(
        &self,
        frame: Frame<'_>,
        boxes: &[Rect],
        options: Options,
    ) -> Result<(Vec<Line>, Profile)> {
        Ok(match self {
            Self::Embedded(model) => model.regions_profile(frame, boxes, options)?,
            Self::Fixed(model) => model.regions_profile(frame, boxes, options)?,
            Self::Scene(_) => return Err("The scene reader requires a single cropped word".into()),
        })
    }

    fn region_profile(
        &self,
        frame: Frame<'_>,
        rect: Rect,
        options: Options,
    ) -> std::result::Result<(Vec<Line>, Profile), String> {
        match self {
            Self::Embedded(r) => r.region_profile(frame, rect, options),
            #[cfg(target_os = "macos")]
            Self::Fixed(r) => r.region_profile(frame, rect, options),
            #[cfg(target_os = "macos")]
            Self::Scene(r) => r.region_profile(frame, rect, options),
        }
    }
}

struct Session {
    engine: Option<Reader>,
    #[cfg(target_os = "macos")]
    detector: Option<sokol_ocr::scene_detect::Reader>,
    #[cfg(target_os = "macos")]
    dense: Option<sokol_ocr::dense::Reader>,
    cache: Option<Incremental>,
    previous: Option<(Rect, Options, Compute)>,
    init: Duration,
    image_storage: support::ImageStorage,
}

impl Session {
    fn open(args: &Args) -> Result<Self> {
        let start = Instant::now();
        let engine = (!args.detect).then(|| Reader::open(args)).transpose()?;
        #[cfg(not(target_os = "macos"))]
        if args.detector.is_some() || args.dense_lines.is_some() {
            return Err("Scene detection requires macOS".into());
        }
        Ok(Self {
            engine,
            #[cfg(target_os = "macos")]
            detector: args
                .detector
                .as_deref()
                .map(|directory| {
                    sokol_ocr::scene_detect::Reader::open_with_device(directory, args.device)
                })
                .transpose()?,
            #[cfg(target_os = "macos")]
            dense: args
                .dense_lines
                .as_deref()
                .map(|model| sokol_ocr::dense::Reader::open_with_device(model, args.device))
                .transpose()?,
            cache: args.incremental.then(Incremental::new),
            previous: None,
            init: start.elapsed(),
            image_storage: support::ImageStorage::default(),
        })
    }

    fn reset(&mut self) {
        self.previous = None;
        if let Some(cache) = &mut self.cache {
            cache.reset();
        }
    }

    fn read<'a>(&'a mut self, args: &Args, req: &'a Request) -> Result<Response<'a>> {
        let start = Instant::now();
        if args.stream && req.path == Path::new("-") {
            return Err("stream requests require a file path".into());
        }
        let options = Options {
            line: req.line.unwrap_or(args.line),
            literal: req.literal.unwrap_or(args.literal),
        };
        if args.join_fragments && (options.line || options.literal) {
            return Err("Fragment joining requires a non-literal page read".into());
        }
        if options.line && args.notation {
            return Err("Notation requires word boxes in a full image".into());
        }
        if options.line && (args.document || args.document_read) {
            return Err("Line mode bypasses document layout".into());
        }
        if args.dense_lines.is_some() && args.angles && !(args.document || args.document_read) {
            return Err("Use --document with --angles and --dense-lines".into());
        }
        if options.line && args.angles {
            return Err("Line mode bypasses the mixed-orientation detector".into());
        }
        if options.line && (args.detector.is_some() || args.dense_lines.is_some()) {
            return Err("Line mode bypasses detection. Remove the detector or line=true".into());
        }
        if args.detect && (options.line || options.literal) {
            return Err("line and literal require recognition".into());
        }
        if req.dirty.is_some() && (!args.incremental || options.line) {
            return Err("dirty requires --incremental without --line".into());
        }
        if args.compact {
            return self.compact(args, req, options, start);
        }
        let reuse = args.stream || args.images.len() > 1;
        let (image, scale) = if let Some(edge) = args.max_edge {
            if req.region.is_some() || options.line {
                return Err("--max-edge requires the full page".into());
            }
            support::scaled::load(
                &req.path,
                edge,
                #[cfg(target_os = "macos")]
                args.large_progressive,
                reuse.then_some(&mut self.image_storage),
            )?
        } else {
            (
                support::load(&req.path, reuse.then_some(&mut self.image_storage))?,
                None,
            )
        };
        let full = image.frame()?;
        // Keep the original pixels for overlays and storage reuse. The fast
        // PNG decoder can leave one filter byte between consecutive rows.
        #[cfg(windows)]
        let repaired = sokol_gdi::repair(full.pixels, full.width, full.stride);
        #[cfg(windows)]
        let full = match repaired.as_deref() {
            Some(data) => Frame::new(data, full.width, full.height, full.stride)?,
            None => full,
        };
        let (width, height) = (full.width, full.height);
        let region = req
            .region
            .map(|[x, y, w, h]| Rect::new(x, y, w, h))
            .or(args.region)
            .unwrap_or_else(|| full.bounds());
        let frame = full.crop(region).ok_or_else(|| {
            format!("region must be nonempty and inside the {width}x{height} image")
        })?;
        let read_ms = ms(start.elapsed());
        let mut runs_ms = Vec::with_capacity(args.repeat as usize);
        let mut result = Response {
            id: (!req.id.is_null()).then_some(&req.id),
            path: req.path.to_string_lossy(),
            device: (!args.detect).then_some(args.device),
            model_step: (matches!(&self.engine, Some(Reader::Embedded(_))) && args.model.is_none())
                .then_some(sokol_ocr::MODEL_STEP),
            recognizer: self.engine.as_ref().map_or("none", |r| r.model(args)),
            angles: args.angles,
            detector: if options.line || args.scene_en.is_some() {
                "none"
            } else {
                "layout"
            },
            width,
            height,
            region,
            ..Default::default()
        };
        if req.reset
            || self
                .previous
                .is_some_and(|(r, o, _)| r != region || o != options)
        {
            self.reset();
        }
        // Digit recomposition is only valid for a continuous sequence of
        // ordinary embedded reads. Literal mode must return exactly the CTC.
        if self.previous.is_none() && args.incremental {
            let counters = !options.line
                && !options.literal
                && args.world_packs.is_none()
                && args.model.is_none();
            self.cache = Some(if counters {
                Incremental::with_counters()
            } else {
                Incremental::new()
            });
        }
        if let (Some(engine), Some(cache)) = (&self.engine, &mut self.cache) {
            let run = Instant::now();
            // Auto can finish warming between crops, or during a cache hit.
            // Commit the last crop's device only once the entire update succeeds.
            let mut last_device = self.previous.map(|(_, _, device)| device);
            let recognize = |f, roi| {
                engine
                    .region_profile(f, roi, options)
                    .map(|(lines, profile)| {
                        last_device = Some(profile.device);
                        lines
                    })
            };
            let update = if options.line {
                cache.update_line(frame, recognize)?
            } else if let Some(hints) = &req.dirty {
                let rects: Vec<_> = hints
                    .iter()
                    .map(|&[x, y, w, h]| Rect::new(x, y, w, h))
                    .collect();
                cache.update_dirty(frame, &rects, recognize)?
            } else {
                cache.update(frame, recognize)?
            };
            runs_ms.push(ms(run.elapsed()));
            let device = last_device.ok_or("incremental OCR has no previous backend")?;
            self.previous = Some((region, options, device));
            result.backend = device.name();
            result.lines.rows = Cow::Borrowed(update.lines);
            result.cache = Some(update.stats);
        } else {
            for _ in 0..args.repeat {
                let run = Instant::now();
                if args.crop
                    && let Some(Reader::Embedded(engine)) = &self.engine
                    && let Some(read) = support::crop::read(engine, frame, options)?
                {
                    result.detector = read.route;
                    result.angles = read.straightened;
                    result.backend = read.profile.device.name();
                    result.lines.rows = Cow::Owned(read.lines);
                    result.profile = Some(read.profile);
                    runs_ms.push(ms(run.elapsed()));
                    continue;
                }
                if args.document || args.document_read {
                    let crop_us = if args.crop {
                        run.elapsed().as_micros() as u64
                    } else {
                        0
                    };
                    result.detector = if args.document { "document" } else { "layout" };
                    #[cfg(target_os = "macos")]
                    let used_geometry = std::cell::Cell::new(false);
                    #[cfg(target_os = "macos")]
                    let locate = self.dense.as_ref().map(|detector| {
                        let used_geometry = &used_geometry;
                        move |frame: Frame<'_>| {
                            if args.dense_mix {
                                let (boxes, available) = detector.mixed_with_status(frame)?;
                                used_geometry.set(available);
                                Ok(boxes)
                            } else {
                                detector.detect(frame)
                            }
                        }
                    });
                    let page = sokol_ocr::document::Pipeline {
                        straighten: args.document,
                        revisit: args.document_read,
                        #[cfg(target_os = "macos")]
                        locator: locate
                            .as_ref()
                            .map(|f| f as &sokol_ocr::document::Locator<'_>),
                        #[cfg(not(target_os = "macos"))]
                        locator: None,
                    };
                    match &self.engine {
                        Some(Reader::Embedded(engine)) => {
                            let (lines, mut profile) = page.profile_with(
                                engine,
                                frame,
                                options,
                                |image, rows, timing| {
                                    if args.notation {
                                        let stats = sokol_ocr::notation::refine(image, rows);
                                        timing.decode_us += stats.elapsed_us;
                                        result.notation = Some(stats);
                                    }
                                },
                            )?;
                            profile.detect_us += crop_us;
                            profile.total_us += crop_us;
                            result.backend = profile.device.name();
                            result.lines.rows = Cow::Owned(lines);
                            result.profile = Some(profile);
                        }
                        #[cfg(target_os = "macos")]
                        Some(_) => return Err("Document reads require the automatic reader".into()),
                        None => {
                            result.detections = Some(page.detect(frame)?);
                            result.backend = if args.dense_lines.is_some() {
                                "coreml"
                            } else {
                                "layout"
                            };
                        }
                    }
                    #[cfg(target_os = "macos")]
                    if self.dense.is_some() {
                        result.detector = match (args.document, used_geometry.get()) {
                            (true, true) => "document-dense-mixed",
                            (true, false) => "document-dense",
                            (false, true) => "dense-mixed",
                            (false, false) => "dense-lines",
                        };
                    }
                    runs_ms.push(ms(run.elapsed()));
                    continue;
                }
                #[cfg(target_os = "macos")]
                let detected = if let Some(detector) = &self.dense {
                    Some(if args.dense_mix {
                        let (boxes, has_geometry) = detector.mixed_with_status(frame)?;
                        (
                            if has_geometry {
                                "dense-mixed"
                            } else {
                                "dense-lines"
                            },
                            boxes,
                        )
                    } else {
                        ("dense-lines", detector.detect(frame)?)
                    })
                } else if let Some(detector) = &self.detector {
                    Some((detector.model(), detector.detect(frame)?))
                } else {
                    None
                };
                #[cfg(target_os = "macos")]
                if let Some((name, boxes)) = detected {
                    let detect_us = run.elapsed().as_micros() as u64;
                    result.detector = name;
                    if let Some(engine) = &self.engine {
                        let (mut lines, mut profile) = engine.read_boxes(frame, &boxes, options)?;
                        if args.notation && !options.literal {
                            let stats = sokol_ocr::notation::refine(frame, &mut lines);
                            profile.decode_us += stats.elapsed_us;
                            result.notation = Some(stats);
                        }
                        profile.detect_us = detect_us;
                        profile.total_us = run.elapsed().as_micros() as u64;
                        result.backend = profile.device.name();
                        result.lines.rows = Cow::Owned(lines);
                        result.profile = Some(profile);
                    } else {
                        result.detections = Some(boxes);
                        result.backend = "coreml";
                    }
                    runs_ms.push(ms(run.elapsed()));
                    continue;
                }
                if let Some(engine) = &self.engine {
                    let (mut lines, mut profile) = engine.profile(frame, options)?;
                    if args.join_fragments {
                        let merge = Instant::now();
                        result.joined_fragments =
                            Some(sokol_ocr::join_fragments(frame, &mut lines));
                        let elapsed = merge.elapsed().as_micros() as u64;
                        profile.decode_us += elapsed;
                        profile.total_us += elapsed;
                    }
                    if args.notation && !options.literal {
                        let stats = sokol_ocr::notation::refine(frame, &mut lines);
                        profile.decode_us += stats.elapsed_us;
                        profile.total_us += stats.elapsed_us;
                        result.notation = Some(stats);
                    }
                    runs_ms.push(ms(run.elapsed()));
                    result.backend = profile.device.name();
                    result.lines.rows = Cow::Owned(lines);
                    result.profile = Some(profile);
                } else {
                    let rects = sokol_ocr::detect(frame)?;
                    runs_ms.push(ms(run.elapsed()));
                    result.backend = "layout";
                    result.detections = Some(rects);
                }
            }
        }
        // Never translate the cache in place. Subsequent requests reuse local coordinates.
        if region.x != 0 || region.y != 0 {
            for line in result.lines.rows.to_mut() {
                line.translate(region.x, region.y);
            }
            if let Some(boxes) = &mut result.detections {
                for rect in boxes {
                    *rect = rect.translated(region.x, region.y);
                }
            }
        }
        if let Some(scale) = scale {
            result.recognition_size = Some([width, height]);
            result.width = scale.width;
            result.height = scale.height;
            result.region = Rect::new(0, 0, scale.width, scale.height);
            scale.restore(
                result.lines.rows.to_mut(),
                result.detections.as_deref_mut().unwrap_or_default(),
            );
        }
        result.finish(args, &mut self.init, start, read_ms, runs_ms);
        if let Some(path) = &args.overlay {
            support::overlay(
                path,
                image.packed()?,
                &result.lines.rows,
                result.detections.as_deref().unwrap_or(&[]),
            )?;
        } else if reuse && result.recognition_size.is_none() {
            self.image_storage.recycle(image);
        }
        Ok(result)
    }

    fn compact<'a>(
        &mut self,
        args: &Args,
        req: &'a Request,
        options: Options,
        start: Instant,
    ) -> Result<Response<'a>> {
        if options.line || req.region.is_some() || req.path == Path::new("-") {
            return Err("--compact requires the full image and a PNG file path".into());
        }
        let Some(Reader::Embedded(engine)) = &self.engine else {
            return Err("--compact requires the embedded recognizer".into());
        };
        let mut result = Response {
            id: (!req.id.is_null()).then_some(&req.id),
            path: req.path.to_string_lossy(),
            device: Some(Compute::Cpu),
            model_step: Some(sokol_ocr::MODEL_STEP),
            recognizer: "sokol",
            detector: "layout-compact",
            ..Default::default()
        };
        let mut runs_ms = Vec::with_capacity(args.repeat as usize);
        let mut read_us = 0u64;
        for _ in 0..args.repeat {
            let page = support::compact::read(engine, &req.path, options)?;
            read_us += page.read_us;
            runs_ms.push(page.profile.total_us as f64 / 1000.);
            result.width = page.width;
            result.height = page.height;
            result.region = Rect::new(0, 0, page.width, page.height);
            result.backend = page.profile.device.name();
            result.lines.rows = Cow::Owned(page.lines);
            result.profile = Some(page.profile);
        }
        result.finish(args, &mut self.init, start, read_us as f64 / 1000., runs_ms);
        Ok(result)
    }

    // Keep input failures recoverable. A broken output pipe must stop the session.
    fn process(&mut self, args: &Args, req: &Request, out: &mut impl Write) -> Result<bool> {
        let json = args.json || args.stream;
        let result = match self.read(args, req) {
            Ok(response) => response,
            Err(error) => {
                self.reset();
                if json {
                    json_line(
                        out,
                        &json!({
                            "id":req.id, "path":req.path.to_string_lossy(), "error":error.to_string()
                        }),
                    )?;
                } else {
                    eprintln!("{}: {error}", req.path.display());
                }
                return Ok(false);
            }
        };
        if json {
            json_line(out, &result)?;
        } else {
            if args.images.len() > 1 {
                writeln!(out, "==> {} <==", req.path.display())?;
            }
            if let Some(rects) = &result.detections {
                for r in rects {
                    writeln!(out, "{},{},{},{}", r.x, r.y, r.width, r.height)?;
                }
            } else {
                writeln!(out, "{}", result.text)?;
            }
            out.flush()?;
            if args.profile || args.repeat > 1 {
                result.print_timing();
            }
        }
        Ok(true)
    }
}

impl Response<'_> {
    fn finish(
        &mut self,
        args: &Args,
        init: &mut Duration,
        start: Instant,
        read_ms: f64,
        runs_ms: Vec<f64>,
    ) {
        let lang_start = Instant::now();
        if !args.detect && (args.stream || args.json) {
            let tags = language::detect_layout(&self.lines.rows);
            self.language = Some(tags.page.language);
            self.script = Some(tags.page.script);
            self.language_confidence = Some(tags.page.confidence);
            self.language_ambiguous = Some(tags.page.ambiguous);
            self.lines.tags = tags.lines;
        }
        let language_ms = ms(lang_start.elapsed());
        self.text = self
            .lines
            .rows
            .iter()
            .map(|line| line.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let init = std::mem::take(init);
        self.timing = Timing {
            init_ms: ms(init),
            read_ms,
            runs_ms,
            language_ms,
            total_ms: ms(init + start.elapsed()),
        };
    }

    fn print_timing(&self) {
        let t = &self.timing;
        eprintln!(
            "{} [{}]  init {:.3} ms  image {:.3} ms  runs {:?} ms  total {:.3} ms",
            self.path, self.backend, t.init_ms, t.read_ms, t.runs_ms, t.total_ms
        );
        if let Some(p) = &self.profile {
            if p.angle_us != 0 {
                eprintln!("  Orientation pass {} µs including recognition", p.angle_us);
            }
            if p.expert_us != 0 || p.route_us != 0 {
                eprintln!(
                    "  Route {} µs  external {} µs  regions {:?}",
                    p.route_us, p.expert_us, p.expert_regions
                );
            }
            eprintln!(
                "  Last run  candidates {}  rejected {}  batches {}  detect {} µs  prepare {} µs  predict {} µs  decode {} µs",
                p.candidates,
                p.rejected,
                p.batches,
                p.detect_us,
                p.prepare_us,
                p.predict_us,
                p.decode_us
            );
        }
        if let Some(c) = &self.cache {
            eprintln!(
                "  Cache  changed pixels {}  read pixels {}  regions {}  reused lines {}",
                c.changed_pixels, c.read_pixels, c.regions, c.reused_lines
            );
        }
    }
}

fn json_line(out: &mut impl Write, value: &impl Serialize) -> Result<()> {
    serde_json::to_writer(&mut *out, value)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

fn run(mut args: Args) -> Result<ExitCode> {
    args.page |= args.crop;
    if args.page || args.fast_rows {
        support::profiles::apply(&mut args)?;
    }
    if args.warm && (!cfg!(target_os = "macos") || args.device != Compute::CoreMl) {
        return Err("--warm requires macOS and --device coreml".into());
    }
    if args.compact {
        if !matches!(args.device, Compute::Auto | Compute::Cpu) {
            return Err("--compact supports only --device cpu or auto".into());
        }
        args.device = Compute::Cpu;
    }
    // Only the dedicated distribution places a model receipt and packages
    // beside this executable. Never search the caller's working directory.
    #[cfg(target_os = "macos")]
    if !args.embedded
        && !args.compact
        && !args.detect
        && !args.calibrate
        && args.model.is_none()
        && args.scene_en.is_none()
        && args.world_packs.is_none()
        && !matches!(args.device, Compute::Cpu | Compute::Metal)
        && let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
        && parent.join("SokolBuild.json").is_file()
        && parent.join("SokolPacks/sources.json").is_file()
    {
        args.world_packs = Some(parent.join("SokolPacks"));
    }
    if args.language.is_some() && args.world_packs.is_none() {
        return Err(
            "--language requires --world-packs DIR or the macOS multilingual bundle with Core ML"
                .into(),
        );
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    if args.calibrate {
        let measured = sokol_ocr::calibrate()?;
        if args.json {
            json_line(&mut out, &measured)?;
        } else {
            serde_json::to_writer_pretty(&mut out, &measured)?;
            writeln!(out)?;
            out.flush()?;
        }
        return Ok(ExitCode::SUCCESS);
    }
    let mut session = Session::open(&args)?;
    if args.stream {
        let mut input = io::stdin().lock();
        let mut line = Vec::new();
        loop {
            line.clear();
            let n = input.by_ref().take(65537).read_until(b'\n', &mut line)?;
            if n == 0 {
                break;
            }
            if n > 65536 {
                session.reset();
                if line.last() != Some(&b'\n') {
                    input.skip_until(b'\n')?;
                }
                json_line(&mut out, &json!({"error":"request exceeds 64 KiB"}))?;
                continue;
            }
            match serde_json::from_slice::<Request>(&line) {
                Ok(req) => {
                    session.process(&args, &req, &mut out)?;
                }
                Err(e) => {
                    session.reset();
                    json_line(&mut out, &json!({"error":e.to_string()}))?;
                }
            }
        }
        return Ok(ExitCode::SUCCESS);
    }
    let mut status = ExitCode::SUCCESS;
    for path in &args.images {
        let req = Request {
            path: path.clone(),
            ..Default::default()
        };
        if !session.process(&args, &req, &mut out)? {
            status = ExitCode::FAILURE;
        }
    }
    out.flush()?;
    Ok(status)
}

fn main() -> ExitCode {
    let args = Args::parse();
    if args.overlay.is_some() && args.images.len() != 1 {
        Args::command()
            .error(
                ErrorKind::ArgumentConflict,
                "--overlay requires a single image",
            )
            .exit();
    }
    if args.images.iter().filter(|p| **p == Path::new("-")).count() > 1 {
        Args::command()
            .error(ErrorKind::ArgumentConflict, "stdin can only be read once")
            .exit();
    }
    match run(args) {
        Ok(status) => status,
        Err(e) => {
            eprintln!("sokol: {e}");
            ExitCode::FAILURE
        }
    }
}
