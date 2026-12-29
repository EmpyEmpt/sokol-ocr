# Sokol OCR for Windows

Extract the ZIP and open PowerShell in the folder containing `sokol.exe`. The reader uses your CPU.
It runs offline without Windows OCR language packs, a GPU, an NPU or a model download.

```powershell
.\sokol.exe panel.png
.\sokol.exe panel.png --json
.\sokol.exe panel.png --overlay boxes.png
.\sokol.exe panel.png --region 24,60,320,36 --line --literal --json
```

Supply your own PNG, JPEG, WebP or TIFF. Replace the sample rectangle with one line of text in
original image pixels. Use `--literal` to skip corrections for code and paths. Try `--angles`
for rotated labels. Word positions and language tags are estimates. Check identifiers and
commands before using them.

The embedded model reads English, Russian, Spanish, French, German, Portuguese, Italian, Dutch,
Turkish, Polish, Ukrainian, Vietnamese, Indonesian, Czech, Swedish and Romanian. The additional
Core ML readers, `--page`, `--fast-rows` and `--warm` require macOS. The
[Mac performance report](https://github.com/EmpyEmpt/sokol-ocr/blob/main/REPORT.md) covers a
different configuration.

## Read a changing window

For repeated screenshots of one source, leave the process running.

```powershell
.\sokol.exe --stream --incremental
```

Send UTF-8 JSON, one request per line. Each response includes the text, positions and timing.
The process keeps the last image and its text in memory. Use `reset` when switching sources.

```jsonl
{"id":1,"path":"first.png","reset":true}
{"id":2,"path":"second.png"}
```

## Build from source

Use Rust 1.95 or later with the native MSVC toolchain, Visual Studio C++ Build Tools and
the Windows SDK. To package a native x64 or ARM64 ZIP under `build`, use Python 3.9 or later
with the standard library and Rust's license files.

```powershell
cargo build --release --locked --bin sokol
python -I -S -X utf8 tools/package-windows.py
```

The ZIP includes `SokolBuild.json` with the model step and file digests. Keep `Notices` with the binary.
