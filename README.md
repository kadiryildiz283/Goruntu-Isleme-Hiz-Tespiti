# Real-Time Monocular 3D Speed Estimation & Mechatronic Ground-Truth Platform

[![CI](https://github.com/kadiryildiz283/Goruntu-Isleme-Hiz-Tespiti/actions/workflows/ci.yml/badge.svg)](https://github.com/kadiryildiz283/Goruntu-Isleme-Hiz-Tespiti/actions)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL_3.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](yeni/Cargo.toml)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](pyproject.toml)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-strict-blue)](https://mypy.readthedocs.io/)

An open-source research and engineering platform for **real-time, calibration-light monocular 3D object and vehicle speed estimation**, combining:

1. **Pure-Rust + ONNX Real-Time Inference Engine (`yeni/`)** — zero Python or C++ runtime overhead via `tract-onnx` and `rayon` multi-threading, executing object detection (`YOLO26s` / `PomponLab`), SORT-style multi-class ground-plane tracking (`MultiObjectTracker`), one-shot local VLM visual-anchor bootstrapping + probabilistic `AutoScale`, pure-Rust `GeoCalib` perspective-field calibration + closed-form `MotionVP` focal recovery, closed-form two-stage horizon pitch self-calibration (**SGPE v1/v2**), hybrid 3D-supervised and self-supervised $Z^2$-aware contact-point estimation (**CPE v2**), optical-axis roll derotation, ground-sharpness-modulated $\chi^2$ dual-depth fusion with bottom/side border-clipping failover, adaptive-$R$ 3D Kalman filtering, scale-invariant multiplicative log-residual calibration (**UniversalPhysicsNRC v6**, 5-domain single ONNX model), selective uncertainty gating, and live IPM Bird's-Eye-View (BEV) rendering.
2. **Python Optical Metrology & Linear-Rail Analysis Package (`src/vehicle_speed/`)** — strictly typed (`mypy --strict`, `ruff`, **94.7% test coverage** across 85 unit/integration tests) pinhole geometry, Joseph-form 6-state 3D Kalman filter, ESP32 serial telemetry protocol, and automated CAD rail-calibrated benchtop kinematics analysis.
3. **Open-Hardware Mechatronic Ground-Truth Testbed (`firmware/`, `models_3d/`)** — ESP32 + TMC2208 + NEMA17 + T8 leadscrew (`400 step/mm`) + dual Ø12 mm linear rails (`70.0 mm` axis spacing), complete with parametric 3D-printable CAD files (`.STEP`, `.STL`, `.3MF`) for controlled micro-scale kinematic verification (`5–70 mm/s`).

---

## System Architecture

```text
Goruntu-Isleme-Hiz-Tespiti/
├── yeni/                              # Pure-Rust real-time 3D speed & BEV engine (55 unit tests)
│   ├── models/
│   │   ├── MANIFEST.md                # Active vs. legacy ONNX model lineage & metrics
│   │   ├── active/                    # Production models (loaded automatically by Rust)
│   │   │   ├── vision/                # yolo26s.onnx, geocalib_fields.onnx
│   │   │   ├── cpe/                   # cpe_v2.onnx (+meta.json), cpe_micro_v2.onnx
│   │   │   ├── sgpe/                  # sgpe_v1.onnx, sgpe_v2.onnx
│   │   │   └── nrc/                   # nrc_universal_v6.onnx (5-domain), nrc_micro_v6.onnx
│   │   └── archive/                   # Preserved legacy weights (cpe_v1/, nrc_legacy/ v1–v5)
│   ├── assets/                        # Local sample media & demo session files
│   ├── src/
│   │   ├── main.rs                    # CLI (--auto / --vlm / --preset / --render-video / --no-render)
│   │   ├── bin/                       # batch_runner, utfpr_eval, brno_eval
│   │   ├── yolo/                      # ONNX object detection (YOLO26s via tract-onnx)
│   │   ├── helper/ask_qwen.rs         # One-shot Visual-Anchor VLM v2 + AutoScale + GeoCalib
│   │   ├── geometry/                  # Pinhole, roll derotation, MotionVP, SGPE v1/v2 ONNX
│   │   ├── cpe/                       # 12-feature silhouette/ellipse extractor & Z²-CPE v2 ONNX
│   │   ├── tracker/                   # MultiObjectTracker, χ² Dual-Depth, 3D Kalman, NRC v6 ONNX
│   │   ├── video/                     # Side-by-side HUD & IPM Bird's-Eye-View (BEV) renderer
│   │   └── train/                     # PyTorch training & ONNX export (CPE v2 + Universal NRC v6)
│   └── Cargo.toml
├── datasets/                          # Benchmarks & versioned processed feature tables
│   ├── README.md                      # 5-level dataset inventory & download notes
│   ├── rig -> ../Hiz_Tespiti_Final_Videolar
│   ├── vs13/, forespeed/, utfpr/, brnocompspeed/
│   └── processed/
│       ├── SCHEMA.md                  # Exact column & gate specification for CPE/NRC CSVs
│       ├── v1_pre_brno/               # Pre-BrnoCompSpeed (4-domain) feature tables & summaries
│       └── v2_with_brno/              # Unified 5-domain (CPE v2 + BrnoCompSpeed) tables
├── paper/jrtip/                       # Springer JRTIP manuscript (EN/TR, figures, scripts)
├── src/vehicle_speed/                 # Python optical geometry, Joseph Kalman, telemetry & rig analysis
├── firmware/                          # PlatformIO ESP32 + TMC2208 ping-pong motion firmware
├── models_3d/                         # Parametric FreeCAD models (.STEP, .STL, .3MF) for linear-rail rig
├── scripts/                           # Dataset collection & batch linear-rail video analysis tools
├── tests/                             # 85 unit & integration tests (pytest, >=85% coverage gate)
└── docs/                              # Engineering governance, architecture figures & research reports
```

---

## Key Technical Components

| Component | Role | Active Artifact |
| :--- | :--- | :--- |
| **Visual-Anchor VLM v2 + AutoScale** (`ask_qwen.rs`) | One-shot $t=0$ visual-anchor scene & scale prior bootstrapping (`qwen3.8:27b`) | Local Ollama HTTP API |
| **Pure-Rust GeoCalib + MotionVP** (`geometry/`) | Object-agnostic gravity pitch/roll + closed-form vanishing-point focal recovery | `active/vision/geocalib_fields.onnx` |
| **SGPE v1 + v2** (`geometry/sgpe.rs`) | $O(N)$ closed-form horizon pitch self-calibration ($35\,\mu\text{s/frame}$) | `active/sgpe/sgpe_v{1,2}.onnx` (`36 KB` + `14 KB`) |
| **Z²-CPE v2** (`cpe/`) | Hybrid 3D laser-gate + self-supervised $b_h$-normalized ground contact point estimator (`420,829` frames) | `active/cpe/cpe_v2.onnx` (`304 KB`) / `cpe_micro_v2.onnx` (`16 KB`) |
| **Roll-Derotated Dual-Depth $\chi^2$ + 3D Kalman** (`tracker/`) | Ground-sharpness-modulated inverse-variance fusion with border-clipping failover (`0.30 µs/frame`) | Pure Rust (`f64`) |
| **UniversalPhysicsNRC v6** (`nrc.rs`, `train_universal_nrc.py`) | 5-domain scale-invariant log-speed residual $v_{\text{nrc}} = v_{\text{raw}}\exp(\hat{s}(\Pi))$ (`14 µs/frame`) | `active/nrc/nrc_universal_v6.onnx` (`461 KB`) / `nrc_micro_v6.onnx` (`45 KB`) |
| **Selective Uncertainty Gate** (`tracker/mod.rs`) | MAD-based speed uncertainty $\pm\sigma_v$ and Risk-Coverage abstention gate | Pure Rust (`f64`) |

See [yeni/models/MANIFEST.md](yeni/models/MANIFEST.md) for the complete active vs. archived model lineage and [datasets/README.md](datasets/README.md) for dataset organization.

---

## Quick Start

### 1. Rust Real-Time Engine (`yeni/`)

```bash
cd yeni

# Run Rust unit tests (55 tests)
cargo test --release

# Build optimized release binaries (yeni, batch_runner, utfpr_eval, brno_eval)
cargo build --release --bins

# Analyze a video with automatic scene parameters or presets
./target/release/yeni -v path/to/video.mp4 --width-mm 2060 --hfov 64.5 --cam-height-mm 1200 --auto-sgpe --render-video -o output/demo

# Batch evaluation on a benchmark directory
./target/release/batch_runner ../datasets/vs13 --out output/vs13_eval
```

### 2. Python Metrology & Linear-Rail Package (`src/vehicle_speed/`)

```bash
# Install dependencies (Python >= 3.10, recommended 3.12)
uv sync --extra dev

# Run quality gates (ruff, mypy strict, pytest >= 85% coverage)
uv run ruff check .
uv run mypy
uv run pytest --cov=vehicle_speed
```

---

## Five-Level Validation Ladder & Benchmarks

This project is evaluated under a strictly leak-free protocol across five heterogeneous sensing regimes spanning $5\,\text{mm/s}$ to $144\,\text{km/h}$ ($>20{,}000$ verified passes; raw videos are not bundled in this repository and must be obtained from their official authors):

1. **Level 1 — Open-Hardware ESP32 Linear-Rail Rig (`models_3d/`, `firmware/`, `datasets/rig/`)** — Controlled micro-scale benchtop kinematics (`5–70 mm/s`, CAD `70.0 mm` rail self-calibration, held-out natural-wood domain shift, and actuator saturation diagnosis).
2. **Level 2 — VS13 (`datasets/vs13/`)** — Complete 400-video / 13-vehicle audio-video roadside benchmark (`30–105 km/h`, 4-tier prior decomposition + 13-vehicle LOVO) — Đukanović et al. (2022).
3. **Level 3 — ForeSpeed (`datasets/forespeed/`)** — 110 deduplicated multi-camera forensic CCTV streams across 5 digital/analog cameras (Physical-Pass CV, LOCO, zero-shot transfer) — Iuliani et al. (2025).
4. **Level 4 — UTFPR / Luvizon (`datasets/utfpr/`)** — 5 unedited 1080p multi-lane urban gantry sessions (`884` certified inductive-loop passes across cars & motorcycles, overcast & harsh-sunlight days) — Luvizon et al. (2017).
5. **Level 5 — BrnoCompSpeed (`datasets/brnocompspeed/`)** — All 21 multi-lane highway camera sessions (`21,039` optical-laser-verified vehicles, `40.1–144.0 km/h`, session-grouped OOF + zero-calibration `GeoCalib + MotionVP`) — Sochor et al. (2019), `doi:10.1109/TITS.2018.2825609`.

### Acknowledgments
We gratefully thank **Dr. Jakub Špaňhel** and the **Graph@FIT research group at Brno University of Technology (FIT VUT)** for granting academic access to the full **BrnoCompSpeed** dataset.

---

## Engineering Standards & License

* All contributors and automated tools adhere to the engineering contract in [.coderules](.coderules).
* Licensed under **AGPL-3.0-or-later** — see [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
