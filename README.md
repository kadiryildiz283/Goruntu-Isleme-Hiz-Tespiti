# Real-Time Monocular 3D Speed Estimation & Mechatronic Ground-Truth Platform

[![CI](https://github.com/kadiryildiz283/Goruntu-Isleme-Hiz-Tespiti/actions/workflows/ci.yml/badge.svg)](https://github.com/kadiryildiz283/Goruntu-Isleme-Hiz-Tespiti/actions)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL_3.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](yeni/Cargo.toml)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](pyproject.toml)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-strict-blue)](https://mypy.readthedocs.io/)

An open-source research and engineering platform for **real-time, calibration-light monocular 3D object and vehicle speed estimation**, combining:

1. **Pure-Rust + ONNX Real-Time Inference Engine (`yeni/`)** — zero Python runtime overhead via `tract-onnx` and `rayon` multi-threading, executing object detection (`YOLO26s` / `PomponLab`), two-stage automatic ground-plane & pitch calibration (**SGPE v1/v2**), self-supervised $Z^2$-Jacobian-weighted contact-point estimation (**CPE**), $\chi^2$ dual-depth consistency verification with border-clipping failover, adaptive-$R$ 3D Kalman filtering, scale-invariant multiplicative log-residual calibration (**Universal NRC**), selective uncertainty gating, optional one-shot local VLM scene bootstrapping, and live Inverse Perspective Mapping (IPM) Bird's-Eye-View (BEV) rendering.
2. **Python Optical Metrology & Linear-Rail Analysis Package (`src/vehicle_speed/`)** — strictly typed (`mypy --strict`, `ruff`, **94.7% test coverage** across 85 unit/integration tests) pinhole geometry, Joseph-form 6-state 3D Kalman filter, ESP32 serial telemetry protocol, and automated CAD rail-calibrated benchtop kinematics analysis.
3. **Open-Hardware Mechatronic Ground-Truth Testbed (`firmware/`, `models_3d/`)** — ESP32 + TMC2208 + NEMA17 + T8 leadscrew (`400 step/mm`) + dual Ø12 mm linear rails (`70.0 mm` axis spacing), complete with parametric 3D-printable CAD files (`.STEP`, `.STL`, `.3MF`) for controlled micro-scale kinematic verification (`5–70 mm/s`).

---

## System Architecture

```text
Goruntu-Isleme-Hiz-Tespiti/
├── yeni/                          # Pure-Rust real-time 3D speed & BEV engine (39 unit tests)
│   ├── src/
│   │   ├── main.rs                # CLI (--auto / --vlm / --preset / --render-video / --no-render)
│   │   ├── bin/batch_runner.rs    # Multi-dataset batch evaluation & feature extraction runner
│   │   ├── yolo/                  # ONNX object detection (YOLO26s via tract-onnx)
│   │   ├── helper/ask_qwen.rs     # One-shot local VLM scene & scale bootstrapping
│   │   ├── geometry/              # Pinhole camera, ground-plane ray-casting, SGPE v1/v2 ONNX
│   │   ├── cpe/                   # 12-feature silhouette/ellipse extractor & Z²-CPE ONNX estimator
│   │   ├── tracker/               # χ² Dual-Depth verifier, Adaptive-R 3D Kalman, Universal NRC ONNX
│   │   ├── video/                 # Side-by-side HUD & IPM Bird's-Eye-View (BEV) renderer
│   │   └── train/                 # PyTorch training, calibration & ONNX export (CPE + Universal NRC)
│   └── Cargo.toml
├── src/vehicle_speed/             # Python optical geometry, Joseph Kalman, telemetry & rig analysis
│   ├── geometry.py                # Zero-dependency pinhole projection & Z² uncertainty propagation
│   ├── filters/kalman.py          # 6-state constant-velocity 3D Kalman filter (Joseph stabilized)
│   ├── rig_analysis.py            # CAD rail self-calibration, CIE-LAB detection & pass segmentation
│   ├── telemetry/                 # ESP32 JSON protocol, ground-truth step kinematics & serial reader
│   ├── nrc/                       # Lightweight NumPy residual calibrator
│   └── pipeline.py                # End-to-end offline/online evaluation pipeline
├── firmware/                      # PlatformIO ESP32 + TMC2208 ping-pong motion firmware
├── models_3d/                     # Parametric FreeCAD models (.STEP, .STL, .3MF) for linear-rail rig
├── scripts/                       # Dataset collection & batch linear-rail video analysis tools
├── tests/                         # 85 unit & integration tests (pytest, >=85% coverage gate)
└── docs/                          # Engineering governance, architecture figures & research reports
```

---

## Key Technical Components

| Component | Role | Runtime Format |
| :--- | :--- | :--- |
| **One-Shot Local VLM** (`ask_qwen.rs`) | Optional $t=0$ scene & object-scale prior bootstrapping from a single frame | Local Ollama HTTP API |
| **SGPE v1 + v2** (`sgpe.rs`) | Two-stage automatic camera pitch & ground-plane calibration from trajectories | ONNX (`37 KB` + `15 KB`) |
| **Z²-CPE** (`cpe/`) | 12 silhouette/ellipse features predicting ground contact point $(u, v) \pm (\sigma_u, \sigma_v)$ | ONNX (`16 KB` / `311 KB`) |
| **Dual-Depth $\chi^2$ + Adaptive 3D Kalman** (`tracker/`) | Inverse-variance fusion of pinhole size depth and ground ray depth with clipping failover | Pure Rust (`f64`) |
| **Universal Multiplicative NRC** (`nrc.rs`, `train_universal_nrc.py`) | Scale-invariant log-speed residual $v_{\text{nrc}} = v_{\text{raw}}\exp(\hat{s}(\Pi))$ with exact $v=0$ fixed point & learned confidence weights | ONNX (`17 KB` MCU / `460 KB` Deep) |
| **Selective Uncertainty Gate** (`tracker/mod.rs`) | MAD-based speed uncertainty $\pm\sigma_v$ and low-confidence rejection gate | Pure Rust (`f64`) |

---

## Quick Start

### 1. Rust Real-Time Engine (`yeni/`)

```bash
cd yeni

# Run Rust unit tests (39 tests)
cargo test --release

# Build optimized release binaries
cargo build --release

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

## Benchmarks & Evaluation Datasets

This project is evaluated across multiple heterogeneous sensing regimes (datasets are not bundled in this repository and must be obtained from their official authors):

* **VS13** — Audio-video roadside vehicle speed benchmark (13 vehicles, 30–105 km/h).
* **ForeSpeed** — Multi-camera forensic CCTV vehicle speed dataset (digital & analog surveillance cameras, varying FPS/resolutions).
* **BrnoCompSpeed** — Large-scale multi-vehicle traffic surveillance benchmark (LiDAR optical-gate ground truth; evaluation integration in progress).
* **Open-Hardware Linear-Rail Rig (`models_3d/`, `firmware/`)** — Controlled benchtop verification (`5–70 mm/s`, CAD `70.0 mm` rail self-calibration).

---

## Engineering Standards & License

* All contributors and automated tools adhere to the engineering contract in [.coderules](.coderules).
* Licensed under **AGPL-3.0-or-later** — see [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
