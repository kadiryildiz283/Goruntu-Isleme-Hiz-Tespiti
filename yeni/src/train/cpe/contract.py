"""Rust ile paylaşılan CPE sözleşme sabitleri.

Girdi: yok (sabitler).
Çıktı: ``FEATURE_VERSION``, ``FEATURE_NAMES`` (12 kutsal öznitelik),
``OUTPUT_NAMES`` (4 model çıktısı), ``META_SCHEMA``.

Bu değerler ``src/cpe/features.rs`` ve ``src/cpe/model.rs`` ile birebir aynı olmak zorundadır.
``tests/test_contract.py`` Rust kaynağını okuyarak eşleşmeyi doğrular.
"""

from __future__ import annotations

from typing import Final

FEATURE_VERSION: Final[int] = 1

FEATURE_NAMES: Final[tuple[str, ...]] = (
    "bbox_cx",
    "bbox_cy",
    "bbox_width",
    "bbox_height",
    "mask_center_x",
    "mask_center_y",
    "ellipse_major",
    "ellipse_minor",
    "mask_quality",
    "ground_prob",
    "occlusion_ratio",
    "yolo_conf",
)

OUTPUT_NAMES: Final[tuple[str, ...]] = (
    "du_over_h",
    "dv_over_h",
    "log_sigma_u_over_h",
    "log_sigma_v_over_h",
)

META_SCHEMA: Final[str] = "cpe_meta"
ONNX_INPUT_NAME: Final[str] = "features"
ONNX_OUTPUT_NAME: Final[str] = "cpe_out"
