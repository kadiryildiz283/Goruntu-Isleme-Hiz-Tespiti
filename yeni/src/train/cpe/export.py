"""ONNX dışa aktarımı ve meta.json üretimi.

Girdi: eğitilmiş ``CpeNet`` (normalizasyon + σ ölçeği tamponlarda), meta bilgileri.
Çıktı: ``<out_dir>/<version>.onnx`` ve ``<out_dir>/<version>.meta.json``
    meta örneği: {"schema": "cpe_meta", "model_version": "cpe_v1", "feature_version": 1,
                  "feature_names": [...], "outputs": [...], "normalization_baked": true, ...}

Dışa aktarım sonrası onnxruntime çıktısı torch çıktısıyla karşılaştırılır (en fazla 1e-4 fark).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
import torch

from cpe.contract import (
    FEATURE_NAMES,
    FEATURE_VERSION,
    META_SCHEMA,
    ONNX_INPUT_NAME,
    ONNX_OUTPUT_NAME,
    OUTPUT_NAMES,
)
from cpe.model import CpeNet, predict

if TYPE_CHECKING:
    from pathlib import Path

FloatArray = npt.NDArray[np.float64]


class ExportError(RuntimeError):
    """ONNX çıktısı torch ile uyuşmadığında fırlatılır."""


def sha256_file(path: Path) -> str:
    """Dosyanın SHA-256 özetini döner (eğitim verisi izlenebilirliği için)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_model(
    model: CpeNet, out_dir: Path, version: str, probe_x: FloatArray, extra_meta: dict[str, object]
) -> tuple[Path, Path]:
    """Modeli ONNX'e aktarır, onnxruntime ile doğrular ve meta.json yazar.

    Args:
        model: eğitilmiş ve kalibre edilmiş model.
        out_dir: çıktı klasörü.
        version: model sürüm adı (dosya adı kökü), ör. "cpe_v1".
        probe_x: doğrulama için örnek öznitelikler (M, 12).
        extra_meta: meta.json'a eklenecek eğitim/metrik bilgileri.

    Returns:
        (onnx yolu, meta yolu)

    Raises:
        ExportError: onnxruntime çıktısı torch çıktısından 1e-4'ten fazla saparsa.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{version}.onnx"
    meta_path = out_dir / f"{version}.meta.json"
    model.eval()
    dummy = torch.zeros(1, len(FEATURE_NAMES), dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy,),
        str(onnx_path),
        input_names=[ONNX_INPUT_NAME],
        output_names=[ONNX_OUTPUT_NAME],
        dynamic_axes={ONNX_INPUT_NAME: {0: "batch"}, ONNX_OUTPUT_NAME: {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_out = sess.run([ONNX_OUTPUT_NAME], {ONNX_INPUT_NAME: probe_x.astype(np.float32)})[0]
    torch_out = predict(model, probe_x)
    max_diff = float(np.max(np.abs(onnx_out - torch_out)))
    if max_diff > 1e-4:
        raise ExportError(f"ONNX/torch uyuşmazlığı: en büyük fark {max_diff}")
    meta: dict[str, object] = {
        "schema": META_SCHEMA,
        "model_version": version,
        "feature_version": FEATURE_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "outputs": list(OUTPUT_NAMES),
        "normalization_baked": True,
        "sigma_scale": float(torch.exp(model.log_sigma_scale).item()),
        "onnx_torch_max_abs_diff": max_diff,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **extra_meta,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return onnx_path, meta_path
