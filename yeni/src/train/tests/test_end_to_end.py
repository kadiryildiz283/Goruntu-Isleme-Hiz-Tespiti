"""Uçtan uca altyapı testi.

Sentetik oturum → etiket → bölme → eğitim → kalibrasyon → ONNX → değerlendirme.

Girdi: ``cpe.synthetic`` ile üretilen geçici oturum.
Çıktı: test sonucu. Bu test modelin gerçek doğruluğunu DEĞİL, boru hattının bütünlüğünü sınar.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import evaluate_cpe
import numpy as np
import onnxruntime as ort
import pytest
import train_cpe
from cpe.contract import (
    FEATURE_NAMES,
    FEATURE_VERSION,
    META_SCHEMA,
    ONNX_INPUT_NAME,
    ONNX_OUTPUT_NAME,
    OUTPUT_NAMES,
)
from cpe.labels import KIND_ANALYTIC, LabelError, build_labels
from cpe.session import SessionError, load_session
from cpe.synthetic import write_synthetic_session

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(scope="module")
def synth_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Paylaşılan sentetik oturum klasörü."""
    return write_synthetic_session(tmp_path_factory.mktemp("s1") / "synthetic_s1")


def test_labels_recover_true_contact(synth_dir: Path) -> None:
    """Analitik etiketler gerçek temas noktasını yakalamalı ve taban çizgisinden farklı olmalı."""
    session = load_session(synth_dir)
    labels = build_labels(session)
    analytic = labels.kind == KIND_ANALYTIC
    assert analytic.mean() > 0.9
    shift_px = np.abs(labels.target[analytic, 1] * session.table.bbox[analytic, 3])
    assert np.median(shift_px) > 5.0  # eğik bakışta temas noktası kutunun altından yukarıda


def test_train_export_evaluate_pipeline(synth_dir: Path, tmp_path: Path) -> None:
    """Eğitim betiği ONNX + geçerli meta üretmeli; ONNX torch ile aynı çıktıyı vermeli."""
    out = tmp_path / "artifacts"
    code = train_cpe.main(
        [
            str(synth_dir),
            "--version",
            "cpe_test",
            "--out",
            str(out),
            "--epochs",
            "150",
            "--allow-small",
        ]
    )
    assert code == 0
    meta = json.loads((out / "cpe_test.meta.json").read_text())
    assert meta["schema"] == META_SCHEMA
    assert meta["feature_version"] == FEATURE_VERSION
    assert tuple(meta["feature_names"]) == FEATURE_NAMES
    assert tuple(meta["outputs"]) == OUTPUT_NAMES
    assert meta["normalization_baked"] is True
    assert meta["onnx_torch_max_abs_diff"] < 1e-4
    sess = ort.InferenceSession(str(out / "cpe_test.onnx"), providers=["CPUExecutionProvider"])
    y = sess.run([ONNX_OUTPUT_NAME], {ONNX_INPUT_NAME: np.zeros((3, 12), dtype=np.float32)})[0]
    assert y.shape == (3, 4) and np.all(np.isfinite(y))
    # Sentetik veride model taban çizgisinden iyi olmalı (öğrenme sinyali var mı kontrolü)
    test_m = meta["metrics"]["test"]
    assert test_m["model_median_px"] < test_m["baseline_median_px"]
    assert (
        evaluate_cpe.main(
            [str(out / "cpe_test.onnx"), str(synth_dir), "--report", str(tmp_path / "r.json")]
        )
        == 0
    )


def test_assumed_session_rejected(synth_dir: Path, tmp_path: Path) -> None:
    """Varsayılmış değerli oturum, açık izin olmadan eğitimde reddedilmeli (Fail-Closed)."""
    d = tmp_path / "assumed"
    d.mkdir()
    (d / "cpe_features.csv").write_text((synth_dir / "cpe_features.csv").read_text())
    s = json.loads((synth_dir / "session.json").read_text())
    s["ball_diameter_mm"]["source"] = "assumed"
    (d / "session.json").write_text(json.dumps(s))
    assert train_cpe.main([str(d), "--out", str(tmp_path / "o"), "--allow-small"]) == 2


def test_missing_ground_and_bad_version_fail_closed(synth_dir: Path, tmp_path: Path) -> None:
    """Zemin yoksa etiket üretilmemeli; öznitelik sürümü uyuşmazsa tablo reddedilmeli."""
    d = tmp_path / "noground"
    d.mkdir()
    s = json.loads((synth_dir / "session.json").read_text())
    s["ground"] = None
    (d / "session.json").write_text(json.dumps(s))
    text = (synth_dir / "cpe_features.csv").read_text()
    (d / "cpe_features.csv").write_text(text)
    with pytest.raises(LabelError):
        build_labels(load_session(d))
    lines = text.splitlines()
    header = lines[0].split(",")
    vi = header.index("feature_version")
    bad = [lines[0]] + [
        ",".join(c if j != vi else "99" for j, c in enumerate(row.split(","))) for row in lines[1:]
    ]
    (d / "cpe_features.csv").write_text("\n".join(bad) + "\n")
    with pytest.raises(SessionError):
        load_session(d)
