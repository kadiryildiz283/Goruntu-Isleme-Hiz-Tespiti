"""Eğitilmiş CPE modelinin kalite testi (taban çizgisine karşı).

Girdi: ``<sürüm>.onnx`` + oturum klasörleri (session.json + cpe_features.csv [+ gt_contacts.csv]).
Çıktı: terminal raporu ve isteğe bağlı JSON (``--report``): etiket türüne göre temas piksel hatası
(model vs taban çizgisi), 1σ/2σ kapsama.

Örnek:
    python evaluate_cpe.py artifacts/cpe_v1/cpe_v1.onnx data/test_oturumu --report rapor.json

Not: Altın etiket (gt_contacts.csv) yoksa değerlendirme sözde etiketlere göre yapılır; bu, modelin
etiket üreticisini ne kadar taklit ettiğini ölçer, gerçek doğruluğu değil.
Rapor bunu ayrıca belirtir.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from cpe.calibrate import evaluate
from cpe.contract import ONNX_INPUT_NAME, ONNX_OUTPUT_NAME
from cpe.labels import KIND_ANALYTIC, KIND_GOLD, KIND_TEMPORAL, build_labels
from cpe.session import load_session

KIND_NAMES = {KIND_GOLD: "gold", KIND_ANALYTIC: "analytic", KIND_TEMPORAL: "temporal"}


def main(argv: list[str] | None = None) -> int:
    """Değerlendirmeyi çalıştırır.

    Returns:
        Çıkış kodu (0 = başarılı).
    """
    p = argparse.ArgumentParser(description="CPE modelini taban çizgisine karşı değerlendirir.")
    p.add_argument("model", type=Path)
    p.add_argument("data", nargs="+", type=Path)
    p.add_argument("--report", type=Path, default=None)
    args = p.parse_args(sys.argv[1:] if argv is None else argv)

    sess = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    report: dict[str, object] = {"model": str(args.model), "sessions": {}}
    for d in args.data:
        session = load_session(d)
        labels = build_labels(session)
        pred = sess.run(
            [ONNX_OUTPUT_NAME], {ONNX_INPUT_NAME: session.table.features.astype(np.float32)}
        )[0].astype(np.float64)
        per_kind: dict[str, dict[str, float]] = {}
        for k, name in KIND_NAMES.items():
            m = labels.kind == k
            if m.any():
                per_kind[name] = evaluate(pred[m], labels.target[m], session.table.bbox[m, 3])
        has_gold = "gold" in per_kind
        report_sessions = report["sessions"]
        assert isinstance(report_sessions, dict)
        report_sessions[session.name] = {
            "fully_measured": session.fully_measured,
            "has_gold_labels": has_gold,
            "by_label_kind": per_kind,
        }
        print(f"\n[{session.name}] ölçümlü={session.fully_measured} altın_etiket={has_gold}")
        for name, mtr in per_kind.items():
            print(
                f"  {name:9s} n={int(mtr['n']):4d}  "
                f"model med/p90={mtr['model_median_px']:.1f}/{mtr['model_p90_px']:.1f}px  "
                f"taban med/p90={mtr['baseline_median_px']:.1f}/{mtr['baseline_p90_px']:.1f}px  "
                f"kapsama 1σ/2σ={mtr['coverage_1sigma']:.2f}/{mtr['coverage_2sigma']:.2f}"
            )
        if not has_gold:
            print(
                "  NOT: altın etiket yok; sonuçlar sözde etiketlere göredir "
                "(gerçek doğruluk kanıtı değildir)."
            )
    if args.report:
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
