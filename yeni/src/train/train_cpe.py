"""CPE eğitim komut satırı aracı.

Girdi: bir veya daha fazla oturum klasörü; her biri ``session.json`` + ``cpe_features.csv``
(+ isteğe bağlı ``gt_contacts.csv``) içerir. ``cpe_features.csv`` Rust pipeline'ı ile üretilir:
    cargo run --release --bin yeni -- data/<oturum>/video.mp4 all \\
        --session data/<oturum>/session.json --out data/<oturum>
Çıktı: ``artifacts/<sürüm>/<sürüm>.onnx``, ``<sürüm>.meta.json`` ve ``metrics.json``.

Örnek:
    python train_cpe.py data/oturum1 data/oturum2 --version cpe_v1

Fail-Closed kuralları:
    - Varsayılmış (assumed) değer içeren oturumlar reddedilir
      (``--allow-assumed`` yalnızca duman testi içindir).
    - Etiketli satır sayısı ``--min-labels`` altındaysa eğitim yapılmaz
      (``--allow-small`` duman testi içindir).
    Bu bayraklarla üretilen modelin meta.json'unda ``"smoke_test": true`` yazar.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from cpe.calibrate import evaluate, fit_sigma_scale
from cpe.dataset import SplitConfig, build_dataset
from cpe.export import export_model, sha256_file
from cpe.labels import KIND_ANALYTIC, KIND_GOLD, KIND_TEMPORAL, LabelConfig, build_labels
from cpe.model import TrainConfig, predict, train_model
from cpe.session import load_session

HERE = Path(__file__).resolve().parent


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Komut satırı argümanlarını ayrıştırır."""
    p = argparse.ArgumentParser(description="CPE modelini eğitir, kalibre eder ve ONNX'e aktarır.")
    p.add_argument("data", nargs="+", type=Path, help="oturum klasörleri")
    p.add_argument("--version", default="cpe_v1", help="model sürüm adı (dosya adı kökü)")
    p.add_argument(
        "--out", type=Path, default=None, help="çıktı klasörü (varsayılan artifacts/<sürüm>)"
    )
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--min-labels", type=int, default=300, help="eğitim için gereken en az etiketli satır"
    )
    p.add_argument(
        "--allow-assumed",
        action="store_true",
        help="varsayılmış değerli oturumları kabul et (duman testi)",
    )
    p.add_argument("--allow-small", action="store_true", help="az etiketle eğit (duman testi)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Eğitim akışını çalıştırır: yükle → etiketle → böl → eğit → kalibre et → aktar.

    Returns:
        Çıkış kodu (0 = başarılı).
    """
    args = parse_args(sys.argv[1:] if argv is None else argv)
    out_dir: Path = args.out or HERE / "artifacts" / args.version
    label_cfg, split_cfg = LabelConfig(), SplitConfig(seed=args.seed)
    train_cfg = TrainConfig(epochs=args.epochs, seed=args.seed)

    sessions = [load_session(d) for d in args.data]
    assumed = [s.name for s in sessions if not s.fully_measured]
    if assumed and not args.allow_assumed:
        print(
            f"HATA: varsayılmış değer içeren oturumlar: {assumed}. Ölçümlü session.json gerekir.",
            file=sys.stderr,
        )
        return 2

    pairs = [(s, build_labels(s, label_cfg)) for s in sessions]
    kinds: Counter[str] = Counter()
    for _, lab in pairs:
        kinds.update(
            {
                "gold": int((lab.kind == KIND_GOLD).sum()),
                "analytic": int((lab.kind == KIND_ANALYTIC).sum()),
                "temporal": int((lab.kind == KIND_TEMPORAL).sum()),
            }
        )
    ds = build_dataset(pairs, split_cfg)
    print(
        f"Etiketler: {dict(kinds)} | veri kümesi: {len(ds)} satır "
        f"(train={len(ds.subset('train'))}, val={len(ds.subset('val'))}, "
        f"test={len(ds.subset('test'))})"
    )
    if len(ds) < args.min_labels and not args.allow_small:
        print(
            f"HATA: {len(ds)} etiketli satır < --min-labels {args.min_labels}. "
            "Daha fazla ölçümlü video gerekir.",
            file=sys.stderr,
        )
        return 3

    tr, va, te = ds.subset("train"), ds.subset("val"), ds.subset("test")
    result = train_model(tr.x, tr.y, tr.w, va.x, va.y, va.w, train_cfg)
    s = fit_sigma_scale(predict(result.model, va.x), va.y, va.w)
    result.model.set_sigma_scale(s)
    metrics = {
        "val": evaluate(predict(result.model, va.x), va.y, va.bbox_h),
        "test": evaluate(predict(result.model, te.x), te.y, te.bbox_h),
    }
    smoke = bool(assumed) or len(ds) < args.min_labels
    extra: dict[str, object] = {
        "smoke_test": smoke,
        "training": {
            "sessions": [
                {
                    "name": se.name,
                    "features_sha256": sha256_file(se.features_path),
                    "fully_measured": se.fully_measured,
                }
                for se in sessions
            ],
            "label_counts": dict(kinds),
            "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)},
            "best_epoch": result.best_epoch,
            "best_val_nll": result.best_val_nll,
            "label_config": asdict(label_cfg),
            "split_config": asdict(split_cfg),
            "train_config": asdict(train_cfg),
        },
        "metrics": metrics,
    }
    onnx_path, meta_path = export_model(
        result.model, out_dir, args.version, np.vstack([va.x, te.x]), extra
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"σ ölçeği s={s:.3f} | en iyi epoch={result.best_epoch}")
    print(json.dumps(metrics, indent=2))
    print(f"Model: {onnx_path}\nMeta : {meta_path}")
    if smoke:
        print(
            "UYARI: DUMAN TESTİ modeli (varsayılmış sahne veya az veri). "
            "Kalite değerlendirmesinde kullanılamaz."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
