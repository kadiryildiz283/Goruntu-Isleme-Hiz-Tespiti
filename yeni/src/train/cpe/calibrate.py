"""Belirsizlik kalibrasyonu ve değerlendirme metrikleri.

Girdi: model tahmini (N, 4), hedef (N, 2), ağırlık (N,), kutu yükseklikleri (piksel).
Çıktı: σ ölçeği ``s`` (doğrulama kümesinde) ve metrik sözlükleri (piksel hatası, kapsama oranları).

Kalibrasyon: normalize artık z = r/σ için E[z²] = 1 olmalıdır. Ağırlıklı en çok olabilirlik çözümü
kapalı formdadır: s² = Σ w·z² / (2·Σ w)  (iki eksen).
Kalibrasyon yalnızca doğrulama kümesinde yapılır; test kümesi raporlama içindir.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def fit_sigma_scale(pred: FloatArray, target: FloatArray, weight: FloatArray) -> float:
    """Doğrulama kümesinde σ ölçeğini kapalı formda hesaplar.

    Raises:
        ValueError: ağırlık toplamı sıfırsa veya sonuç sonlu değilse.
    """
    sw = float(weight.sum())
    if sw <= 0:
        raise ValueError("kalibrasyon için pozitif ağırlık gerekir")
    z2 = ((target - pred[:, :2]) / np.exp(pred[:, 2:])) ** 2
    s = math.sqrt(float((weight[:, None] * z2).sum()) / (2.0 * sw))
    if not math.isfinite(s) or s <= 0:
        raise ValueError(f"geçersiz σ ölçeği: {s}")
    return s


def evaluate(pred: FloatArray, target: FloatArray, bbox_h: FloatArray) -> dict[str, float]:
    """Model ve taban çizgisi (düzeltme = 0) için piksel hatası ve kapsama metriklerini hesaplar.

    Returns:
        Sözlük: model/taban medyan-p90 temas hatası (px), 1σ/2σ kapsama (eksen başına ortalama), n.
    """
    if len(target) == 0:
        return {"n": 0.0}
    res_px = (target - pred[:, :2]) * bbox_h[:, None]
    base_px = target * bbox_h[:, None]
    err = np.linalg.norm(res_px, axis=1)
    base_err = np.linalg.norm(base_px, axis=1)
    z = np.abs((target - pred[:, :2]) / np.exp(pred[:, 2:]))
    return {
        "n": float(len(target)),
        "model_median_px": float(np.median(err)),
        "model_p90_px": float(np.percentile(err, 90)),
        "baseline_median_px": float(np.median(base_err)),
        "baseline_p90_px": float(np.percentile(base_err, 90)),
        "coverage_1sigma": float(np.mean(z <= 1.0)),
        "coverage_2sigma": float(np.mean(z <= 2.0)),
    }
