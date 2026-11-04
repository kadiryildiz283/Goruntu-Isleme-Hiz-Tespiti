"""CPE modeli: 12 öznitelik → (du/h, dv/h, log σu/h, log σv/h), değişken varyanslı Gauss NLL.

Girdi: ham (normalize edilmemiş) 12 öznitelik, (B, 12) float32.
Çıktı: (B, 4) — ``contract.OUTPUT_NAMES`` sırasıyla.

Öznitelik normalizasyonu (ortalama/sapma) ve σ kalibrasyon ölçeği ``log s`` modelin içinde
tampon (buffer) olarak tutulur; ONNX'e gömülür (Rust ham öznitelik besler, ölçek uygulamaz).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

FloatArray = npt.NDArray[np.float64]
LOG_SIGMA_MIN = -8.0
LOG_SIGMA_MAX = 3.0


class CpeNet(nn.Module):
    """Küçük MLP; tek video/az veri için bilinçli olarak düşük kapasiteli."""

    def __init__(self, n_in: int = 12, hidden: int = 32) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(n_in))
        self.register_buffer("std", torch.ones(n_in))
        self.register_buffer("log_sigma_scale", torch.zeros(1))
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 4),
        )

    def set_normalization(self, x: FloatArray) -> None:
        """Eğitim kümesinden öznitelik ortalama/sapmasını ayarlar (sabit öznitelikte sapma=1)."""
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std[std < 1e-8] = 1.0
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.std.copy_(torch.as_tensor(std, dtype=torch.float32))

    def set_sigma_scale(self, s: float) -> None:
        """Kalibrasyon ölçeğini ayarlar (σ ← s·σ)."""
        self.log_sigma_scale.fill_(math.log(s))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Ham öznitelikten düzeltme ve kalibre edilmiş log-σ üretir."""
        z = (x - self.mean) / self.std
        out = self.net(z)
        log_sigma = torch.clamp(out[:, 2:] + self.log_sigma_scale, LOG_SIGMA_MIN, LOG_SIGMA_MAX)
        return torch.cat([out[:, :2], log_sigma], dim=1)


def gaussian_nll(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Ağırlıklı değişken varyanslı Gauss negatif log-olabilirliği (iki eksen toplamı)."""
    mu, log_sigma = pred[:, :2], pred[:, 2:]
    per_axis = 0.5 * ((target - mu) / torch.exp(log_sigma)) ** 2 + log_sigma
    per_row = per_axis.sum(dim=1)
    return (weight * per_row).sum() / weight.sum().clamp_min(1e-12)


@dataclass(frozen=True)
class TrainConfig:
    """Eğitim hiperparametreleri."""

    epochs: int = 400
    lr: float = 3e-3
    weight_decay: float = 1e-4
    patience: int = 40
    hidden: int = 32
    seed: int = 0


@dataclass(frozen=True)
class TrainResult:
    """Eğitim sonucu ve öğrenme eğrisi."""

    model: CpeNet
    best_epoch: int
    best_val_nll: float
    history: list[tuple[int, float, float]]


def _t(a: FloatArray) -> torch.Tensor:
    """numpy → float32 tensör."""
    return torch.as_tensor(a, dtype=torch.float32)


def train_model(
    x_tr: FloatArray,
    y_tr: FloatArray,
    w_tr: FloatArray,
    x_va: FloatArray,
    y_va: FloatArray,
    w_va: FloatArray,
    cfg: TrainConfig,
) -> TrainResult:
    """Tam-yığın (full-batch) Adam ile eğitir, doğrulama NLL'sine göre erken durdurur.

    Raises:
        ValueError: eğitim veya doğrulama kümesi boşsa.
    """
    if len(x_tr) == 0 or len(x_va) == 0:
        raise ValueError("eğitim ve doğrulama kümeleri boş olamaz")
    torch.manual_seed(cfg.seed)
    model = CpeNet(x_tr.shape[1], cfg.hidden)
    model.set_normalization(x_tr)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    xt, yt, wt = _t(x_tr), _t(y_tr), _t(w_tr)
    xv, yv, wv = _t(x_va), _t(y_va), _t(w_va)
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    best_val, best_epoch, since = math.inf, 0, 0
    history: list[tuple[int, float, float]] = []
    for epoch in range(cfg.epochs):
        model.train()
        opt.zero_grad()
        loss = gaussian_nll(model(xt), yt, wt)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            val = float(gaussian_nll(model(xv), yv, wv))
        history.append((epoch, float(loss.detach()), val))
        if val < best_val - 1e-6:
            best_val, best_epoch, since = val, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return TrainResult(model, best_epoch, best_val, history)


def predict(model: CpeNet, x: FloatArray) -> FloatArray:
    """Modeli numpy girdisiyle çalıştırır."""
    with torch.no_grad():
        out: FloatArray = model(_t(x)).numpy().astype(np.float64)
    return out
