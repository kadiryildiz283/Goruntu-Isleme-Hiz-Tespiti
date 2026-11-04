"""Veri kümesi kurulumu: oturumları birleştirir ve sızıntısız (zaman bloğu) bölme yapar.

Girdi: ``Session`` + ``Labels`` listeleri.
Çıktı: ``Dataset`` — X (N, 12), y (N, 2), w (N,), split ("train"/"val"/"test"),
kaynak bilgisi.

Bölme kuralı: ardışık kareler aynı bölüme düşer (komşu kare sızıntısını önler). Bloklar, tespit
boşluğunda (> ``break_gap`` kare) veya ``max_block_len`` karede kesilir; bloklar tohumlu karıştırma
ile oranlara göre atanır. Duran top karelerinin çoğu birbirinin kopyası olduğundan seyreltilir.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from cpe.labels import Labels
    from cpe.session import Session

FloatArray = npt.NDArray[np.float64]


class DatasetError(ValueError):
    """Veri kümesi eğitim için yetersiz veya geçersiz olduğunda fırlatılır."""


@dataclass(frozen=True)
class SplitConfig:
    """Bölme ve seyreltme ayarları."""

    val_fraction: float = 0.15
    test_fraction: float = 0.15
    break_gap: int = 2
    max_block_len: int = 45
    static_px: float = 1.0  # bu kadar pikselden az hareket eden kare "durgun" sayılır
    static_keep_every: int = 5  # durgun karelerden her k'ıncısı tutulur
    seed: int = 0


@dataclass(frozen=True)
class Dataset:
    """Birleştirilmiş eğitim tablosu."""

    x: FloatArray
    y: FloatArray
    w: FloatArray
    split: npt.NDArray[np.str_]
    session: npt.NDArray[np.str_]
    frame_idx: npt.NDArray[np.int64]
    bbox_h: FloatArray

    def subset(self, name: str) -> Dataset:
        """Verilen bölümün satırlarını döner."""
        m = self.split == name
        return Dataset(
            self.x[m],
            self.y[m],
            self.w[m],
            self.split[m],
            self.session[m],
            self.frame_idx[m],
            self.bbox_h[m],
        )

    def __len__(self) -> int:
        return int(self.x.shape[0])


def _blocks(frames: npt.NDArray[np.int64], cfg: SplitConfig) -> list[npt.NDArray[np.int64]]:
    """Satır indekslerini ardışık zaman bloklarına ayırır."""
    if frames.size == 0:
        return []
    blocks: list[list[int]] = [[0]]
    for i in range(1, frames.size):
        if frames[i] - frames[i - 1] > cfg.break_gap or len(blocks[-1]) >= cfg.max_block_len:
            blocks.append([])
        blocks[-1].append(i)
    return [np.array(b, dtype=np.int64) for b in blocks]


def _static_mask(session: Session, cfg: SplitConfig) -> npt.NDArray[np.bool_]:
    """Seyreltilecek (atılacak) durgun kareleri işaretler."""
    base = session.table.baseline
    moved = np.r_[np.inf, np.linalg.norm(np.diff(base, axis=0), axis=1)]
    static = moved < cfg.static_px
    drop = np.zeros_like(static)
    run = 0
    for i, s in enumerate(static):
        run = run + 1 if s else 0
        drop[i] = s and (run % cfg.static_keep_every != 0)
    return drop


def build_dataset(pairs: list[tuple[Session, Labels]], cfg: SplitConfig | None = None) -> Dataset:
    """Oturum/etiket çiftlerinden blok-bölmeli veri kümesi kurar.

    Raises:
        DatasetError: hiç etiketli satır yoksa veya val/test bölümleri boş kalırsa.
    """
    cfg = cfg or SplitConfig()
    rng = np.random.default_rng(cfg.seed)
    xs, ys, ws, splits, sess, frames, hs = [], [], [], [], [], [], []
    for session, labels in pairs:
        keep = (labels.weight > 0) & ~_static_mask(session, cfg)
        idx = np.where(keep)[0]
        if idx.size == 0:
            continue
        t = session.table
        blocks = _blocks(t.frame_idx[idx], cfg)
        order = rng.permutation(len(blocks))
        n_test = max(1, round(len(blocks) * cfg.test_fraction)) if len(blocks) >= 3 else 0
        n_val = max(1, round(len(blocks) * cfg.val_fraction)) if len(blocks) >= 3 else 0
        block_split = np.array(["train"] * len(blocks), dtype="<U5")
        block_split[order[:n_test]] = "test"
        block_split[order[n_test : n_test + n_val]] = "val"
        row_split = np.empty(idx.size, dtype="<U5")
        for b, rows in enumerate(blocks):
            row_split[rows] = block_split[b]
        xs.append(t.features[idx])
        ys.append(labels.target[idx])
        ws.append(labels.weight[idx])
        splits.append(row_split)
        sess.append(np.array([session.name] * idx.size))
        frames.append(t.frame_idx[idx])
        hs.append(t.bbox[idx, 3])
    if not xs:
        raise DatasetError("etiketli satır yok")
    ds = Dataset(
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(ws),
        np.concatenate(splits),
        np.concatenate(sess),
        np.concatenate(frames),
        np.concatenate(hs),
    )
    for name in ("val", "test"):
        if not np.any(ds.split == name):
            raise DatasetError(f"'{name}' bölümü boş; daha fazla zaman bloğu/oturum gerekir")
    return ds
