"""Python sözleşme sabitlerinin Rust kaynağıyla birebir eşleştiğini doğrular (kayma koruması).

Girdi: ``src/cpe/features.rs`` ve ``src/cpe/model.rs`` kaynak metni.
Çıktı: test sonucu.
"""

from __future__ import annotations

import re
from pathlib import Path

from cpe.contract import FEATURE_NAMES, FEATURE_VERSION, OUTPUT_NAMES

RUST_CPE = Path(__file__).resolve().parents[2] / "cpe"


def _rust_str_array(src: str, const: str) -> tuple[str, ...]:
    """Rust ``const NAME: [&str; N] = [...]`` dizisini ayrıştırır."""
    m = re.search(rf"const {const}: \[&str; \d+\] = \[(.*?)\];", src, re.S)
    assert m, f"{const} Rust kaynağında bulunamadı"
    return tuple(re.findall(r'"([^"]+)"', m.group(1)))


def test_feature_contract_matches_rust() -> None:
    """Öznitelik adları/sırası ve sürümü Rust ile aynı olmalı."""
    src = (RUST_CPE / "features.rs").read_text()
    assert _rust_str_array(src, "FEATURE_NAMES") == FEATURE_NAMES
    m = re.search(r"const FEATURE_VERSION: u32 = (\d+);", src)
    assert m and int(m.group(1)) == FEATURE_VERSION


def test_output_contract_matches_rust() -> None:
    """Model çıktı adları/sırası Rust ile aynı olmalı."""
    src = (RUST_CPE / "model.rs").read_text()
    assert _rust_str_array(src, "OUTPUT_NAMES") == OUTPUT_NAMES
