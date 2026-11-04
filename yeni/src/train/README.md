# CPE Eğitim Altyapısı (`yeni/src/train/`)

Zemin Temas Noktası Kestiricisi (CPE) için eğitim, kalibrasyon ve dışa aktarım araçları.
`kutsal_amac.md` CPE tanımı: **12 öznitelik → temas noktası düzeltmesi + belirsizlik**.

> **Durum:** Altyapı hazır, eğitim yapılmadı. Ölçümlü videolar geldiğinde aşağıdaki akış çalıştırılır.

## Temel ilke: öznitelikleri yalnızca Rust üretir

```text
video.mp4 + session.json ──(Rust: yeni)──► cpe_features.csv ──(Python: train_cpe.py)──► cpe_vN.onnx + cpe_vN.meta.json
                                                                                              │
                         session.json içindeki "cpe_model": "cpe_vN.onnx" ◄───────────────────┘ (Rust yükler)
```

- 12 öznitelik `src/cpe/features.rs` içinde hesaplanır. Python bunları **hesaplamaz**, CSV'den okur.
  Böylece eğitimdeki ve çalışma anındaki öznitelikler birebir aynıdır.
- Öznitelik hesabı değişirse `FEATURE_VERSION` artırılır. Eski modeller Rust'ta **yüklenmez** (Fail-Closed).
- `tests/test_contract.py`, Python sabitlerini Rust kaynağıyla karşılaştırır.

## Oturum klasörü sözleşmesi

```text
data/<oturum>/
├── video.mp4            # ölçümlü video (depoya girmez)
├── session.json         # ölçümler: her değer "source": "measured" olmalı
├── cpe_features.csv     # Rust üretir
└── gt_contacts.csv      # (isteğe bağlı) frame_idx,u,v — altın temas noktaları
```

`session.json` örneği (Rust `src/scene.rs` ile aynı şema):

```json
{
  "ball_diameter_mm": {"value": 85.0, "source": "measured"},
  "camera": {"fx": {"value": 481.6, "source": "measured"}, "fy": {"value": 481.6, "source": "measured"},
             "cx": {"value": 239.0, "source": "measured"}, "cy": {"value": 425.0, "source": "measured"}},
  "ground": {"camera_height_mm": {"value": 310.0, "source": "measured"},
             "pitch_deg": {"value": 48.0, "source": "measured"}},
  "cpe_model": null
}
```

`camera` için `fx/fy/cx/cy` yerine `{"hfov_deg": {...}}` da verilebilir.

### Etiket üretimi için gereken minimum ölçümler

| Ölçüm | Neden gerekli |
| :--- | :--- |
| Kamera iç parametreleri (fx, fy, cx, cy veya HFOV) | Temas pikseli geometrisi. f'deki %1 hata ≈ 0.3 px etiket hatası |
| Kameranın aşağı bakış açısı (`pitch_deg`) | Zemin normali. Bu olmadan etiket üretilmez (`LabelError`) |
| Kamera yüksekliği (`camera_height_mm`) | Zor karelerde zemin düzleminde zamansal interpolasyon ve mm/s ölçek |
| Top çapı | Temas pikseli için **gerekmez**; Pinhole derinliği ve hız için gerekir |

## Çalıştırma

```bash
# 1) Öznitelikleri üret (yeni/ klasöründen)
cargo run --release --bin yeni -- src/train/data/oturum1/video.mp4 all \
    --session src/train/data/oturum1/session.json --out src/train/data/oturum1

# 2) Eğit + kalibre et + ONNX'e aktar (yeni/src/train/ klasöründen, kökteki .venv ile)
../../../.venv/bin/python train_cpe.py data/oturum1 data/oturum2 --version cpe_v1

# 3) Kalite testi (ayrı bir test oturumunda)
../../../.venv/bin/python evaluate_cpe.py artifacts/cpe_v1/cpe_v1.onnx data/test1 --report rapor.json

# 4) Kullan: session.json içine  "cpe_model": "<yol>/cpe_v1.onnx"  yaz ve Rust'ı çalıştır
```

## Etiket kademeleri (`cpe/labels.py`)

| Tür | Kaynak | Ağırlık |
| :--- | :--- | :--- |
| `gold` | `gt_contacts.csv` | 1.0 |
| `analytic` | Temiz karede silüet elipsi + f + pitch → π(C + R·n) | kalite² · (1 − örtülme) |
| `temporal` | Komşu güvenilir karelerin zemin noktalarından doğrusal interpolasyon | 0.5 · e^(−boşluk/4) |

## Model çıktısı

`[du/h, dv/h, log σu/h, log σv/h]`. Burada h kutu yüksekliği, referans nokta kutunun alt-ortasıdır.
Normalizasyon ve σ ölçeği ONNX içine gömülüdür (`normalization_baked: true`).

## Güvenlik kapıları (Fail-Closed)

- `assumed` değer içeren oturum → eğitim reddedilir (`--allow-assumed` sadece duman testi içindir).
- Etiketli satır sayısı < `--min-labels` (varsayılan 300) → eğitim yapılmaz (`--allow-small` sadece duman testi içindir).
- Bu bayraklarla üretilen modelde `meta.json` içine `"smoke_test": true` yazılır.
- ONNX çıktısı torch çıktısından 1e-4'ten fazla saparsa dışa aktarım hata verir.

## Testler

```bash
../../../.venv/bin/python -m pytest -q tests
```

## Bilinen eksikler (sonraki adım)

- **Veri artırma** (yapay bulanıklık, kenar kırpma, örtme) henüz yok. Rust tarafında görüntü düzeyinde
  yapılmalıdır; aksi halde öznitelikler tek kaynak olmaktan çıkar.
- **Altın etiket aracı** (`tools/annotate_gold.py`) henüz yok.
- **Kamera kayması:** El kamerasında kare stabilizasyonu yok. Ölçümlü videolar **tripodla** çekilmelidir.
