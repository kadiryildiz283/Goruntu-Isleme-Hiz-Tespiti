# ONNX Model Envanteri (`yeni/models/`)

Bu dizin, saf Rust (`tract_onnx`) çıkarım motorunun kullandığı tüm güncel (`active/`) ve geçmiş (`archive/`) ONNX ağırlıklarını düzenli biçimde ayırır. `yeni/src/helper/ask_qwen.rs::resolve_path` fonksiyonu öncelikle `models/active/*` alt dizinlerini, ardından geriye dönük uyumluluk için `models/archive/*` alt dizinlerini arar.

## 1. Aktif Üretim Modelleri (`models/active/`)

| Kategori | Dosya | Boyut | Eğitim Veri Seti & Mimari | Rol |
|---|---|---:|---|---|
| **Vision** | `active/vision/yolo26s.onnx` | 36.5 MB | COCO 80-sınıf (`640×640` letterbox) | Çoklu-sınıf nesne tespiti (otomobil, kamyon, otobüs, motosiklet, bisiklet, yaya) |
| **Vision** | `active/vision/geocalib_fields.onnx` | 112.7 MB | ETH CVG GeoCalib (ECCV 2024, Apache-2.0) | Tek kareden yerçekimi yönü (`pitch`, `roll`) ve odak perspektif alanı kestirimi |
| **CPE** | `active/cpe/cpe_v2.onnx` + `cpe_v2.meta.json` | 303.6 KB | **Hibrit 420.829 satır**: VS13 (16.991) + ForeSpeed (1.413) + **BrnoCompSpeed 3B lazer-kapı (402.425)** | $Z^2$-duyarlı alt-piksel zemin temas noktası kestiricisi (`12 -> 4`, fail-closed meta sözleşmeli) |
| **CPE** | `active/cpe/cpe_micro_v2.onnx` | 16.0 KB | Aynı 420.829 hibrit veri seti (ultra kompakt MLP) | Gömülü/düşük bellekli cihazlar için hafif CPE varyantı |
| **SGPE** | `active/sgpe/sgpe_v1.onnx` | 36.3 KB | Öz-denetimli aday nokta kalite ve ağırlıklandırma ağı (`14 -> 3`) | Ufuk regresyonu nokta güven skoru ve Huber IRLS ağırlığı |
| **SGPE** | `active/sgpe/sgpe_v2.onnx` | 14.3 KB | Küme düzeyinde ufuk/eğim artık iyileştirici (`7 -> 2`) | Kapalı-form trigonometrik medyan etrafında $\pm 0.15^\circ$ sınırlı eğim ince ayarı |
| **NRC** | `active/nrc/nrc_universal_v6.onnx` | 460.5 KB | **5-Domain Birleşik (431.382 satır)**: Rig (5–70 mm/s) + VS13 + ForeSpeed + UTFPR + **BrnoCompSpeed (21 oturum, 40–144 km/h)** + Clean-Physics Prior (`d=128`, 3 Pre-LN ResBlock) | Ölçekten bağımsız çarpımsal log-hız artık kalibratörü (`14 -> 24 boyutsuz -> [dv, w]`, $v_{\mathrm{raw}}=0 \Rightarrow \Delta v \equiv 0$) |
| **NRC** | `active/nrc/nrc_micro_v6.onnx` | 45.3 KB | Aynı 5-Domain birleşik eğitim seti (`d=32`, 2 Pre-LN ResBlock) | Mikro/uç donanımlar için kompakt NRC varyantı |

## 2. Arşivlenmiş Eski Sürümler (`models/archive/`)

Karşılaştırma, ablasyon ve tekrarlanabilirlik amacıyla saklanır; üretim varsayılanı değildir:

- **`archive/cpe_v1/`**:
  - `cpe_v1.onnx` + `cpe_v1.meta.json` (303.6 KB), `cpe_micro_v1.onnx` (16.0 KB) — Yalnızca VS13 + ForeSpeed kinematik öz-denetimiyle (`18.404` satır) eğitilen ilk CPE sürümü.
- **`archive/nrc_legacy/`**:
  - `nrc_v1_vehicle_only.onnx` (323.7 KB), `nrc_v1_dual_head.onnx` (26.0 KB), `nrc_v1_micro_resmlp.onnx` (25.9 KB) — İlk araç-odaklı toplamsal/çift-başlı denemeler.
  - `nrc_v2_deep_physics.onnx` (460.2 KB), `nrc_v2_universal.onnx` (273.4 KB) — İlk çarpımsal log-hız evrensel prototipler.
  - `nrc_v5_leakfree.onnx` (273.4 KB), `nrc_v5_micro_leakfree.onnx` (45.3 KB) — JRTIP v1 (Brno öncesi 4-domain: Rig + VS13 + ForeSpeed + UTFPR, `d=96`) sızıntısız şampiyon modelleri.
  - `nrc_v6_3domain_exp.onnx` (460.1 KB), `nrc_v6_micro_3domain_exp.onnx` (49.3 KB) — İlk BrnoCompSpeed 3-domain (VS13 + ForeSpeed + Brno, Rig/UTFPR hariç) ara deneyi.

## 3. Kesin Katman-Dışı (Strict OOF) Performans Özeti (`jrtip_v2`)

| Model | VS13 (`N=400`) | ForeSpeed (`N=92` Pass-CV) | UTFPR (`N=854` Oturum OOF) | BrnoCompSpeed (`N=18,669` Oturum OOF) | Rig (`N=14` / Ahşap Test) |
|---|---:|---:|---:|---:|---:|
| **Ham Fizik (`CPE v1`)** | 2.14 km/h | 17.38 km/h | 4.56 km/h | 10.61 km/h (`13.12%`) | 1.23 mm/s / `1.00%` |
| **Ham Fizik (`CPE v2`)** | 2.12 km/h | 16.67 km/h | 4.48 km/h | **9.16 km/h** (`11.35%`, `-13.7%`) | 1.23 mm/s / `1.00%` |
| **`nrc_micro_v6.onnx` (`45.3 KB`, `d=32`)** | 1.51 km/h | — | 1.48 km/h | 5.37 km/h (`6.72%`) | 0.49 mm/s (`2.53%`) / `0.71%` |
| **`nrc_universal_v6.onnx` (`460.5 KB`, `d=128`)** | **1.21 km/h** (`1.92%`, LOVO `1.63`) | **1.43 km/h** (`2.94%`, LOCO `4.55`) | **1.57 km/h** (`3.73%`, LOVO `1.31`) | **4.87 km/h** (`Med 3.92`, `6.12%`, `p < 1e-10`) | **0.37 mm/s** (`1.52%`) / **`0.61%`** |
