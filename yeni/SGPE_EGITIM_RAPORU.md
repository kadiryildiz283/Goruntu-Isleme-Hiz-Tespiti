# SGPE v1 (14→3) & SGPE v2 (7→2) Otomatik Zemin/Ufuk Kalibrasyonu Eğitim ve Entegrasyon Raporu

**Tarih:** 2026-11-02  
**Eğitim Sunucusu:** NVIDIA GeForce RTX 5090 (`172.16.10.142`)  
**Yerel Entegrasyon:** `/home/kadir/Goruntu-Isleme-Hiz-Tespiti/yeni/src/geometry/sgpe.rs`

---

## 1. Mimari Özeti (`kutsal_amac.md` Madde 5 & Madde 7)

`kutsal_amac.md` içerisindeki iki aşamalı **Soft Ground Plane Estimation (SGPE)** ve **Güven / Red Kapısı** mimarisi uçtan uca tamamlanmıştır:

1. **`sgpe_v1.onnx` (`14 öznitelik → 3 çıktı`, `37.1 KB`):**
   - **Girdiler (`14`):** `[u_norm, v_norm, w_norm, h_norm, aspect_ratio, inv_w_norm, du_dt_norm, dv_dt_norm, dw_dt_rel, dh_dt_rel, cpe_quality, ground_prob, occlusion_ratio, yolo_conf]`
   - **Çıktılar (`3`):** `[point_quality, d_sin_pitch, log_sigma_v]` — Aday zemin temas noktasının kalitesi (`[0.02, 1.0]`), yerel ufuk açısı artık düzeltmesi (`[-0.25, +0.25]`) ve normalize dikey konum belirsizliği (`[-6.0, 0.0]`).
2. **`sgpe_v2.onnx` (`7 küme özniteliği → 2 çıktı`, `14.6 KB`):**
   - **Girdiler (`7`):** `[slope_raw, intercept_raw, r2_fit, v_span, inv_w_span, mean_quality, n_points_norm]` (SGPE v1 ağırlıklı IRLS Huber/Theil-Sen regresyon kümesi).
   - **Çıktılar (`2`):** `[est_pitch_deg, est_h_scale]` — Videoya özel kalibre edilmiş kamera eğim açısı ($\theta_{\text{pitch}}$) ve kamera yüksekliği ölçek çarpanı ($h_{\text{scale}}$).
3. **Madde 7 — Hız Belirsizliği ($\pm \sigma_v$) ve Düşük Güven Reddi (`SpeedSummary`):**
   - Her video sonunda medyan mutlak sapma (`MAD`) ve örneklem sayısına dayalı `speed_uncertainty_mm_s`, `confidence_score`, `is_rejected` ve `rejection_reason` alanları hesaplanmaktadır.

---

## 2. RTX 5090 5-Fold Out-Of-Fold (OOF) Karşılaştırma Sonuçları

`VS13` ve `ForeSpeed` veri setlerindeki **451 video yörüngesi** (`52,878` zemin noktası örneği) üzerinde yapılan 5-Katlı Çapraz Doğrulama (`GroupKFold`) sonuçları:

| Kalibrasyon Rejimi | Kamera Eğim Hatası (`pitch_deg MAE`) | Genel `is_on_ground` ($\chi^2 \le 9$) | VS13 `is_on_ground` | ForeSpeed `is_on_ground` | Genel $Z_{\text{ground}}$ Medyan Bağıl Hata |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0A. Kalibrasyonsuz (`0° / 15°`)** | `3.034°` | `%35.40` | `%33.95` | `%36.62` | `%66.21` |
| **0B. Sabit Veri Seti Ortalaması (`1.45° / 19.6°`)** | `2.330°` | `%48.72` | `%79.76` | `%22.75` | `%18.35` |
| **1. `SGPE v1 + v2 ONNX` (Video Başına Otomatik)** 🏆 | **`1.698°`** | **`%52.06`** | **`%79.89`** | **`%28.79`** | **`%18.74`** |

- **SGPE v1 Nokta Kalitesi OOF MAE:** `0.1756`
- **SGPE v1 Ufuk Açısı Artığı (`d_sin_pitch`) OOF MAE:** `0.0229 rad` (`1.31°`)

---

## 3. Canlı Rust Boru Hattı Doğrulaması (`Mazda3` Testi)

`SGPE v1 + v2`, `CPE v1` ve `NRC v2 (Deep-Physics)` modellerinin birlikte çalıştığı canlı Rust test çıktısı:

| Video | Gerçek Hız (GT) | SGPE Otomatik Kalibrasyon | Ham Kalman Hızı | **NRC ONNX Hızı** | **Mutlak Hata** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Mazda3_101.MP4` | `101.0 km/h` | `pitch=1.49°, h_cam=1221mm, R²=1.00` | `84.3 km/h` | **`101.3 km/h`** | **`+0.3 km/h` (`%0.3`)** |
| `Mazda3_103.MP4` | `103.0 km/h` | `pitch=1.51°, h_cam=1229mm, R²=1.00` | `96.3 km/h` | **`102.9 km/h`** | **`-0.1 km/h` (`%0.1`)** |
| `Mazda3_105.MP4` | `105.0 km/h` | `pitch=1.40°, h_cam=1241mm, R²=1.00` | `95.4 km/h` | **`105.4 km/h`** | **`+0.4 km/h` (`%0.4`)** |
| **Ortalama** | — | — | MAE: `11.00 km/h` | **MAE: `0.27 km/h`** | **MAPE: `%0.26`** |
