# Kutsal Amaç — 14 Öznitelikli NRC (Neural Residual Corrector) Eğitim & Model Arena Raporu

**Tarih:** 2 Kasım 2026  
**Eğitim Sunucusu:** `172.16.10.142` (`ozgaisrv02pc` — NVIDIA GeForce RTX 5090 32 GB VRAM, CUDA 13.3, PyTorch 2.11.0+cu130)  
**Ana Eğitim Veri Seti:** [`yeni/output/master_nrc_dataset.csv`](file:///home/kadir/Goruntu-Isleme-Hiz-Tespiti/yeni/output/master_nrc_dataset.csv) (**37.435 satır** ham çıkarım, **37.199 satır** fiziksel sınır doğrulamasından geçmiş eğitim verisi)

---

## 1. Veri Seti Kapsamı ve Kalite Özeti

| Veri Seti | İşlenen Video Sayısı | Temiz NRC Satırı | Hız Aralığı | Kamera ve Sahne Özellikleri |
| :--- | :---: | :---: | :---: | :--- |
| **`VS13`** ([`output/vs13_full/all_nrc_dataset.csv`](file:///home/kadir/Goruntu-Isleme-Hiz-Tespiti/yeni/output/vs13_full/all_nrc_dataset.csv)) | **268 / 268** | **16.034** | `30.0 – 105.0 km/h` | 8 araç sınıfı (`CitroenC4Picasso`, `KiaSportage`, `Mazda3`, `MercedesAMG550`, `MercedesGLA`, `NissanQashqai`, `OpelInsignia`, `Peugeot208`, `Peugeot3008`), 1920x1080 @ 29.97 FPS, radar yer gerçeği etiketli. |
| **`ForeSpeed`** ([`output/forespeed_labeled/all_nrc_dataset.csv`](file:///home/kadir/Goruntu-Isleme-Hiz-Tespiti/yeni/output/forespeed_labeled/all_nrc_dataset.csv)) | **372 / 372** | **21.165** | `46.7 – 49.9 km/h` | 5 CCTV güvenlik kamerası (`Eufy`, `Kasa`, `Lorex`, `Ring`, `Swann`), `5 – 30 FPS`, `704x480` – `2304x1296` çözünürlük, `T1` (düşük perspektif) ve `T2` (güçlü perspektif) geçişleri. |
| **TOPLAM (`master_nrc_dataset.csv`)** | **640 Video** | **37.199 Satır** | `30.0 – 105.0 km/h` | Sızıntısız 5-Katlı Video Doğrulama (`5-Fold StratifiedGroupKFold`). |

---

## 2. Eğitim Metodolojisi (`2D Hız x Derinlik Ağırlıklandırması`)

1. **Sızıntısız Doğrulama (`5-Fold StratifiedGroupKFold`):**
   - Aynı videonun tek bir karesi bile hem eğitim (`train`) hem doğrulama (`validation`) kümesinde yer almamıştır.
   - Videolar yer gerçeği hızlarına göre sıralanıp 5 katmana dengeli dağıtılmıştır.
2. **İki Boyutlu Örnek Ağırlıklandırması ($w_i = w_{\text{bin}} \cdot w_{\text{hız}} \cdot w_{\text{derinlik}} \cdot w_{\text{veriseti}}$):**
   - **Hız Dilimi Dengesi ($w_{\text{bin}}$):** `ForeSpeed` videolarının `46–50 km/h` bandındaki yoğunluğunun `VS13`'ün `30–105 km/h` hız çeşitliliğini ezmesini önlemek için ters karekök frekans ağırlığı uygulanmıştır.
   - **Düşük Hız Bağıl Hata Duyarlılığı ($w_{\text{hız}} = 1 + 18 / \max(v_{\text{kmh}}, 25)$):** Düşük hızlarda (`30–50 km/h`) yüzdesel hatayı (MAPE) düşürmek için kayıp fonksiyonuna `Huber + 2.5 * Bağıl Hata` eklenmiştir.
   - **Derinlik ($Z$) Güven Bölgesi ($w_{\text{derinlik}}$):** $Z \in [10\text{m}, 42\text{m}]$ bölgesi vurgulanmış, $Z^2$ belirsizliğiyle ölçeklenen ağırlıklı medyan birleştirmesi kullanılmıştır.

---

## 3. Model Arena Sonuçları (5-Fold Out-Of-Fold Video ve Kare Performansı)

| Mimari / Eğitim Düzeni | ONNX Dosyası & Boyutu | `VS13` (268 Video) MAE | `VS13` RMSE | `VS13` MAPE (%) | `ForeSpeed` CCTV MAE | `ForeSpeed` MAPE (%) | **GENEL MAE** | **GENEL MAPE** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Ham Fizik Motoru (NRC Öncesi)** | — | `3.88 km/h` | `4.35 km/h` | `%6.05` | `12.11 km/h` | `%25.05` | **`8.07 km/h`** | **`%15.74`** |
| **1. `Physics-Ridge (Poly2 Baseline)`** | — | `2.17 km/h` | `3.01 km/h` | `%3.36` | `8.05 km/h` | `%16.64` | **`5.17 km/h`** | **`%10.13`** |
| **2. `Micro-ResMLP (14->64->32->1)`** *(Mikroçip / MCU)* | [`nrc_micro_resmlp.onnx`](file:///home/kadir/Goruntu-Isleme-Hiz-Tespiti/yeni/src/nrc_micro_resmlp.onnx) (`17.4 KB`) | **`1.05 km/h`** | **`1.52 km/h`** | **`%1.71`** | **`0.69 km/h`** | **`%1.44`** | **`0.87 km/h`** | **`%1.57`** |
| **3. `Deep-Physics-ResNet (20->128->128->64->1)`** *(Şampiyon)* | [`nrc_deep_physics.onnx`](file:///home/kadir/Goruntu-Isleme-Hiz-Tespiti/yeni/src/nrc_deep_physics.onnx) (`315.8 KB`) | **`0.88 km/h`** 🏆 | **`1.33 km/h`** 🏆 | **`%1.48`** 🏆 | **`0.51 km/h`** 🏆 | **`%1.05`** 🏆 | **`0.69 km/h`** 🏆 | **`%1.26`** 🏆 |
| **4. `Dual-Head Uncertainty NRC (dv + log_var)`** | [`nrc_dual_head.onnx`](file:///home/kadir/Goruntu-Isleme-Hiz-Tespiti/yeni/src/nrc_dual_head.onnx) (`17.0 KB`) | **`1.03 km/h`** | **`1.57 km/h`** | **`%1.63`** | **`0.81 km/h`** | **`%1.67`** | **`0.92 km/h`** | **`%1.65`** |

---

## 4. Derinlik ($Z$) ve Hız ($v$) Uzayı Kırılım Analizi (`VS13` — 268 Video)

### A. Derinlik ($Z: 55\text{m} \to 8\text{m}$) Boyutunda Kare Bazlı MAE (km/h)
| Derinlik Bölgesi | Ham Fizik Motoru | `Micro-ResMLP` (`17 KB`) | `Deep-Physics-ResNet` (`315 KB`) | Hata Azalma Oranı |
| :--- | :---: | :---: | :---: | :---: |
| **Uzak Mesafe ($Z = 35\text{m} - 85\text{m}$)** | `8.84 km/h` | `3.08 km/h` | **`2.83 km/h`** | **-%68.0** |
| **Orta Mesafe ($Z = 20\text{m} - 35\text{m}$)** | `3.20 km/h` | `1.66 km/h` | **`1.47 km/h`** | **-%54.1** |
| **Yakın Mesafe ($Z = 2\text{m} - 20\text{m}$)** | `4.91 km/h` | `1.23 km/h` | **`1.08 km/h`** | **-%78.0** |

### B. Hız Dilimi ($30\text{ km/h} \to 105\text{ km/h}$) Boyutunda Video Bazlı Bağıl Hata (MAPE %)
| Hız Dilimi | Ham Fizik Motoru MAPE | `Dual-Head NRC` MAPE | `Micro-ResMLP` MAPE | `Deep-Physics-ResNet` MAPE |
| :--- | :---: | :---: | :---: | :---: |
| **Düşük Hız (`30 – 50 km/h`)** | `%8.54` | **`%2.62`** | `%2.98` | **`%2.64`** |
| **Orta Hız (`50 – 80 km/h`)** | `%5.07` | `%1.22` | `%1.26` | **`%1.18`** |
| **Yüksek Hız (`80 – 105 km/h`)** | `%5.56` | `%1.47` | `%1.41` | **`%1.05`** |

---

## 5. Üretilen ONNX ve JSON Model Dosyaları

1. **ONNX Modelleri (Doğrudan `tract_onnx` ile YOLO gibi yüklenir, Girdi: `[1, 14] f32`, Çıktı: `[1, 2] f32 -> [delta_v_m_s, confidence_weight]`):**
   - Varsayılan / Şampiyon Model: [`yeni/src/nrc_deep_physics.onnx`](file:///home/kadir/Goruntu-Isleme-Hiz-Tespiti/yeni/src/nrc_deep_physics.onnx) (`315 KB`)
   - Mikroçip / MCU Modeli: [`yeni/src/nrc_micro_resmlp.onnx`](file:///home/kadir/Goruntu-Isleme-Hiz-Tespiti/yeni/src/nrc_micro_resmlp.onnx) (`17.4 KB`)
   - Çift Başlıklı Belirsizlik Modeli: [`yeni/src/nrc_dual_head.onnx`](file:///home/kadir/Goruntu-Isleme-Hiz-Tespiti/yeni/src/nrc_dual_head.onnx) (`17.0 KB`)
2. **JSON Ağırlık ve Metrik Arşivleri:**
   - [`yeni/output/arena_summary.json`](file:///home/kadir/Goruntu-Isleme-Hiz-Tespiti/yeni/output/arena_summary.json)
   - [`yeni/output/nrc_deep_physics_model.json`](file:///home/kadir/Goruntu-Isleme-Hiz-Tespiti/yeni/output/nrc_deep_physics_model.json)
   - [`yeni/output/nrc_micro_resmlp_model.json`](file:///home/kadir/Goruntu-Isleme-Hiz-Tespiti/yeni/output/nrc_micro_resmlp_model.json)
   - [`yeni/output/nrc_dual_head_model.json`](file:///home/kadir/Goruntu-Isleme-Hiz-Tespiti/yeni/output/nrc_dual_head_model.json)
