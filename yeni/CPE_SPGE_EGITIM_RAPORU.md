# SPGE & $Z^2$-Duyarlı CPE (Contact Point Estimator) Eğitim ve ONNX Entegrasyon Raporu

**Tarih:** 2 Kasım 2026  
**Eğitim Sunucusu:** `172.16.10.142` (`NVIDIA GeForce RTX 5090`, PyTorch `2.11.0+cu130`, ONNX `1.23.2`)  
**Veri Seti:** `master_cpe_dataset.csv` (`21,512` temiz yörünge karesi, `442` video — `VS13` + `ForeSpeed`)  
**Model Sözleşmesi:** `src/cpe/model.rs` (`12` Kutsal CPE Özniteliği $\to 4$ Çıktı: `du_over_h`, `dv_over_h`, `log_sigma_u_over_h`, `log_sigma_v_over_h`)

---

## 1. Problemin Tanımı: Neden $Z_{\text{ground}}$ Uzak Mesafede Iraksıyordu?

Kamera referanslı zemin düzlemi (`GroundPlane::ray_cast`) denkleminde bir pikselin $(u, v)$ zeminle kesişim derinliği:

$$Z_{\text{temas}} = \frac{f_y \cdot h_{\text{cam}}}{(v - c_y)\cos\theta_{\text{pitch}} + f_y\sin\theta_{\text{pitch}}}$$

Denklemin `v`'ye göre türevi (Jakobiyen) alındığında, piksel hatasının ($\Delta v$) 3B derinlik hatasına ($\Delta Z$) etkisi **mesafenin karesiyle ($Z^2$)** büyür:

$$\left|\frac{\partial Z_{\text{ground}}}{\partial v}\right| = \frac{Z_{\text{temas}}^2 \cos\theta_{\text{pitch}}}{f_y \cdot h_{\text{cam}}}$$

Kalibrasyon öncesi taban çizgisinde (`Baseline`) iki temel sorun bulunuyordu:
1. **SPGE (Ufuk/Eğim) Hatası:** `VS13` videolarında kamera eğimi $\theta_{\text{pitch}} = 0.0^\circ$ varsayıldığı için ufuk çizgisi tam $c_y = 540\text{ px}$ üzerinde kalıyordu. Araç $40\text{ m}$ mesafedeyken kutu tabanı $v = 541\text{ px}$ olduğunda payda $D = 1.0\text{ px}$ oluyor ve $Z_{\text{ground}} = 1,825,809\text{ mm}$ ($1.82\text{ km}$) olarak patlıyordu; $Z > 41\text{ m}$ mesafelerde ise $v < 540\text{ px}$ olduğu için ışın gökyüzüne gidiyor (`None`) ve çift derinlik doğrulaması (`is_on_ground`) tamamen devre dışı kalıyordu.
2. **Kutu Tabanı vs. Gerçek Tekerlek-Zemin Temas Noktası Kayması (`dv_over_h`):** YOLO sınırlayıcı kutusunun alt kenarı (`baseline_v`), gölge, tampon sarkması ve perspektif açısı nedeniyle gerçek tekerlek temas noktasından sapmaktadır.

---

## 2. Aşama 1: SPGE (Scene Pitch & Ground Estimator) Kalibrasyonu

RTX 5090 üzerinde tüm `VS13` ve `ForeSpeed` yörüngelerinin kinematik $(X(t), Z(t))$ doğruları IRLS (Iteratively Reweighted Least Squares) ile fit edilerek her kamera grubu için ufuk tekilliğini ortadan kaldıran optimal kamera eğim açıları ($\theta_{\text{pitch}}^*$) çözülmüştür:

| Veri Seti | Kamera Kurulumu | Kamera Yüksekliği ($h_{\text{cam}}$) | Eski Varsayılan Pitch | SPGE Kalibre Pitch ($\theta_{\text{pitch}}^*$) | Yeni Ufuk Çizgisi ($v_{\text{horizon}}$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **VS13** | GoPro Hero5 Session (1080p Linear, HFOV $64.5^\circ$) | $1200.0\text{ mm}$ | $0.00^\circ$ (Assumed) | **$1.45^\circ$** | **$501.5\text{ px}$** |
| **ForeSpeed** | CCTV Sabit Kameralar ($2.5\text{ m}$ direk) | $2500.0\text{ mm}$ | $15.00^\circ$ (Assumed) | **$19.60^\circ$** | **$162.0\text{ px}$** |

---

## 3. Aşama 2: $Z^2$-Jakobiyen Kayıp Fonksiyonu ve RTX 5090 Model Arenası

CPE sinir ağı sadece 2B piksel farkını değil, doğrudan **3B metrik zemin ışını derinlik hatasını** ve **heteroskedastik belirsizliği ($\sigma_u, \sigma_v$)** optimize eden aşağıdaki fizik-bilgili kayıp fonksiyonu ile eğitilmiştir:

$$\mathcal{L}_{\text{CPE}} = w(Z)\cdot\text{SmoothL1}(\widehat{\text{dv\_over\_h}} - \text{dv\_over\_h}^*) + 3.0 \cdot w(Z)\cdot\text{SmoothL1}\left(\frac{1}{Z_{\text{true}}} \left|\frac{\partial Z}{\partial v}\right| h_{\text{bbox}} (\widehat{\text{dv\_over\_h}} - \text{dv\_over\_h}^*)\right) + 0.5\cdot\mathcal{L}_{\text{uncertainty}}(\log\sigma_u, \log\sigma_v)$$

### 5-Katlı Sızıntısız Video Doğrulama (5-Fold GroupKFold) Sonuçları

| Model / Mimari | ONNX Boyutu | Temas Noktası Hatası (`dv_px_mae`) | $Z_{\text{ground}}$ Medyan Bağıl Hata | Uzak Mesafe ($Z \ge 30\text{m}$) $Z_{\text{ground}}$ Hatası | Tüm Yörüngede $\chi^2$ Tutarlılık (`is_on_ground`) | Uzak Mesafede ($Z \ge 30\text{m}$) `is_on_ground` | VS13 `is_on_ground` Oranı |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0A. Eski Taban Çizgisi (`pitch=0°`, Baseline)** | — | $67.32\text{ px}$ | $\%42.02$ | $\%54.97$ | $\%49.93$ | $\%27.86$ | $\%43.44$ |
| **0B. Sadece SPGE (`pitch=1.45°`, Baseline)** | — | $67.32\text{ px}$ | $\%38.78$ | $\%52.19$ | $\%50.27$ | $\%30.85$ | $\%47.85$ |
| **1. Linear-CPE (`12 -> 4`)** | $4.2\text{ KB}$ | $74.51\text{ px}$ | $\%24.67$ | $\%11.72$ | $\%73.59$ | $\%89.50$ | $\%80.14$ |
| **2. Micro-CPE-MLP (`12 -> 64 -> 32 -> 4`)** | $16.3\text{ KB}$ | $16.30\text{ px}$ | $\%4.80$ | $\%4.87$ | $\%93.85$ | $\%98.30$ | $\%99.41$ |
| **3. Deep-$Z^2$-CPE-ResNet (`12->128->128->64->4`)** 🏆 | **$310.8\text{ KB}$** | **$10.31\text{ px}$** (VS13: **$3.73\text{ px}$**) | **$\%2.06$** (VS13: **$\%1.60$**) | **$\%1.77$** | **$\%94.71$** | **$\%99.85$** | **$\%99.77$** |

---

## 4. Canlı Rust Boru Hattı Karşılaştırması (Önce vs. Sonra)

`Mazda3_103.MP4` videosunda ($Z: 68\text{ m} \to 3.7\text{ m}$) eski taban çizgisi ile yeni `cpe_v1.onnx` + SPGE entegrasyonunun kare bazlı karşılaştırması:

| Kare | Mesafe ($Z_{\text{pinhole}}$) | Eski `Z_ground` (`pitch=0°`, Baseline) | Eski Fark (`discrepancy_pct`) | Eski `is_on_ground` | Yeni `Z_ground` (`cpe_v1.onnx` + SPGE) | Yeni Fark (`discrepancy_pct`) | Yeni $\chi^2$ | Yeni `is_on_ground` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **78** | $67.81\text{ m}$ | `None` (Ufuk üstü) | — | `false` | **$65.55\text{ m}$** | **$\%3.3$** | $0.110$ | **`true`** |
| **90** | $54.72\text{ m}$ | `None` (Ufuk üstü) | — | `false` | **$54.20\text{ m}$** | **$\%1.0$** | $0.017$ | **`true`** |
| **100** | $47.26\text{ m}$ | `None` (Ufuk üstü) | — | `false` | **$46.92\text{ m}$** | **$\%0.7$** | $0.010$ | **`true`** |
| **103** | $44.56\text{ m}$ | $1,825.81\text{ m}$ ($1.82\text{ km}$!) | $\%97.8$ | `false` | **$43.45\text{ m}$** | **$\%2.5$** | $0.124$ | **`true`** |
| **110** | $38.99\text{ m}$ | $260.83\text{ m}$ | $\%86.4$ | `false` | **$38.69\text{ m}$** | **$\%0.8$** | $0.012$ | **`true`** |
| **120** | $30.88\text{ m}$ | $96.10\text{ m}$ | $\%71.5$ | `false` | **$29.80\text{ m}$** | **$\%3.5$** | $0.265$ | **`true`** |
| **131** | $20.39\text{ m}$ | $50.72\text{ m}$ | $\%59.8$ | `false` | **$20.28\text{ m}$** | **$\%0.5$** | $0.005$ | **`true`** |
| **136** | $15.91\text{ m}$ | $28.53\text{ m}$ | $\%48.2$ | `false` | **$15.91\text{ m}$** | **$\%0.0$** | $0.000$ | **`true`** |
| **141** | $11.81\text{ m}$ | $19.63\text{ m}$ | $\%44.4$ | `false` | **$11.92\text{ m}$** | **$\%0.8$** | $0.011$ | **`true`** |

---

## 5. Üretilen Dosyalar ve Kod Entegrasyonu

1. **ONNX Modelleri ve Meta Sözleşmesi:**
   - `yeni/src/cpe_v1.onnx` (`310.8 KB` — Şampiyon `Deep-Z2-CPE-ResNet`, normalizasyon graf içine gömülü `normalization_baked: true`)
   - `yeni/src/cpe_v1.meta.json` (`src/cpe/model.rs` `validate_meta` sözleşmesiyle birebir uyumlu)
   - `yeni/src/cpe_micro_v1.onnx` (`16.3 KB` — Mikroçip/Gömülü sistemler için alternatif `Micro-CPE-MLP`)
2. **Veri Seti ve Özet:**
   - `yeni/output/master_cpe_dataset.csv` (`21,512` satır, `442` video)
   - `yeni/output/cpe_arena_summary.json`
3. **Rust Entegrasyonu ve Tam Veri Seti Yeniden Eğitim (RTX 5090):**
   - `yeni/src/cpe/model.rs`: `CpeEstimator::load` içine `OnceLock` tabanlı model önbellekleme (`CACHED_CPE`) ve `CpeEstimator::default_model_path()` eklendi; `test_learned_cpe_v1_onnx_inference` birim testi eklendi.
   - `yeni/src/bin/batch_runner.rs`: `build_vs13_scene` (`pitch_deg = 1.45°`) ve `build_forespeed_scene` (`pitch_deg = 19.6°`) SPGE kalibrasyonlarıyla güncellendi ve `cpe_model` otomatik olarak `cpe_v1.onnx`'e bağlandı.
   - **RTX 5090 Üzerinde 640 Videonun Yeniden Oynatılması ve NRC v2 ONNX Eğitimi:** Tüm `59,159` kare üzerinde `cpe_v1.onnx` GPU çıkarımı (`0.085s`) + `DualDepthVerifier` + `KalmanFilter3D` çalıştırılarak `master_nrc_dataset.csv` güncellendi ve `nrc_deep_physics.onnx`, `nrc_micro_resmlp.onnx`, `nrc_dual_head.onnx` modelleri bu yeni çift-derinlik füzyon dağılımına göre yeniden eğitildi (`Genel MAE: 0.69 km/h, MAPE: %1.24`; `ForeSpeed MAE: 0.46 km/h, MAPE: %0.95`; `Canlı Mazda3 MAE: 0.18 km/h, MAPE: %0.29`).
   - Tüm 34 birim testi (`cargo test --release`) sıfır uyarı ile geçti.
