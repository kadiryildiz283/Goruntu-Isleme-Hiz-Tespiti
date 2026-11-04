# Zemin Temas Noktası Kestiricisi (CPE) & Çalışma Senaryosu Durum Raporu

**Tarih:** 30 Ekim 2026  
**Durum:** Temel Altyapı ve Çalışma Senaryosu %100 Tamamlandı — Hassas Ölçümlü Videolar Bekleniyor (Eğitim Henüz Yapılmadı).

---

## 1. Genel Özet ve Mutabakat

Kullanıcı direktifi doğrultusunda:
- **Gerçek eğitim yapılmadı:** Elimizdeki `video1.mp4` halı üzerinde yuvarlanan bir test videosudur; mil düzeneğine ait değildir. Gerçek model, ileride kullanıcı tarafından sağlanacak hassas ölçümlü videolarla eğitilecektir.
- **Eğitim altyapısı ve kod senaryosu kesinleştirildi:** Rust çalışma anı (runtime), Python eğitim altyapısı ve her ikisini sıfır sapmayla birbirine bağlayan veri sözleşmesi (contract) eksiksiz inşa edildi.
- **Fail-Closed Güvencesi:** Sistem varsayımlarla sahte kesinlik üretmez; ölçülmeyen değerler `ASSUMED`, ölçülenler `MEASURED` olarak açıkça etiketlenir. Model yokken güvenli `Baseline` modu çalışır.

---

## 2. Koda Uygulanan Değişiklikler ve Mimari

### A. Oturum ve Sahne Parametreleri (`src/scene.rs`, `src/video1.session.json`)
- **Hardcoded Parametreler Ayıklandı:** Eski kodda sabit yazılmış olan 40 mm top çapı, 65° HFOV, 98.9 mm kamera yüksekliği, 62.8° pitch açısı ve $v > 650 \implies Z \le 95\text{ mm}$ gibi yapay limitler tamamen kaldırıldı.
- **Kaynak İzlenebilirliği (Provenance):** Her parametre `"source": "measured"` veya `"source": "assumed"` olarak ayrıştırıldı.
- `session.json` dosyası `--session <dosya>` argümanı ile komut satırından dinamik olarak verilebilir.

### B. Tek Gerçek Kaynağı Öznitelik Çıkarımı (`src/cpe/features.rs`)
- `kutsal_amac.md` dosyasındaki 12 CPE özniteliği birebir uygulandı (`FEATURE_VERSION = 1`).
- Öznitelikler Python tarafında kesinlikle bağımsız veya tahmini hesaplanmaz; doğrudan Rust motoru tarafından hesaplanıp `output/cpe_features.csv` olarak dışa aktarılır.
- **12 Öznitelik Listesi:**
  1. `norm_bb_cx`: Kutu yatay merkezi ($[0, 1]$)
  2. `norm_bb_cy`: Kutu dikey merkezi ($[0, 1]$)
  3. `norm_bb_w`: Kutu genişliği ($[0, 1]$)
  4. `norm_bb_h`: Kutu yüksekliği ($[0, 1]$)
  5. `aspect_ratio`: Kutu en-boy oranı ($w / h$)
  6. `silh_mu_x`: Siluet yatay kütle merkezi sapması
  7. `silh_mu_y`: Siluet dikey kütle merkezi sapması
  8. `ellipse_axis_ratio`: Uydurulan elipsin eksen oranı ($a / b$)
  9. `ellipse_angle_deg`: Elips yönelim açısı ($[-90^\circ, +90^\circ]$)
  10. `circularity`: Dairesellik skoru ($4\pi A / P^2$)
  11. `ground_prob`: Siluetin alt yarısında zemin olasılığı
  12. `border_clip`: Görüntü sınırına temas eden piksel oranı

### C. Çift Modlu Kestirici (`src/cpe/model.rs`)
- **Baseline Modu (Model Yokken):** Kutu altı noktasını zemin temas noktası kabul eder; belirsizliği geniş tutar ($\sigma_u = 2.5\text{ px}, \sigma_v = 5.0\text{ px}$).
- **Learned Modu (Model Varken):** `tract-onnx` ile ONNX modelini çalıştırır. `meta.json` şemasını, öznitelik sürümünü ve normalizasyon değerlerini doğrulamadan yüklemez.
- Çıktı: $(u, v) \pm (\sigma_u, \sigma_v)$

### D. $\chi^2$ Çift Derinlik Füzyonu ve Kamera Sınırı Düzeltmesi (`src/tracker/dual_depth.rs`)
- **Pinhole ve Zemin Işın Kestirimi:** Her iki kestirim topun merkez derinliği ($Z_{\text{center}}$) cinsinden istatistiksel $\chi^2$ testine sokulur.
- **Kameradan Çıkarken Geriye Gitme Sorunu Çözüldü:** Top $x=0$ sınırından çıkarken kutu genişliği yarıya inip Pinhole derinliğini yapay olarak patlatıyordu ($90 \to 190\text{ mm}$). Kod, `is_clipped` durumunda Pinhole'u otomatik geçersiz kılarak sadece zemin ışın kestirimine güvenir. Ani yön/hız zıplamaları engellendi.
- **Uyarlamalı Kalman Gürültüsü ($R_t$):** Kestirilen temas noktası belirsizliği ($\sigma_u, \sigma_v$) doğrudan Kalman ölçüm kovaryansına aktarılır.

### E. Python Eğitim ve Doğrulama Altyapısı (`yeni/src/train/`)
- `cpe/contract.py`: Rust ile paylaşılan sabitler ve sözleşme.
- `cpe/session.py`: `session.json` ve veri kümesi okuyucu.
- `cpe/geometry.py`: Kapalı form küre izdüşümü ve zemin temas ışın matematiği.
- `cpe/labels.py`: 3 seviyeli etiketleme (altın zemin, analitik küre, zamansal spline).
- `cpe/dataset.py`: Zaman bloklu sızıntısız veri ayrıştırma (train/val).
- `cpe/model.py`: $12 \to 32 \to 32 \to 4$ PyTorch MLP (Heteroskedastik Gaussian NLL kaybı).
- `cpe/calibrate.py`: Sıcaklık ölçekleme ile $\sigma$ güven aralığı kalibrasyonu.
- `cpe/export.py`: Opset 17 ONNX + `meta.json` dışa aktarımı.
- `train_cpe.py` ve `evaluate_cpe.py`: CLI eğitim ve değerlendirme komutları.

---

## 3. Doğrulama ve Test Sonuçları

- **Rust Birim Testleri:** `cargo test` → **28/28 passed** (0 failed).
- **Python Birim Testleri:** `pytest` → **15/15 passed** (0 failed).
- **Uçtan Uca Duman Testi (Smoke Test):** `video1` öznitelikleri üzerinde `--allow-assumed --allow-small` ile başarıyla tamamlandı; `cpe_smoke.onnx` ve `cpe_smoke.meta.json` üretilip doğrulandı.

---

## 4. Kaldığımız Yer: Hassas Ölçümlü Videolar Geldiğinde Ne Yapılacak?

Kullanıcı hassas ölçümlü videoları kaydettiğinde aşağıdaki adımlar izlenecektir:

### Adım 1: Oturum Klasörü Hazırlığı
`src/train/data/<oturum_adi>/` klasörü açılır ve içine video ile fiziksel ölçümler konulur:
```json
// src/train/data/<oturum_adi>/session.json
{
  "ball_diameter_mm": {"value": 85.0, "source": "measured"},
  "camera": {
    "fx": {"value": 481.6, "source": "measured"},
    "fy": {"value": 481.6, "source": "measured"},
    "cx": {"value": 239.0, "source": "measured"},
    "cy": {"value": 425.0, "source": "measured"}
  },
  "ground": {
    "camera_height_mm": {"value": 110.0, "source": "measured"},
    "pitch_deg": {"value": 60.5, "source": "measured"}
  }
}
```

### Adım 2: Rust ile Öznitelik Çıkarma
```bash
cargo run --release --bin yeni -- \
  src/train/data/<oturum_adi>/video.mp4 all \
  --session src/train/data/<oturum_adi>/session.json \
  --out src/train/data/<oturum_adi>
```
*(Bu işlem `cpe_features.csv` dosyasını üretir.)*

### Adım 3: Python ile Modeli Eğitme
```bash
cd src/train
../../../.venv/bin/python train_cpe.py data/<oturum_adi> --version cpe_v1
```
*(Bu işlem `src/train/artifacts/cpe_v1/cpe_v1.onnx` ve `cpe_v1.meta.json` üretir.)*

### Adım 4: Başarım Değerlendirmesi ve Kalite Testi
```bash
../../../.venv/bin/python evaluate_cpe.py data/<oturum_adi> artifacts/cpe_v1
```
*(Baseline modele göre piksel hatası düşüşü ve 1σ/2σ kapsama oranları raporlanır.)*

### Adım 5: Kodda Nihai Doğrulama
`session.json` içine `"cpe_model": "src/train/artifacts/cpe_v1/cpe_v1.onnx"` tanımlanarak video yeniden işlenir ve HUD/BEV üzerinde doğrulanır.
