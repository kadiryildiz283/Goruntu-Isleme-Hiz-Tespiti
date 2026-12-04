# Veri Setleri Dizini (`datasets/`)

Bu dizin, 5-Seviyeli Ölçekler-Arası Doğrulama Merdiveni (`5 mm/s` → `144 km/h`) kapsamındaki ham veri setlerini ve sürüm bazlı ayrıştırılmış işlenmiş eğitim CSV dosyalarını barındırır.

## 1. Ham Veri Setleri (`5 Seviye`)

| Seviye | Klasör | İçerik | Ölçek / Hız Aralığı | Konum & Notlar |
|---|---|---|---|---|
| **Level 1** | `datasets/rig` *(symlink → `../Hiz_Tespiti_Final_Videolar`)* | ESP32 + TMC2208 T8 vidalı mil mekatronik düzeneği (`01_kirpilmis_siyah`, `02_kirpilmis_crop` held-out ahşap zemin, `03_deney2_600mm_yavas`, `04_deney1_200mm`) | `5 – 70 mm/s` (`Z ≈ 0.65 m`) | Lokal |
| **Level 2** | `datasets/vs13/` | VS13 tam kıyaslama seti (`400` video, `13` araç modeli) | `30 – 105 km/h` (`Z = 4 – 85 m`) | Lokal — Đukanović et al. (2022) |
| **Level 3** | `datasets/forespeed/` | ForeSpeed çok-kameralı CCTV seti (`110` tekilleştirilmiş akış, 5 kamera ailesi: Eufy, Kasa, Lorex, Ring, Swann) | `~45 – 50 km/h` (`HFOV ≈ 97°`) | Lokal — Iuliani et al. (2025) |
| **Level 4** | `datasets/utfpr/` | UTFPR / Luvizon çok şeritli kentsel trafik (`5` oturum, `884` indüktif döngü geçişi, otomobil + motosiklet, bulutlu + güneşli) | `20 – 75 km/h` (`3 şerit`) | Lokal — Luvizon et al. (2017) |
| **Level 5** | `datasets/brnocompspeed/` | BrnoCompSpeed geniş ölçekli otoyol kıyaslama seti (`21` oturum: `session0..6 × left/center/right`, `21.039` radar-doğrulamalı araç) | `40.1 – 144.0 km/h` (`3+ şerit`) | Lokalde önizleme + özetler; tam **195 GB** video arşivi GPU sunucusunda: `172.16.10.142:/home/ozgaisrv02/2016-ITS-BrnoCompSpeed/` |

> **BrnoCompSpeed Akademik Erişim ve Atıf:** Tam video veri setine Brno University of Technology (FIT VUT, Dr. Jakub Špaňhel) tarafından yalnızca akademik araştırma amacıyla erişim sağlanmıştır. Zorunlu atıf: Sochor et al., *"Comprehensive Data Set for Automatic Single Camera Visual Speed Measurement,"* IEEE Trans. ITS, vol. 20, no. 5, pp. 1633–1643, 2019, `doi:10.1109/TITS.2018.2825609`.

## 2. İşlenmiş Eğitim ve Değerlendirme CSV'leri (`datasets/processed/`)

Eski (Brno öncesi) ve yeni (Brno eklenmiş) veri setleri bilinçli olarak ayrı klasörlerde tutulur:

- **`datasets/processed/v1_pre_brno/`**: BrnoCompSpeed eklenmeden önceki 4-domain dönemine ait arşiv CSV'leri (`master_cpe_v1.csv`, `master_nrc_v1_raw.csv`, `master_nrc_v4_leakfree.csv`, `utfpr_nrc_v1.csv`) ve özet JSON'lar.
- **`datasets/processed/v2_with_brno/`**: BrnoCompSpeed `brno_eval` v2 çıktıları (`brno_cpe_v2.csv` — 402.425 lazer-kapı 3B satırı, `brno_nrc_cpe_v2.csv` — 363.634 NRC satırı, `brno_matches_*.csv`) ve birleşik 5-domain eğitim özetleri.

Sütun şemaları için bkz. [`datasets/processed/SCHEMA.md`](processed/SCHEMA.md).
