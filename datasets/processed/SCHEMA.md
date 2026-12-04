# İşlenmiş Veri Seti Şemaları (`datasets/processed/`)

## 1. NRC Eğitim Şeması (`21 sütun`)
Tüm domainler (`Rig`, `VS13`, `ForeSpeed`, `UTFPR`, `BrnoCompSpeed`) tek tip 21 sütunlu şema kullanır:

`video_name, vehicle_model, frame_idx, timestamp_sec, X_ground, Z_ground, v_raw, du_dt, dv_dt, sigma_position, bbox_width, bbox_height, bottom_y, yolo_conf, kalman_innovation, heading_change, track_age, window_dt, v_real, v_raw_kmh, v_real_kmh`

- **14 ham girdi özniteliği (ONNX `[1, 14]`):** `X_ground`, `Z_ground`, `v_raw`, `du_dt`, `dv_dt`, `sigma_position`, `bbox_width`, `bbox_height`, `bottom_y`, `yolo_conf`, `kalman_innovation`, `heading_change`, `track_age`, `window_dt`.
- **Hedef (`v_real`):** Gerçek hız (`m/s`), `v_real_kmh = 3.6 * v_real`.
- **Sızıntısız Kalite Kapısı (Label-Free):** Satırlar yalnızca gözlemlenebilir kinematiklerle (`sigma_position/Z <= 0.35`, `kalman_innovation/Z <= 0.25`, `yolo_conf >= 0.40`, `track_age >= 4`) filtrelenir; `v_raw` ile `v_real` karşılaştırılarak asla veri temizlenmez.

## 2. CPE Eğitim Şeması (`29 sütun`)
`video_name, vehicle_model, frame_idx, bbox_x, bbox_y, bbox_w, bbox_h, img_w, img_h, f0..f11 (12 CPE özniteliği), du_over_h, dv_over_h, u_star, v_star, z_true_mm, h_cam_mm, pitch_deg, weight`

- **VS13 / ForeSpeed (`v1_pre_brno/master_cpe_v1.csv`):** Kalman-yumuşatılmış pinhole yörüngelerinin görüntü düzlemine geri izdüşümü (kinematik öz-denetim, `18.404` satır).
- **BrnoCompSpeed (`v2_with_brno/brno_cpe_v2.csv`):** 3B lazer-kapı kinematik yörüngesinden (`0.08 m` medyan çapa tutarlılığı) hesaplanan gerçek temas noktası hedefleri (`402.425` satır, toplam `420.829` hibrit CPE v2 eğitim satırı).
