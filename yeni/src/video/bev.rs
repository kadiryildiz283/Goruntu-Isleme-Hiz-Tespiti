// Girdi: SpeedRecord (3B konum, hız, tespit durumu), hareket izi (trail), hedef genişlik ve yükseklik (w, h)
// Çıktı: Kuş bakışı (Bird's Eye View - BEV) temsili harita ve zemine değen temas noktası görseli (RgbImage)

use super::annotator::{draw_filled_rect, draw_text};
use crate::geometry::{GroundPlane, PinholeCamera};
use crate::tracker::SpeedRecord;
use image::{Rgb, RgbImage};

/// Metrik Kuş Bakışı (Bird's Eye View - BEV) Temsili Yol Haritası ve Zemine Değen Temas Noktası Modülü.
///
/// Kullanıcı Talebi: Gerçek yol pikselleri yerine temiz, yüksek kontrastlı temsili harita (asfalt koridoru,
/// şerit çizgileri, metrik mesafe yayları) ve aracın/nesnenin fiziksel olarak zemine değdiği temas noktasını
/// (Ground Contact Point / Lastik Temas İzi) açık ve net şekilde çizer.
pub fn render_bev_frame(
    rec: &SpeedRecord,
    bev_trail: &[(f64, f64)], // (X_mm, Z_mm)
    w: u32,
    h: u32,
    _raw_frame: Option<&RgbImage>,
    _camera: Option<&PinholeCamera>,
    _ground_plane: Option<&GroundPlane>,
) -> RgbImage {
    // 1. Koyu radar arka planı (Yol dışı alan: Koyu arduvaz mavisi)
    let mut img = RgbImage::from_pixel(w, h, Rgb([12, 16, 24]));

    let font_scale = (h / 360).clamp(1, 3);
    let top_h = (font_scale * 16 + 18).clamp(42, 70);
    let card_h = (font_scale * 20 + 20).clamp(52, 90);

    let cam_px_x = (w / 2) as f64;
    let cam_px_y = (h.saturating_sub(card_h + 18)) as f64;

    // Ölçekten bağımsız dinamik BEV aralığı:
    // - Araç / Otoyol modu (Z > 2000mm): 60m ileri, ±15m yatay (çift şerit koridor)
    // - Masaüstü mikro mod (Z <= 220mm, |X| <= 85mm): 250mm ileri, ±100mm yatay (video1.mp4)
    // - Laboratuvar / Orta-Yakın mod (220mm < Z <= 2000mm): 500/1000/1500/2000mm kuantize kademeli
    let mut peak_z_mm = if rec.detected && !rec.is_out_of_view && rec.kalman_point_3d.z.is_finite() {
        rec.kalman_point_3d.z.max(0.0)
    } else {
        0.0
    };
    let mut peak_abs_x_mm = if rec.detected && !rec.is_out_of_view && rec.kalman_point_3d.x.is_finite() {
        rec.kalman_point_3d.x.abs()
    } else {
        0.0
    };
    for &(tx, tz) in bev_trail {
        if tz.is_finite() {
            peak_z_mm = peak_z_mm.max(tz);
        }
        if tx.is_finite() {
            peak_abs_x_mm = peak_abs_x_mm.max(tx.abs());
        }
    }

    let is_vehicle_scale = peak_z_mm > 2000.0;
    let is_tabletop_micro = !is_vehicle_scale && peak_z_mm <= 220.0 && peak_abs_x_mm <= 85.0;
    let (max_z_mm, half_x_mm, grid_step_mm) = if is_vehicle_scale {
        (60_000.0, 15_000.0, 10_000.0) // 60m ileri derinlik, ±15m yatay alan
    } else if is_tabletop_micro {
        (250.0, 100.0, 50.0) // 250mm ileri derinlik, ±100mm yatay alan
    } else {
        let max_z = if peak_z_mm <= 420.0 {
            500.0
        } else if peak_z_mm <= 880.0 {
            1000.0
        } else if peak_z_mm <= 1350.0 {
            1500.0
        } else {
            2000.0
        };
        let step = max_z / 5.0;
        let fov_half_x = match _camera {
            Some(cam) if cam.fx > 1.0 => max_z * (cam.width as f64 / (2.0 * cam.fx)),
            _ => max_z * 0.55,
        };
        let raw_half_x = (peak_abs_x_mm * 1.25).max(fov_half_x * 0.72).max(150.0);
        let half_x = (raw_half_x / 50.0).ceil() * 50.0;
        (max_z, half_x, step)
    };

    let scale_z = (cam_px_y - top_h as f64 - 15.0).max(50.0) / max_z_mm;
    let scale_x = (w as f64 - 40.0).max(40.0) / (2.0 * half_x_mm);

    let world_to_pixel = |x_mm: f64, z_mm: f64| -> (i32, i32) {
        let px = cam_px_x + x_mm * scale_x;
        let py = cam_px_y - z_mm * scale_z;
        (px.round() as i32, py.round() as i32)
    };

    // Renk paleti
    let color_asphalt = Rgb([24, 30, 42]);
    let color_road_edge = Rgb([210, 225, 240]);
    let color_lane_dash = Rgb([240, 210, 60]); // Kesikli sarı orta çizgi
    let color_grid = Rgb([45, 60, 80]);
    let color_text_dim = Rgb([130, 160, 195]);
    let color_cyan = Rgb([0, 230, 255]);
    let color_white = Rgb([255, 255, 255]);
    let color_yellow = Rgb([255, 215, 0]);
    let color_green = Rgb([40, 255, 120]);
    let color_pink = Rgb([255, 30, 180]);
    let color_red = Rgb([255, 60, 60]);

    // 2. Temsili Harita / Yol Koridoru Çizimi
    if is_vehicle_scale {
        // Araçlar için 8 metre genişliğinde çift şeritli asfalt yol koridoru (Sol: -4.0m, Sağ: +4.0m)
        let (r_left_px, _) = world_to_pixel(-4000.0, 0.0);
        let (r_right_px, _) = world_to_pixel(4000.0, 0.0);
        let min_road_x = r_left_px.max(4) as u32;
        let max_road_x = (r_right_px.min(w as i32 - 5)) as u32;

        for y in (top_h + 2)..(cam_px_y as u32) {
            for x in min_road_x..=max_road_x {
                img.put_pixel(x, y, color_asphalt);
            }
            // Yol kenar çizgileri (Beyaz düz çizgi)
            if min_road_x < w {
                img.put_pixel(min_road_x, y, color_road_edge);
                if min_road_x + 1 < w {
                    img.put_pixel(min_road_x + 1, y, color_road_edge);
                }
            }
            if max_road_x < w {
                img.put_pixel(max_road_x, y, color_road_edge);
                if max_road_x > 0 {
                    img.put_pixel(max_road_x - 1, y, color_road_edge);
                }
            }
            // Kesikli sarı orta çizgi (X=0)
            if (y / 12) % 2 == 0 {
                let mid_x = cam_px_x as u32;
                if mid_x < w {
                    img.put_pixel(mid_x, y, color_lane_dash);
                }
            }
        }
    } else {
        // Yakın/Lab ölçeği: Masaüstü veya doğrusal deney düzeneği zemin koridoru ve kılavuz çizgileri
        let floor_half_x = if is_tabletop_micro { 60.0 } else { half_x_mm * 0.78 };
        let rail_half_x = if is_tabletop_micro { 25.0 } else { half_x_mm * 0.50 };
        let (r_left_px, _) = world_to_pixel(-floor_half_x, 0.0);
        let (r_right_px, _) = world_to_pixel(floor_half_x, 0.0);
        let min_x = r_left_px.max(4) as u32;
        let max_x = (r_right_px.min(w as i32 - 5)) as u32;

        for y in (top_h + 2)..(cam_px_y as u32) {
            for x in min_x..=max_x {
                img.put_pixel(x, y, color_asphalt);
            }
        }
        // Ray / eksen kılavuz çizgileri
        let (t1_x, _) = world_to_pixel(-rail_half_x, 0.0);
        let (t2_x, _) = world_to_pixel(rail_half_x, 0.0);
        for y in (top_h + 2)..(cam_px_y as u32) {
            if t1_x >= 0 && t1_x < w as i32 {
                img.put_pixel(t1_x as u32, y, Rgb([80, 120, 160]));
            }
            if t2_x >= 0 && t2_x < w as i32 {
                img.put_pixel(t2_x as u32, y, Rgb([80, 120, 160]));
            }
        }
    }

    // 3. Metrik Izgara Çizgileri ve Derinlik Etiketleri (Dinamik kademeli)
    for step_idx in 1..=6 {
        let depth_mm = grid_step_mm * step_idx as f64;
        if depth_mm > max_z_mm + 1e-6 {
            continue;
        }
        let (_, py) = world_to_pixel(0.0, depth_mm);
        if py >= (top_h as i32 + 5) && py < (cam_px_y as i32) {
            for x in 8..(w.saturating_sub(8)) {
                if x % 3 != 0 {
                    img.put_pixel(x, py as u32, color_grid);
                }
            }
            let label = if is_vehicle_scale {
                format!("{:.0}M", depth_mm / 1000.0)
            } else {
                format!("{:.0}MM", depth_mm)
            };
            draw_text(&mut img, 10, (py - (font_scale as i32 * 6)).max(top_h as i32 + 2) as u32, &label, font_scale.saturating_sub(1).max(1), color_text_dim);
        }
    }

    // 4. Kamera Görüş Konisi (Gerçek kamera HFOV veya varsayılan ±32.5 derece)
    let half_fov_tan = match _camera {
        Some(cam) if cam.fx > 1.0 => (cam.width as f64 / (2.0 * cam.fx)).clamp(0.25, 1.5),
        _ => 32.5f64.to_radians().tan(),
    };
    let max_dist = max_z_mm;
    let left_x = -max_dist * half_fov_tan;
    let right_x = max_dist * half_fov_tan;
    let (lx, ly) = world_to_pixel(left_x, max_dist);
    let (rx, ry) = world_to_pixel(right_x, max_dist);

    draw_line(&mut img, cam_px_x as i32, cam_px_y as i32, lx, ly, Rgb([0, 180, 255]));
    draw_line(&mut img, cam_px_x as i32, cam_px_y as i32, rx, ry, Rgb([0, 180, 255]));

    // 5. Kamera İkonu (Alt Merkez)
    draw_filled_rect(&mut img, (cam_px_x - 16.0) as u32, (cam_px_y - 6.0) as u32, (cam_px_x + 16.0) as u32, (cam_px_y + 6.0) as u32, color_yellow);
    draw_text(&mut img, (cam_px_x - 14.0).max(2.0) as u32, (cam_px_y + 8.0) as u32, "CAMERA", 1, color_white);

    // 6. BEV Geçmiş Hareket Yolu (Trail) - Kalın ve Parlak Çizgi
    for &(tx, tz) in bev_trail {
        let (bx, by) = world_to_pixel(tx, tz);
        if bx > 2 && by > (top_h as i32 + 2) && bx < (w as i32 - 3) && by < (h as i32 - card_h as i32 - 2) {
            draw_filled_rect(&mut img, (bx - 1) as u32, (by - 1) as u32, (bx + 1) as u32, (by + 1) as u32, Rgb([0, 240, 255]));
        }
    }

    // 7. ZEMİNE DEĞEN TEMSİLİ NOKTA (GROUND CONTACT POINT) & ARAÇ GÖVDESİ
    if rec.detected && !rec.is_out_of_view {
        let (bx_mm, bz_mm) = (rec.kalman_point_3d.x, rec.kalman_point_3d.z);
        let (bx, by) = world_to_pixel(bx_mm, bz_mm);

        if bx > 6 && by > (top_h as i32 + 5) && bx < (w as i32 - 6) && by < (h as i32 - card_h as i32) {
            if is_vehicle_scale {
                // A) Araç Gövdesi Silüeti (1.8m genişlik x 4.2m uzunluk, zemine izdüşürülmüş)
                let car_half_w = (1800.0 * scale_x / 2.0).round().clamp(6.0, 24.0) as i32;
                let car_len = (4200.0 * scale_z).round().clamp(12.0, 50.0) as i32;

                let car_x1 = (bx - car_half_w).max(4);
                let car_x2 = (bx + car_half_w).min(w as i32 - 5);
                let car_y1 = (by - car_len).max(top_h as i32 + 4);
                let car_y2 = by.min(h as i32 - card_h as i32 - 4);

                // Gövde dolgusu (Koyu lacivert)
                draw_filled_rect(&mut img, car_x1 as u32, car_y1 as u32, car_x2 as u32, car_y2 as u32, Rgb([18, 38, 58]));
                // Gövde kenarlığı (Parlak Cyan)
                for px in car_x1..=car_x2 {
                    img.put_pixel(px as u32, car_y1 as u32, color_cyan);
                    img.put_pixel(px as u32, car_y2 as u32, color_cyan);
                }
                for py in car_y1..=car_y2 {
                    img.put_pixel(car_x1 as u32, py as u32, color_cyan);
                    img.put_pixel(car_x2 as u32, py as u32, color_cyan);
                }
                // Ön farlar (Sarı küçük noktalar)
                if car_x1 + 2 < car_x2 - 2 {
                    img.put_pixel((car_x1 + 2) as u32, car_y1 as u32, color_yellow);
                    img.put_pixel((car_x2 - 2) as u32, car_y1 as u32, color_yellow);
                }

                // B) ZEMİNE DEĞEN TEMAS NOKTASI (Ground Contact Patch - Lastik Teması)
                // Parlayan neon magenta ve lime halka
                for r in 2..=5 {
                    for dy in -r..=r {
                        for dx in -r..=r {
                            if dx * dx + dy * dy == r * r || dx * dx + dy * dy == (r - 1) * (r - 1) {
                                let px = bx + dx;
                                let py = by + dy;
                                if px >= 0 && px < w as i32 && py >= 0 && py < h as i32 {
                                    img.put_pixel(px as u32, py as u32, if r % 2 == 0 { color_pink } else { color_green });
                                }
                            }
                        }
                    }
                }
                // Merkez artı
                for d in -3..=3 {
                    if bx + d >= 0 && bx + d < w as i32 {
                        img.put_pixel((bx + d) as u32, by as u32, color_white);
                    }
                    if by + d >= 0 && by + d < h as i32 {
                        img.put_pixel(bx as u32, (by + d) as u32, color_white);
                    }
                }

                // Temas Noktası ve Metrik Konum Etiketi
                let tag_x = (bx + car_half_w + 6).clamp(4, w.saturating_sub(130) as i32) as u32;
                let tag_y = (by - 12).clamp(top_h as i32 + 4, h as i32 - card_h as i32 - 16) as u32;
                draw_text(&mut img, tag_x, tag_y, "TEMAS NOKTASI", font_scale.saturating_sub(1).max(1), color_pink);
                let coord_str = format!("X:{:+.1}M Z:{:.1}M", bx_mm / 1000.0, bz_mm / 1000.0);
                draw_text(&mut img, tag_x, tag_y + font_scale * 7 + 2, &coord_str, font_scale.saturating_sub(1).max(1), color_cyan);
            } else {
                // Top Modu: Dairesel fiziksel kontur ve alt temas noktası
                let ball_r = (20.0 * scale_x).round().clamp(6.0, 16.0) as i32;
                for dy in -ball_r..=ball_r {
                    for dx in -ball_r..=ball_r {
                        if dx * dx + dy * dy <= ball_r * ball_r {
                            let px = bx + dx;
                            let py = by + dy;
                            if px >= 0 && px < w as i32 && py >= 0 && py < h as i32 {
                                img.put_pixel(px as u32, py as u32, color_cyan);
                            }
                        }
                    }
                }
                // Zemine değen alt temas noktası (Neon Pembe)
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        let px = bx + dx;
                        let py = by + ball_r + dy;
                        if px >= 0 && px < w as i32 && py >= 0 && py < h as i32 {
                            img.put_pixel(px as u32, py as u32, color_pink);
                        }
                    }
                }
                let tag_x = (bx + ball_r + 6).clamp(4, w.saturating_sub(135) as i32) as u32;
                let tag_y = (by - 6).clamp(top_h as i32 + 4, h as i32 - card_h as i32 - 14) as u32;
                draw_text(&mut img, tag_x, tag_y, "TEMAS NOKTASI", font_scale.saturating_sub(1).max(1), color_pink);
                let coord_label = if is_tabletop_micro {
                    format!("Z={:.0}MM", bz_mm)
                } else {
                    format!("X:{:+.0} Z:{:.0}MM", bx_mm, bz_mm)
                };
                draw_text(&mut img, tag_x, tag_y + font_scale * 7 + 2, &coord_label, font_scale.saturating_sub(1).max(1), color_cyan);
            }
        }
    } else if rec.is_out_of_view {
        let center_x = w / 2;
        let center_y = (h / 2) as u32;
        let box_w = (w / 3).max(75);
        draw_filled_rect(&mut img, center_x.saturating_sub(box_w), center_y.saturating_sub(18), (center_x + box_w).min(w - 2), center_y + 18, Rgb([40, 25, 20]));
        draw_text(&mut img, center_x.saturating_sub(box_w - 6), center_y - 6, "[ OUT OF VIEW ]", font_scale.saturating_sub(1).max(1), color_yellow);
    }

    // 8. Üst Başlık Paneli
    draw_filled_rect(&mut img, 4, 4, w.saturating_sub(4), top_h, Rgb([14, 20, 30]));
    for px in 4..w.saturating_sub(4) {
        img.put_pixel(px, 4, color_cyan);
        img.put_pixel(px, top_h, color_cyan);
    }
    for py in 4..=top_h {
        img.put_pixel(4, py, color_cyan);
        img.put_pixel(w.saturating_sub(4), py, color_cyan);
    }
    draw_text(&mut img, 12, 10, "BIRD'S EYE VIEW (BEV)", font_scale, color_white);
    let sub_hdr = if is_vehicle_scale {
        "TEMSILI HARITA VE ZEMIN TEMASI"
    } else {
        "METRIK ZEMIN TEMAS HARITASI"
    };
    draw_text(&mut img, 12, 10 + font_scale * 7 + 2, sub_hdr, font_scale.saturating_sub(1).max(1), color_cyan);

    // 9. Alt Telemetri Kartı
    let card_y = h.saturating_sub(card_h);
    draw_filled_rect(&mut img, 4, card_y, w.saturating_sub(4), h.saturating_sub(4), Rgb([14, 20, 30]));
    for px in 4..w.saturating_sub(4) {
        img.put_pixel(px, card_y, color_cyan);
        img.put_pixel(px, h.saturating_sub(4), color_cyan);
    }
    for py in card_y..=h.saturating_sub(4) {
        img.put_pixel(4, py, color_cyan);
        img.put_pixel(w.saturating_sub(4), py, color_cyan);
    }

    if rec.is_out_of_view {
        draw_text(&mut img, 12, card_y + 8, "POS: [OUT OF VIEW]", font_scale.saturating_sub(1).max(1), color_yellow);
        draw_text(&mut img, 12, card_y + 8 + font_scale * 7 + 2, "STATUS: TARGET LOST", font_scale.saturating_sub(1).max(1), color_yellow);
    } else {
        let (px, _py, pz) = (rec.kalman_point_3d.x, rec.kalman_point_3d.y, rec.kalman_point_3d.z);

        let status_label = if rec.is_stationary {
            "REST"
        } else if rec.is_on_ground {
            "LOCK"
        } else {
            "AIR"
        };
        let status_color = if rec.is_stationary {
            color_cyan
        } else if rec.is_on_ground {
            color_green
        } else {
            color_red
        };

        let line1 = if is_vehicle_scale {
            format!("GND POS: X={:+.1}M Z={:.1}M", px / 1000.0, pz / 1000.0)
        } else {
            format!("GND POS: X={:+.0} Z={:.0}MM", px, pz)
        };
        let line2 = if is_vehicle_scale {
            format!("SPEED  : {:.1}KM/H [{}]", rec.nrc_speed_3d_mm_s * 0.0036, status_label)
        } else {
            let disp_v = if rec.nrc_weight > 0.0 { rec.nrc_speed_3d_mm_s } else { rec.kalman_speed_3d_mm_s };
            if disp_v < 100.0 {
                format!("SPEED  : {:.1}MM/S [{}]", disp_v, status_label)
            } else {
                format!("SPEED  : {:.0}MM/S [{}]", disp_v, status_label)
            }
        };
        draw_text(&mut img, 12, card_y + 8, &line1, font_scale.saturating_sub(1).max(1), color_white);
        draw_text(&mut img, 12, card_y + 8 + font_scale * 7 + 2, &line2, font_scale.saturating_sub(1).max(1), status_color);
    }

    img
}

// Bresenham algoritması ile iki nokta arasına çizgi çizer
fn draw_line(img: &mut RgbImage, x0: i32, y0: i32, x1: i32, y1: i32, color: Rgb<u8>) {
    let (iw, ih) = img.dimensions();
    let mut x = x0;
    let mut y = y0;
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;

    loop {
        if x >= 0 && x < iw as i32 && y >= 0 && y < ih as i32 {
            img.put_pixel(x as u32, y as u32, color);
        }
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Point3D;

    #[test]
    fn test_render_bev_dimensions() {
        let rec = SpeedRecord {
            frame_idx: 0,
            timestamp_sec: 0.0,
            detected: true,
            raw_cx: 212.0,
            raw_cy: 78.0,
            box_w: 80.0,
            box_h: 89.0,
            point_3d: Some(Point3D { x: -13.5, y: -173.0, z: 187.0 }),
            sigma_z_mm: 2.3,
            raw_speed_3d_mm_s: 0.0,
            kalman_point_3d: Point3D { x: -13.5, y: -173.0, z: 187.0 },
            kalman_speed_3d_mm_s: 0.0,
            kalman_vx_mm_s: 0.0,
            kalman_vy_mm_s: 0.0,
            kalman_vz_mm_s: 0.0,
            contact_u: 212.0,
            contact_v: 122.0,
            contact_sigma_v: 26.7,
            cpe_source: None,
            cpe_quality: 0.9,
            z_pinhole_mm: Some(187.0),
            z_ground_mm: Some(190.0),
            chi2: Some(0.4),
            discrepancy_pct: 1.2,
            is_on_ground: true,
            is_clipped: false,
            is_out_of_view: false,
            is_stationary: true,
            du_dt: 0.0,
            dv_dt: 0.0,
            yolo_conf: 0.95,
            kalman_innovation_m: 0.0,
            heading_change_deg: 0.0,
            track_age: 1,
            window_dt: 0.033,
            nrc_delta_v_m_s: 0.0,
            nrc_speed_3d_mm_s: 0.0,
            nrc_weight: 0.0,
            is_converged: true,
            smoothed_speed_kmh: 0.0,
        };

        let bev_img = render_bev_frame(&rec, &[], 478, 850, None, None, None);
        assert_eq!(bev_img.dimensions(), (478, 850));

        // Orta-yakın ölçek testi (örn. Z = 658 mm, X = 140 mm laboratuvar düzeneği):
        // Hedef disk (cyan) ve temas noktası (neon pink) haritanın içine çizilmelidir
        let mut lab_rec = rec.clone();
        lab_rec.kalman_point_3d = Point3D { x: 140.0, y: 0.0, z: 658.0 };
        lab_rec.point_3d = Some(lab_rec.kalman_point_3d);
        lab_rec.is_stationary = false;
        lab_rec.kalman_speed_3d_mm_s = 40.2;
        let cam = PinholeCamera::from_hfov(2160, 646, 69.5).unwrap();
        let lab_img = render_bev_frame(&lab_rec, &[(100.0, 658.0), (140.0, 658.0)], 640, 646, None, Some(&cam), None);
        let pink_pixels = lab_img.pixels().filter(|p| p.0 == [255, 30, 180]).count();
        assert!(pink_pixels >= 20, "Z=658mm hedefi BEV radar içine çizilmelidir, pink_pixels={}", pink_pixels);
    }
}
