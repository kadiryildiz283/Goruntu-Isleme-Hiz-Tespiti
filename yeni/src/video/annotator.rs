// Video kareleri üzerine hız HUD paneli, yörünge izi ve kutu çizip .mp4 olarak kodlayan modül.

use crate::geometry::{GroundPlane, PinholeCamera};
use crate::tracker::SpeedRecord;
use image::{Rgb, RgbImage};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

// 3x5 piksel bitmap glif karşılığı (u16: 15 bit kullanılır)
fn glyph(c: char) -> u16 {
    match c {
        '0' => 0b111_101_101_101_111,
        '1' => 0b010_110_010_010_111,
        '2' => 0b111_001_111_100_111,
        '3' => 0b111_001_111_001_111,
        '4' => 0b101_101_111_001_001,
        '5' => 0b111_100_111_001_111,
        '6' => 0b111_100_111_101_111,
        '7' => 0b111_001_001_001_001,
        '8' => 0b111_101_111_101_111,
        '9' => 0b111_101_111_001_111,
        '.' => 0b000_000_000_000_010,
        ':' => 0b000_010_000_010_000,
        '/' => 0b001_001_010_100_100,
        '-' => 0b000_000_111_000_000,
        '%' => 0b101_001_010_100_101,
        '|' => 0b010_010_010_010_010,
        '(' => 0b010_100_100_100_010,
        ')' => 0b010_001_001_001_010,
        '_' => 0b000_000_000_000_111,
        '+' => 0b000_010_111_010_000,
        '=' => 0b000_111_000_111_000,
        '[' => 0b110_100_100_100_110,
        ']' => 0b011_001_001_001_011,
        ' ' => 0b000_000_000_000_000,
        'A' | 'a' => 0b010_101_111_101_101,
        'B' | 'b' => 0b110_101_110_101_110,
        'C' | 'c' => 0b111_100_100_100_111,
        'D' | 'd' => 0b110_101_101_101_110,
        'E' | 'e' => 0b111_100_111_100_111,
        'F' | 'f' => 0b111_100_110_100_100,
        'G' | 'g' => 0b111_100_101_101_111,
        'H' | 'h' => 0b101_101_111_101_101,
        'I' | 'i' => 0b111_010_010_010_111,
        'J' | 'j' => 0b001_001_001_101_111,
        'K' | 'k' => 0b101_101_110_101_101,
        'L' | 'l' => 0b100_100_100_100_111,
        'M' | 'm' => 0b101_111_101_101_101,
        'N' | 'n' => 0b111_101_101_101_101,
        'O' | 'o' => 0b111_101_101_101_111,
        'P' | 'p' => 0b111_101_111_100_100,
        'Q' | 'q' => 0b111_101_101_111_001,
        'R' | 'r' => 0b111_101_110_101_101,
        'S' | 's' => 0b111_100_111_001_111,
        'T' | 't' => 0b111_010_010_010_010,
        'U' | 'u' => 0b101_101_101_101_111,
        'V' | 'v' => 0b101_101_101_101_010,
        'W' | 'w' => 0b101_101_101_111_101,
        'X' | 'x' => 0b101_101_010_101_101,
        'Y' | 'y' => 0b101_101_010_010_010,
        'Z' | 'z' => 0b111_001_010_100_111,
        _ => 0,
    }
}

pub fn draw_text(img: &mut RgbImage, start_x: u32, start_y: u32, text: &str, scale: u32, color: Rgb<u8>) {
    let (img_w, img_h) = img.dimensions();
    let mut curr_x = start_x;
    for c in text.chars() {
        let bits = glyph(c);
        for row in 0..5 {
            for col in 0..3 {
                if (bits >> (14 - (row * 3 + col))) & 1 == 1 {
                    for dy in 0..scale {
                        for dx in 0..scale {
                            let px = curr_x + col * scale + dx;
                            let py = start_y + row * scale + dy;
                            if px < img_w && py < img_h {
                                img.put_pixel(px, py, color);
                            }
                        }
                    }
                }
            }
        }
        curr_x += 4 * scale;
    }
}

pub fn draw_filled_rect(img: &mut RgbImage, x1: u32, y1: u32, x2: u32, y2: u32, color: Rgb<u8>) {
    let (img_w, img_h) = img.dimensions();
    let min_x = x1.min(img_w - 1);
    let max_x = x2.min(img_w - 1);
    let min_y = y1.min(img_h - 1);
    let max_y = y2.min(img_h - 1);

    for y in min_y..=max_y {
        for x in min_x..=max_x {
            img.put_pixel(x, y, color);
        }
    }
}

// HUD'da tüm karelerde sabit kalan bağlam bilgisi (CPE kaynağı ve sahne varsayım durumu)
#[derive(Debug, Clone, Default)]
pub struct HudContext {
    pub cpe_label: String,
    pub scene_assumed: bool,
}

// Karenin üstüne çözünürlükle dinamik ölçeklenen büyük, net ve yüksek kontrastlı HUD bilgi paneli çizer
pub fn draw_hud_panel(
    img: &mut RgbImage,
    rec: &SpeedRecord,
    total_frames: usize,
    trail: &[(f64, f64)],
    hud: &HudContext,
) {
    let (w, h) = img.dimensions();

    // Dinamik tipografi ölçekleri: Çözünürlüğe göre büyüterek net okunabilirlik sağlar
    let scale = ((h as f64) / 320.0).round().clamp(2.0, 4.0) as u32;
    let hero_scale = (scale + 2).clamp(4, 6);

    let is_vehicle_hud = rec.kalman_point_3d.z > 2000.0 || rec.nrc_speed_3d_mm_s > 2500.0;

    // Panel boyutları
    let panel_w = ((w as f64) * 0.52).round().clamp(380.0, 780.0) as u32;
    let line_step = scale * 7 + 3;
    let hero_box_h = hero_scale * 7 + 10;
    let bar_h = (scale * 2 + 2).max(7);
    let panel_h = 24 + hero_box_h + bar_h + 10 + 6 * line_step;

    let panel_x = 16u32;
    let panel_y1 = if h > 500 { h.saturating_sub(panel_h + 16) } else { 10 };
    let panel_y2 = (panel_y1 + panel_h).min(h.saturating_sub(4));

    // 1. Koyu cam efekti arka plan kartı (Slate Blue #0A0E16)
    draw_filled_rect(img, panel_x, panel_y1, panel_x + panel_w, panel_y2, Rgb([10, 14, 22]));

    // Neon Cyan 2px belirgin kenarlık
    let cyan = Rgb([0, 230, 255]);
    let white = Rgb([255, 255, 255]);
    let yellow = Rgb([255, 215, 0]);
    let green = Rgb([40, 255, 120]);
    let red = Rgb([255, 60, 60]);
    let magenta = Rgb([255, 80, 255]);

    for px in panel_x..=(panel_x + panel_w).min(w - 1) {
        img.put_pixel(px, panel_y1, cyan);
        img.put_pixel(px, panel_y1 + 1, cyan);
        img.put_pixel(px, panel_y2.saturating_sub(1), cyan);
        img.put_pixel(px, panel_y2, cyan);
    }
    for py in panel_y1..=panel_y2 {
        img.put_pixel(panel_x, py, cyan);
        img.put_pixel(panel_x + 1, py, cyan);
        img.put_pixel((panel_x + panel_w).saturating_sub(1).min(w - 1), py, cyan);
        img.put_pixel((panel_x + panel_w).min(w - 1), py, cyan);
    }

    // 2. Yörünge izi çiz (Son 30 karenin hareket yolu)
    for &(tx, ty) in trail {
        let ix = tx as u32;
        let iy = ty as u32;
        if ix > 2 && iy > 2 && ix < w - 3 && iy < h - 3 {
            draw_filled_rect(img, ix - 2, iy - 2, ix + 2, iy + 2, Rgb([0, 220, 255]));
        }
    }

    let mut cur_y = panel_y1 + 8;

    // Satır 1: Başlık (Kare, Toplam Kare ve Zaman)
    let header = format!("FRAME {:03}/{}  TIME {:.2}S", rec.frame_idx, total_frames, rec.timestamp_sec);
    draw_text(img, panel_x + 14, cur_y, &header, scale, white);
    cur_y += line_step;

    // Satır 2: DEV HIZ PANOSU (Büyük ve Çok Net Okunabilir)
    let speed_color = if rec.is_out_of_view {
        yellow
    } else if rec.is_stationary {
        cyan
    } else if is_vehicle_hud || rec.kalman_speed_3d_mm_s > 10.0 {
        green
    } else {
        white
    };

    // Hız vurgu kartı
    draw_filled_rect(img, panel_x + 8, cur_y, panel_x + panel_w - 8, cur_y + hero_box_h, Rgb([16, 24, 36]));
    for px in (panel_x + 8)..(panel_x + panel_w - 8) {
        img.put_pixel(px, cur_y, speed_color);
        img.put_pixel(px, cur_y + hero_box_h, speed_color);
    }
    for py in cur_y..=(cur_y + hero_box_h) {
        img.put_pixel(panel_x + 8, py, speed_color);
        img.put_pixel(panel_x + panel_w - 8, py, speed_color);
    }

    let speed_text = if rec.is_out_of_view {
        if is_vehicle_hud { "SPEED: --- KM/H".to_string() } else { "SPEED: --- MM/S".to_string() }
    } else if is_vehicle_hud {
        if !rec.is_converged && rec.detected && rec.smoothed_speed_kmh < 25.0 {
            "SPEED: [ACQUIRING...]".to_string()
        } else {
            format!("SPEED: {:.1} KM/H", rec.smoothed_speed_kmh)
        }
    } else {
        let disp_v = if rec.nrc_weight > 0.0 { rec.nrc_speed_3d_mm_s } else { rec.kalman_speed_3d_mm_s };
        if disp_v < 100.0 {
            format!("SPEED: {:.1} MM/S", disp_v)
        } else {
            format!("SPEED: {:.0} MM/S", disp_v)
        }
    };
    draw_text(img, panel_x + 16, cur_y + 4, &speed_text, hero_scale, speed_color);
    cur_y += hero_box_h + 4;

    // Satır 3: Dinamik Hız Gösterge Çubuğu (Bar)
    let bar_x = panel_x + 10;
    let max_bar_w = (panel_w.saturating_sub(20)) as f64;
    let speed_ratio = if rec.is_out_of_view {
        0.0
    } else if is_vehicle_hud {
        (rec.smoothed_speed_kmh / 140.0).clamp(0.0, 1.0)
    } else {
        let disp_v = if rec.nrc_weight > 0.0 { rec.nrc_speed_3d_mm_s } else { rec.kalman_speed_3d_mm_s };
        (disp_v / 500.0).clamp(0.0, 1.0)
    };
    let bar_fill = (max_bar_w * speed_ratio) as u32;
    draw_filled_rect(img, bar_x, cur_y, bar_x + max_bar_w as u32, cur_y + bar_h, Rgb([30, 40, 55]));
    if bar_fill > 0 {
        draw_filled_rect(img, bar_x, cur_y, bar_x + bar_fill, cur_y + bar_h, speed_color);
    }
    cur_y += bar_h + 8;

    // Satır 4: 3B Pozisyon (X, Y, Z)
    let pos_text = if rec.is_out_of_view {
        "3D POS: [TARGET OUT OF VIEW]".to_string()
    } else if is_vehicle_hud {
        let (px, _py, pz) = (rec.kalman_point_3d.x, rec.kalman_point_3d.y, rec.kalman_point_3d.z);
        format!("POS : X={:+.2}M  Z={:.2}M", px / 1000.0, pz / 1000.0)
    } else {
        let (px, py, pz) = (rec.kalman_point_3d.x, rec.kalman_point_3d.y, rec.kalman_point_3d.z);
        format!("POS : X{:.0} Y{:.0} Z{:.0} MM", px, py, pz)
    };
    draw_text(img, panel_x + 14, cur_y, &pos_text, scale, if rec.is_out_of_view { yellow } else { cyan });
    cur_y += line_step;

    // Satır 5: Çift Derinlik (Z_pinhole ve Z_ground)
    let fmt_z = |z: Option<f64>| {
        if let Some(v) = z {
            if is_vehicle_hud {
                format!("{:.1}M", v / 1000.0)
            } else {
                format!("{:.0}MM", v)
            }
        } else {
            "---".to_string()
        }
    };
    let z_pin_text = if rec.is_out_of_view || !rec.detected {
        "DEPTH : PIN=---  GND=---".to_string()
    } else {
        format!("DEPTH : PIN={}  GND={}", fmt_z(rec.z_pinhole_mm), fmt_z(rec.z_ground_mm))
    };
    draw_text(img, panel_x + 14, cur_y, &z_pin_text, scale, yellow);
    cur_y += line_step;

    // Satır 6: Durum ve χ² Tutarlılık Testi
    let (gnd_status, gnd_color) = if rec.is_out_of_view {
        ("STATUS: OUT OF VIEW", yellow)
    } else if !rec.detected {
        ("STATUS: SEARCHING TARGET", yellow)
    } else if rec.is_clipped && rec.point_3d.is_none() {
        ("STATUS: CLIPPED (NO DEPTH)", yellow)
    } else if rec.is_stationary {
        ("STATUS: REST (STATIONARY)", cyan)
    } else if rec.chi2.is_none() {
        ("STATUS: GROUND NOT CHECKED", white)
    } else if rec.is_on_ground {
        ("STATUS: GROUND LOCKED", green)
    } else {
        ("STATUS: AIRBORNE / DRIFT", red)
    };
    let gnd_text = match rec.chi2 {
        Some(c) if rec.detected && !rec.is_out_of_view && !rec.is_stationary => format!("{} (CHI2 {:.1})", gnd_status, c),
        _ => gnd_status.to_string(),
    };
    draw_text(img, panel_x + 14, cur_y, &gnd_text, scale, gnd_color);
    cur_y += line_step;

    // Satır 7: CPE Maske Kalitesi ve Temas Belirsizliği
    let cpe_text = if rec.is_out_of_view || !rec.detected {
        "CPE QL: ---   SIG_V: ---".to_string()
    } else {
        format!("CPE QL: {:.0}%  SIG_V: {:.0}PX", rec.cpe_quality * 100.0, rec.contact_sigma_v)
    };
    draw_text(img, panel_x + 14, cur_y, &cpe_text, scale, magenta);
    cur_y += line_step;

    // Satır 8: Sistem Bağlamı (CPE ve Kalibrasyon Kaynağı)
    let ctx_text = format!("MODEL : {}  CALIB: {}", hud.cpe_label, if hud.scene_assumed { "ASSUMED" } else { "MEASURED" });
    draw_text(img, panel_x + 14, cur_y, &ctx_text, scale.saturating_sub(1).max(1), if hud.scene_assumed { yellow } else { green });
}

// Kamera görüntüsü (Büyük) ve Kuş Bakışı Homografi/Radar (Kompakt) zemin düzlemini asimetrik yan yana birleştirip .mp4 üretir
pub fn render_side_by_side_video(
    frames: &mut [RgbImage],
    records: &[SpeedRecord],
    output_video_path: &Path,
    fps: f64,
    hud: &HudContext,
    camera: Option<&PinholeCamera>,
    ground_plane: Option<&GroundPlane>,
) -> Result<(), Box<dyn std::error::Error>> {
    if frames.is_empty() {
        return Err("İşlenecek kare yok".into());
    }

    let (w, h) = frames[0].dimensions();

    // Asimetrik Yerleşim: Video ana görünüm olarak büyük tutulur (~%70-75), Kuş bakışı radar daha kompakt (~%25-30)
    let cam_w = w;
    let bev_w = if w >= h {
        // Yatay 16:9 videolarda kuş bakışı radar genişliği kameranın %35'i kadar
        let bw = (((w as f64) * 0.35).round() as u32 / 2) * 2;
        bw.clamp(480, 800)
    } else {
        // Dikey videolarda radar genişliği kameranın %58'i kadar
        let bw = (((w as f64) * 0.58).round() as u32 / 2) * 2;
        bw.clamp(260, 480)
    };

    let combined_w = cam_w + bev_w;
    let combined_h = h;

    println!(">>> Asimetrik Yan Yana BEV + Homografi Video oluşturuluyor (H.264 / ffmpeg): {:?}", output_video_path);
    println!("    Çözünürlük: {}x{} (Sol: Kamera {}x{}, Sağ: Kuş Bakışı/Homografi {}x{})", combined_w, combined_h, cam_w, h, bev_w, h);

    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", &format!("{}x{}", combined_w, combined_h),
        "-r", &format!("{:.2}", fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "veryfast",
        "-crf", "20",
    ])
    .arg(output_video_path)
    .stdin(Stdio::piped())
    .stdout(Stdio::null())
    .stderr(Stdio::null());

    let mut child = cmd.spawn()?;
    let mut stdin = child.stdin.take().ok_or("ffmpeg stdin açılamadı")?;

    let total = frames.len();
    let mut camera_trail: Vec<(f64, f64)> = Vec::new();
    let mut bev_trail: Vec<(f64, f64)> = Vec::new();

    let mut combined_canvas = RgbImage::new(combined_w, combined_h);

    for (idx, frame) in frames.iter_mut().enumerate() {
        let rec = if idx < records.len() {
            &records[idx]
        } else {
            continue;
        };

        if rec.detected && !rec.is_out_of_view {
            camera_trail.push((rec.raw_cx, rec.raw_cy));
            if camera_trail.len() > 30 {
                camera_trail.remove(0);
            }

            let (bx_mm, bz_mm) = (rec.kalman_point_3d.x, rec.kalman_point_3d.z);
            bev_trail.push((bx_mm, bz_mm));
            if bev_trail.len() > 40 {
                bev_trail.remove(0);
            }

            // CPE Temas Noktasını çiz: Neon Magenta artı [+] ve merkez nokta
            let cu = rec.contact_u as i32;
            let cv = rec.contact_v as i32;
            let neon_pink = Rgb([255, 0, 200]);
            let neon_green = Rgb([50, 255, 50]);

            for d in -7..=7 {
                let px = cu + d;
                let py = cv + d;
                if px >= 0 && px < w as i32 && cv >= 0 && cv < h as i32 {
                    frame.put_pixel(px as u32, cv as u32, neon_pink);
                }
                if cu >= 0 && cu < w as i32 && py >= 0 && py < h as i32 {
                    frame.put_pixel(cu as u32, py as u32, neon_pink);
                }
            }
            draw_filled_rect(frame, (cu - 2).max(0) as u32, (cv - 2).max(0) as u32, (cu + 2).min(w as i32 - 1) as u32, (cv + 2).min(h as i32 - 1) as u32, neon_green);
            draw_text(frame, (cu + 8).min(w as i32 - 25) as u32, (cv - 3).max(0) as u32, "CPE", 1, neon_pink);
        } else if rec.is_out_of_view {
            camera_trail.clear();
            bev_trail.clear();
        }

        // 1) Sağ taraf: Homografi tabanlı Kuş Bakışı (BEV IPM) görselini üret
        // (Kamera karesinin zemin dokusunu alabilmek için HUD çizilmeden önceki temiz kareden örnekler)
        let bev_frame = super::bev::render_bev_frame(
            rec,
            &bev_trail,
            bev_w,
            h,
            Some(frame),
            camera,
            ground_plane,
        );

        // 2) Sol taraf: Kamera HUD panelini karenin üstüne bas
        draw_hud_panel(frame, rec, total, &camera_trail, hud);

        // 3) İki görseli yan yana birleştir
        // Sol bölge: Kamera görüntüsü
        for y in 0..h {
            for x in 0..cam_w {
                combined_canvas.put_pixel(x, y, *frame.get_pixel(x, y));
            }
        }
        // Sağ bölge: Homografi / BEV radar görüntüsü
        for y in 0..h {
            for x in 0..bev_w {
                combined_canvas.put_pixel(cam_w + x, y, *bev_frame.get_pixel(x, y));
            }
        }
        // Ortadaki ayırıcı neon dikey çizgi (Cyan)
        for y in 0..h {
            combined_canvas.put_pixel(cam_w - 2, y, Rgb([0, 200, 255]));
            combined_canvas.put_pixel(cam_w - 1, y, Rgb([0, 240, 255]));
            combined_canvas.put_pixel(cam_w, y, Rgb([0, 200, 255]));
        }

        // ffmpeg akışına gönder
        stdin.write_all(combined_canvas.as_raw())?;
    }

    drop(stdin);
    let status = child.wait()?;

    if !status.success() {
        return Err("ffmpeg yan yana video kaydı başarısız oldu".into());
    }

    println!(">>> Asimetrik Yan Yana Video başarıyla kaydedildi: {:?}", output_video_path);
    Ok(())
}

// Yalnızca Homografi Kuş Bakışı (BEV IPM) görüntüsünden oluşan tam ekran video üretir
pub fn render_homography_bev_video(
    frames: &[RgbImage],
    records: &[SpeedRecord],
    output_video_path: &Path,
    fps: f64,
    camera: Option<&PinholeCamera>,
    ground_plane: Option<&GroundPlane>,
) -> Result<(), Box<dyn std::error::Error>> {
    if frames.is_empty() {
        return Err("İşlenecek kare yok".into());
    }

    let (w, h) = frames[0].dimensions();
    let (bev_w, bev_h) = if w >= h {
        let bw = (((w as f64) * 0.65).round() as u32 / 2) * 2;
        (bw, h)
    } else {
        (w, h)
    };

    println!(">>> Özel Homografi Kuş Bakışı (IPM BEV) Video oluşturuluyor: {:?}", output_video_path);
    println!("    Çözünürlük: {}x{}", bev_w, bev_h);

    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", &format!("{}x{}", bev_w, bev_h),
        "-r", &format!("{:.2}", fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "veryfast",
        "-crf", "20",
    ])
    .arg(output_video_path)
    .stdin(Stdio::piped())
    .stdout(Stdio::null())
    .stderr(Stdio::null());

    let mut child = cmd.spawn()?;
    let mut stdin = child.stdin.take().ok_or("ffmpeg stdin açılamadı")?;

    let mut bev_trail: Vec<(f64, f64)> = Vec::new();

    for (idx, frame) in frames.iter().enumerate() {
        let rec = if idx < records.len() { &records[idx] } else { continue };

        if rec.detected && !rec.is_out_of_view {
            let (bx_mm, bz_mm) = (rec.kalman_point_3d.x, rec.kalman_point_3d.z);
            bev_trail.push((bx_mm, bz_mm));
            if bev_trail.len() > 40 {
                bev_trail.remove(0);
            }
        } else if rec.is_out_of_view {
            bev_trail.clear();
        }

        let bev_frame = super::bev::render_bev_frame(
            rec,
            &bev_trail,
            bev_w,
            bev_h,
            Some(frame),
            camera,
            ground_plane,
        );

        stdin.write_all(bev_frame.as_raw())?;
    }

    drop(stdin);
    let status = child.wait()?;
    if !status.success() {
        return Err("ffmpeg homografi BEV video kaydı başarısız oldu".into());
    }
    println!(">>> Homografi Kuş Bakışı Video başarıyla kaydedildi: {:?}", output_video_path);
    Ok(())
}
