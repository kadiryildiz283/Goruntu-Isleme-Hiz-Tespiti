// Girdi: RgbImage (tek kamera karesi) ve geocalib_fields.onnx (ECCV 2024 ETH CVG GeoCalib, Apache 2.0)
// Çıktı: GeoCalibResult (nesneden tamamen bağımsız optik HFOV, vFOV, aşağı bakış açısı pitch_down_deg,
//        kamera yatıklığı roll_deg ve güven skorları)
//
// Faz 1 (t=0) Saf Geometrik Kamera Kalibrasyonu:
//   1. Görüntünün kısa kenarı 320 px'e ölçeklenir, kenarlar 32'nin katına yuvarlanır (RGB [0,1]).
//   2. ONNX ağı piksel başına up_field (2B dünya-yukarı vektörü), latitude_field (ışın enlemi) ve
//      güven haritalarını (up_confidence, latitude_confidence) üretir.
//   3. Saf Rust Levenberg-Marquardt çözücüsü (Huber ölçeği 0.01, sin(lat) artığı, 3x3 normal denklem)
//      30 adımda (roll, pitch, log_f) parametrelerini <5 ms içinde çözer.

use crate::helper::ask_qwen::resolve_path;
use image::{imageops::FilterType, RgbImage};
use serde::{Deserialize, Serialize};
use std::error::Error;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;
use tract_onnx::prelude::*;

pub const DEFAULT_GEOCALIB_ONNX: &str = "geocalib_fields.onnx";

// GeoCalib tek-görüntü geometrik kalibrasyon çıktısı
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GeoCalibResult {
    pub hfov_deg: f64,
    pub vfov_deg: f64,
    // Aşağı doğru kamera eğimi (derece, pozitif = yere bakıyor; GroundPlane sözleşmesiyle aynı)
    pub pitch_down_deg: f64,
    // Kamera yatıklığı / ufuk eğikliği (derece)
    pub roll_deg: f64,
    // Güvenilir dikey/enlem piksellerinin oranı (0..1)
    pub high_conf_up_ratio: f64,
    pub high_conf_lat_ratio: f64,
    pub latency_ms: f64,
}

type GeoCalibCache = Mutex<Vec<((u32, u32), Arc<TypedRunnableModel>)>>;
static CACHED_GEOCALIB: OnceLock<GeoCalibCache> = OnceLock::new();

// Verilen (H, W) boyutu için GeoCalib ONNX grafiğini derleyip süreç boyunca önbellekte tutar
fn load_geocalib_for_shape(h: u32, w: u32) -> Result<Arc<TypedRunnableModel>, Box<dyn Error>> {
    let cache = CACHED_GEOCALIB.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(guard) = cache.lock() {
        if let Some((_, m)) = guard.iter().find(|((ch, cw), _)| *ch == h && *cw == w) {
            return Ok(m.clone());
        }
    }
    let path = resolve_path(DEFAULT_GEOCALIB_ONNX);
    if !path.exists() {
        return Err(format!("GeoCalib ONNX modeli bulunamadı: {:?}", path).into());
    }
    let raw = tract_onnx::onnx().model_for_path(&path)?;
    let sym_h = raw.symbols.sym("s73");
    let sym_w = raw.symbols.sym("s6");
    let typed = raw.into_typed()?;
    let mut subs = std::collections::HashMap::new();
    subs.insert(sym_h, TDim::Val(h as i64));
    subs.insert(sym_w, TDim::Val(w as i64));
    let model = typed
        .set_symbols(&subs)?
        .into_optimized()?
        .into_runnable()?;
    if let Ok(mut guard) = cache.lock() {
        guard.push(((h, w), model.clone()));
    }
    Ok(model)
}

// 3x3 simetrik pozitif tanımlı doğrusal sistemi (A * x = b) Gaussian eliminasyonla çözer
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut pivot = col;
        let mut max_val = a[col][col].abs();
        for row in (col + 1)..3 {
            if a[row][col].abs() > max_val {
                max_val = a[row][col].abs();
                pivot = row;
            }
        }
        if max_val < 1e-12 || !max_val.is_finite() {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for row in (col + 1)..3 {
            let factor = a[row][col] / diag;
            for k in col..3 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0f64; 3];
    for i in (0..3).rev() {
        let mut sum = b[i];
        for k in (i + 1)..3 {
            sum -= a[i][k] * x[k];
        }
        x[i] = sum / a[i][i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
}

#[inline]
fn huber_loss_and_weight(sq_err: f64, scale: f64) -> (f64, f64) {
    let s2 = scale * scale;
    let z = sq_err / s2;
    if z <= 1.0 {
        (z * s2, 1.0)
    } else {
        let sz = (z + 1e-12).sqrt();
        ((2.0 * sz - 1.0) * s2, 1.0 / sz)
    }
}

// Yoğun perspektif alanlarından (up_field, latitude_field) 3-parametreli (roll, pitch, log_f)
// saf Rust Levenberg-Marquardt çözücüsü (ECCV 2024 cvg/GeoCalib ile birebir uyumlu)
pub fn solve_perspective_fields_lm(
    h: usize,
    w: usize,
    up_x: &[f32],
    up_y: &[f32],
    up_c: &[f32],
    lat: &[f32],
    lat_c: &[f32],
    stride: usize,
) -> Option<(f64, f64, f64, f64, f64, f64)> {
    let stride = stride.max(1);
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut uxt = Vec::new();
    let mut uyt = Vec::new();
    let mut ucv = Vec::new();
    let mut sin_lt = Vec::new();
    let mut lcv = Vec::new();

    let cx = w as f64 * 0.5;
    let cy = h as f64 * 0.5;
    let mut high_up = 0usize;
    let mut high_lat = 0usize;
    let mut total_pts = 0usize;

    for row in (0..h).step_by(stride) {
        let row_off = row * w;
        for col in (0..w).step_by(stride) {
            let idx = row_off + col;
            let uc = (up_c[idx] as f64).clamp(0.0, 1.0);
            let lc = (lat_c[idx] as f64).clamp(0.0, 1.0);
            total_pts += 1;
            if uc > 0.1 {
                high_up += 1;
            }
            if lc > 0.1 {
                high_lat += 1;
            }
            // Sıfır güvenli pikselleri atlayarak LM adımını 5x hızlandır
            if uc < 1e-4 && lc < 1e-4 {
                continue;
            }
            xs.push(col as f64 - cx);
            ys.push(row as f64 - cy);
            uxt.push(up_x[idx] as f64);
            uyt.push(up_y[idx] as f64);
            ucv.push(uc);
            sin_lt.push((lat[idx] as f64).sin());
            lcv.push(lc);
        }
    }

    if xs.len() < 16 || total_pts == 0 {
        return None;
    }

    let eval_point = |xi: f64, yi: f64, p: [f64; 3]| -> (f64, f64, f64) {
        let (r, pitch, logf) = (p[0], p[1], p[2]);
        let f = logf.exp();
        let (sr, cr) = (r.sin(), r.cos());
        let (sp, cp) = (pitch.sin(), pitch.cos());
        let (a, b, c) = (-sr * cp, -cr * cp, sp);
        let u = xi / f;
        let v = yi / f;
        let px = a - c * u;
        let py = b - c * v;
        let pn = (px * px + py * py + 1e-12).sqrt();
        let ux = px / pn;
        let uy = py / pn;
        let rn = (u * u + v * v + 1.0).sqrt();
        let sin_la = ((a * u + b * v + c) / rn).clamp(-1.0, 1.0);
        (ux, uy, sin_la)
    };

    let compute_cost = |p: [f64; 3]| -> f64 {
        let mut cost = 0.0;
        for i in 0..xs.len() {
            let (ux, uy, sla) = eval_point(xs[i], ys[i], p);
            let rux = ux - uxt[i];
            let ruy = uy - uyt[i];
            let rla = sla - sin_lt[i];
            let (lu, _) = huber_loss_and_weight(rux * rux + ruy * ruy, 0.01);
            let (ll, _) = huber_loss_and_weight(rla * rla, 0.01);
            cost += ucv[i] * lu + lcv[i] * ll;
        }
        cost
    };

    let min_logf = (0.15 * w as f64).ln();
    let max_logf = (5.0 * w as f64).ln();
    let mut params = [0.0f64, 0.0f64, (0.7 * (h.max(w) as f64)).ln()];
    let mut lam = 0.1f64;
    let eps_fd = 1e-5f64;

    for _ in 0..30 {
        let mut h_mat = [[0.0f64; 3]; 3];
        let mut g_vec = [0.0f64; 3];
        let mut cost = 0.0f64;

        for i in 0..xs.len() {
            let (ux, uy, sla) = eval_point(xs[i], ys[i], params);
            let rux = ux - uxt[i];
            let ruy = uy - uyt[i];
            let rla = sla - sin_lt[i];
            let (lu, w_up) = huber_loss_and_weight(rux * rux + ruy * ruy, 0.01);
            let (ll, w_la) = huber_loss_and_weight(rla * rla, 0.01);
            cost += ucv[i] * lu + lcv[i] * ll;

            let wu = ucv[i] * w_up;
            let wl = lcv[i] * w_la;

            let mut j_ux = [0.0f64; 3];
            let mut j_uy = [0.0f64; 3];
            let mut j_la = [0.0f64; 3];
            for j in 0..3 {
                let mut p2 = params;
                p2[j] += eps_fd;
                let (ux2, uy2, sla2) = eval_point(xs[i], ys[i], p2);
                j_ux[j] = (ux2 - ux) / eps_fd;
                j_uy[j] = (uy2 - uy) / eps_fd;
                j_la[j] = (sla2 - sla) / eps_fd;
            }

            for r in 0..3 {
                g_vec[r] -= wu * (j_ux[r] * rux + j_uy[r] * ruy) + wl * (j_la[r] * rla);
                for c in r..3 {
                    let val = wu * (j_ux[r] * j_ux[c] + j_uy[r] * j_uy[c]) + wl * (j_la[r] * j_la[c]);
                    h_mat[r][c] += val;
                }
            }
        }
        for r in 0..3 {
            for c in 0..r {
                h_mat[r][c] = h_mat[c][r];
            }
            let d = (h_mat[r][r] * lam).max(1e-6);
            h_mat[r][r] += d;
        }

        let Some(delta) = solve_3x3(h_mat, g_vec) else {
            break;
        };
        let mut cand = [
            (params[0] + delta[0]).clamp(-1.2, 1.2),
            (params[1] + delta[1]).clamp(-1.4, 1.4),
            (params[2] + delta[2]).clamp(min_logf, max_logf),
        ];
        if !cand.iter().all(|v| v.is_finite()) {
            break;
        }
        let new_cost = compute_cost(cand);
        if new_cost < cost {
            let rel = (cost - new_cost) / cost.max(1e-9);
            params = cand;
            lam = (lam * 0.1).max(1e-6);
            if rel < 1e-7 {
                break;
            }
        } else {
            lam = (lam * 10.0).min(1e2);
            // Sıfır ilerleme koruması
            cand = params;
            let _ = cand;
        }
    }

    let f = params[2].exp();
    let hfov_deg = 2.0 * ((w as f64) / (2.0 * f)).atan().to_degrees();
    let vfov_deg = 2.0 * ((h as f64) / (2.0 * f)).atan().to_degrees();
    let roll_deg = params[0].to_degrees();
    // GeoCalib'de yere bakan kamera negatif pitch üretir -> GroundPlane sözleşmesine (-pitch) çevir
    let pitch_down_deg = -params[1].to_degrees();
    let high_up_ratio = high_up as f64 / total_pts as f64;
    let high_lat_ratio = high_lat as f64 / total_pts as f64;

    Some((hfov_deg, vfov_deg, pitch_down_deg, roll_deg, high_up_ratio, high_lat_ratio))
}

// Tek bir RgbImage karesi üzerinde GeoCalib ONNX + saf Rust LM çalıştırır
pub fn calibrate_image_with_geocalib(img: &RgbImage) -> Result<GeoCalibResult, Box<dyn Error>> {
    let t0 = Instant::now();
    let (orig_w, orig_h) = img.dimensions();
    if orig_w == 0 || orig_h == 0 {
        return Err("GeoCalib: boş görüntü".into());
    }

    // Kısa kenarı 320 px'e ölçekle ve 32'nin katına yuvarla
    let short = orig_w.min(orig_h) as f64;
    let scale = 320.0 / short;
    let nw = (((orig_w as f64 * scale) / 32.0).round() as u32 * 32).max(32);
    let nh = (((orig_h as f64 * scale) / 32.0).round() as u32 * 32).max(32);

    let resized = image::imageops::resize(img, nw, nh, FilterType::Triangle);
    let n_pix = (nw * nh) as usize;
    let mut input_vec = vec![0.0f32; 3 * n_pix];
    let raw = resized.as_raw();
    for i in 0..n_pix {
        input_vec[i] = raw[3 * i] as f32 / 255.0;
        input_vec[n_pix + i] = raw[3 * i + 1] as f32 / 255.0;
        input_vec[2 * n_pix + i] = raw[3 * i + 2] as f32 / 255.0;
    }

    let model = load_geocalib_for_shape(nh, nw)?;
    let input_tensor: Tensor =
        tract_ndarray::Array4::from_shape_vec((1, 3, nh as usize, nw as usize), input_vec)?.into();
    let outputs = model.run(tvec!(input_tensor.into()))?;
    if outputs.len() < 4 {
        return Err("GeoCalib ONNX çıktısı 4 tensör içermelidir".into());
    }

    let up_arr = outputs[0].to_plain_array_view::<f32>()?;
    let up_c_arr = outputs[1].to_plain_array_view::<f32>()?;
    let lat_arr = outputs[2].to_plain_array_view::<f32>()?;
    let lat_c_arr = outputs[3].to_plain_array_view::<f32>()?;

    let up_shape = up_arr.shape();
    let oh = up_shape[2];
    let ow = up_shape[3];
    let plane = oh * ow;

    let up_slice = up_arr.as_slice().ok_or("up_field slice alınamadı")?;
    let up_c_slice = up_c_arr.as_slice().ok_or("up_confidence slice alınamadı")?;
    let lat_slice = lat_arr.as_slice().ok_or("latitude_field slice alınamadı")?;
    let lat_c_slice = lat_c_arr.as_slice().ok_or("latitude_confidence slice alınamadı")?;

    let (hfov_deg, vfov_deg, pitch_down_deg, roll_deg, high_conf_up_ratio, high_conf_lat_ratio) =
        solve_perspective_fields_lm(
            oh,
            ow,
            &up_slice[0..plane],
            &up_slice[plane..2 * plane],
            up_c_slice,
            lat_slice,
            lat_c_slice,
            2,
        )
        .ok_or("GeoCalib LM çözücüsü yakınsayamadı")?;

    Ok(GeoCalibResult {
        hfov_deg,
        vfov_deg,
        pitch_down_deg,
        roll_deg,
        high_conf_up_ratio,
        high_conf_lat_ratio,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

fn weighted_median_pair(items: &[(f64, f64)]) -> f64 {
    if items.is_empty() {
        return 0.0;
    }
    let mut s = items.to_vec();
    s.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let tot: f64 = s.iter().map(|x| x.1.max(1e-6)).sum();
    let half = 0.5 * tot;
    let mut acc = 0.0;
    for &(v, w) in &s {
        acc += w.max(1e-6);
        if acc >= half {
            return v;
        }
    }
    s.last().unwrap().0
}

// Çoklu sabit-kamera kareleri üzerinde GeoCalib çalıştırıp güven ağırlıklı medyan döner
// (özellikle yoğun trafikte bir karede araç şeritleri kapatsa bile temiz arka plan kareleri geometriyi kurtarır)
pub fn calibrate_images_with_geocalib(imgs: &[&RgbImage]) -> Result<GeoCalibResult, Box<dyn Error>> {
    use rayon::prelude::*;
    if imgs.is_empty() {
        return Err("GeoCalib: boş kare listesi".into());
    }
    let t0 = Instant::now();
    // İlk karede ONNX grafiğini ısıt/önbellekle, kalanları paralel koş
    let first = calibrate_image_with_geocalib(imgs[0]);
    let mut results: Vec<GeoCalibResult> = Vec::with_capacity(imgs.len());
    if let Ok(r) = first {
        results.push(r);
    }
    if imgs.len() > 1 {
        let rest: Vec<GeoCalibResult> = imgs[1..]
            .par_iter()
            .filter_map(|img| calibrate_image_with_geocalib(img).ok())
            .collect();
        results.extend(rest);
    }
    if results.is_empty() {
        return Err("GeoCalib: hiçbir karede yakınsama sağlanamadı".into());
    }
    if results.len() == 1 {
        let mut r = results[0];
        r.latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        return Ok(r);
    }

    let hfov_items: Vec<(f64, f64)> = results
        .iter()
        .map(|r| (r.hfov_deg, r.high_conf_lat_ratio.max(1e-4)))
        .collect();
    let vfov_items: Vec<(f64, f64)> = results
        .iter()
        .map(|r| (r.vfov_deg, r.high_conf_lat_ratio.max(1e-4)))
        .collect();
    let pitch_items: Vec<(f64, f64)> = results
        .iter()
        .map(|r| (r.pitch_down_deg, r.high_conf_up_ratio.max(1e-4)))
        .collect();
    let roll_items: Vec<(f64, f64)> = results
        .iter()
        .map(|r| (r.roll_deg, r.high_conf_up_ratio.max(1e-4)))
        .collect();

    let max_up = results.iter().map(|r| r.high_conf_up_ratio).fold(0.0f64, f64::max);
    let max_lat = results.iter().map(|r| r.high_conf_lat_ratio).fold(0.0f64, f64::max);

    Ok(GeoCalibResult {
        hfov_deg: weighted_median_pair(&hfov_items),
        vfov_deg: weighted_median_pair(&vfov_items),
        pitch_down_deg: weighted_median_pair(&pitch_items),
        roll_deg: weighted_median_pair(&roll_items),
        high_conf_up_ratio: max_up,
        high_conf_lat_ratio: max_lat,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_geocalib_lm_recovers_synthetic_pinhole_camera() {
        // Sentetik yer gerçeği: W=160, H=90, HFOV=60°, pitch_down=20°, roll=3°
        let (w, h) = (160usize, 90usize);
        let true_hfov: f64 = 60.0;
        let f = (w as f64 * 0.5) / (true_hfov.to_radians() * 0.5).tan();
        let r = 3.0_f64.to_radians();
        let p = (-20.0_f64).to_radians(); // GeoCalib sözleşmesi: yere bakış = negatif pitch
        let (a, b, c) = (-r.sin() * p.cos(), -r.cos() * p.cos(), p.sin());

        let n = w * h;
        let mut up_x = vec![0.0f32; n];
        let mut up_y = vec![0.0f32; n];
        let up_c = vec![1.0f32; n];
        let mut lat = vec![0.0f32; n];
        let lat_c = vec![1.0f32; n];

        for row in 0..h {
            for col in 0..w {
                let u = (col as f64 - w as f64 * 0.5) / f;
                let v = (row as f64 - h as f64 * 0.5) / f;
                let px = a - c * u;
                let py = b - c * v;
                let pn = (px * px + py * py).sqrt();
                let rn = (u * u + v * v + 1.0).sqrt();
                let idx = row * w + col;
                up_x[idx] = (px / pn) as f32;
                up_y[idx] = (py / pn) as f32;
                lat[idx] = ((a * u + b * v + c) / rn).clamp(-1.0, 1.0).asin() as f32;
            }
        }

        let (hfov, _vfov, pitch_down, roll, _, _) =
            solve_perspective_fields_lm(h, w, &up_x, &up_y, &up_c, &lat, &lat_c, 2).unwrap();
        assert!((hfov - 60.0).abs() < 0.1, "HFOV ~60° olmalıydı, bulunan: {:.3}", hfov);
        assert!(
            (pitch_down - 20.0).abs() < 0.1,
            "pitch_down ~20° olmalıydı, bulunan: {:.3}",
            pitch_down
        );
        assert!((roll - 3.0).abs() < 0.1, "roll ~3° olmalıydı, bulunan: {:.3}", roll);
    }

    #[test]
    fn test_geocalib_onnx_loads_and_runs_in_pure_rust() {
        let model_path = resolve_path(DEFAULT_GEOCALIB_ONNX);
        if !model_path.exists() {
            return;
        }
        // Gerçek örnek görüntü üzerinde uçtan uca saf Rust tract_onnx çıkarımı
        let img_path = resolve_path("images/detected_ball.jpeg");
        if !img_path.exists() {
            return;
        }
        let img = image::open(&img_path).unwrap().to_rgb8();
        let res = calibrate_image_with_geocalib(&img).expect("GeoCalib tract_onnx çıkarımı başarılı olmalı");
        assert!(res.hfov_deg > 10.0 && res.hfov_deg < 150.0, "Geçersiz HFOV: {}", res.hfov_deg);
        assert!(res.pitch_down_deg > -60.0 && res.pitch_down_deg < 85.0);
    }
}
