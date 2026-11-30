// Girdi: RGB kare (RgbImage), YOLO kutusu [x, y, w, h] (piksel), YOLO güven skoru
//   Örnek: bbox=[172, 34, 80, 89], conf=0.65 (478x850 kare)
// Çıktı: CpeFeatures — kutsal_amac.md'deki 12 CPE özniteliği (FEATURE_NAMES sırasıyla) +
//        etiket üretimi için ham piksel ölçümleri (maske merkezi, elips eksenleri/açısı, alan, kırpılma)
//
// ÖNEMLİ: Bu dosya CPE özniteliklerinin TEK KAYNAĞIDIR. Eğitim (Python) bu öznitelikleri
// Rust'ın dışa aktardığı cpe_features.csv'den okur; çalışma anında aynı fonksiyon kullanılır.
// Hesaplama değişirse FEATURE_VERSION artırılmalıdır, aksi halde eski modeller sessizce bozulur.

use image::RgbImage;
use std::error::Error;

// Öznitelik sözleşmesi sürümü; model meta.json'daki değerle birebir eşleşmek zorundadır
pub const FEATURE_VERSION: u32 = 1;

// kutsal_amac.md CPE tablosundaki 12 özniteliğin sabit sırası
pub const FEATURE_NAMES: [&str; 12] = [
    "bbox_cx",
    "bbox_cy",
    "bbox_width",
    "bbox_height",
    "mask_center_x",
    "mask_center_y",
    "ellipse_major",
    "ellipse_minor",
    "mask_quality",
    "ground_prob",
    "occlusion_ratio",
    "yolo_conf",
];

// Renk histogramı kuantizasyonu: kanal başına 8 bölme (8^3 = 512 hücre)
const BINS: usize = 8;
// Maskenin geçerli sayılması için gereken en az piksel sayısı
const MIN_MASK_AREA: usize = 30;
// Kutunun görüntü kenarına bu kadar pikselden yakınsa kırpılmış sayılır
pub const CLIP_MARGIN_PX: u32 = 3;

// Bir kare için CPE öznitelikleri ve ham ölçümler
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CpeFeatures {
    // FEATURE_NAMES sırasıyla 12 normalize öznitelik
    pub vector: [f64; 12],
    // Maske ağırlık merkezi (piksel)
    pub mask_cx_px: f64,
    pub mask_cy_px: f64,
    // Moment tabanlı elipsin tam eksen uzunlukları (piksel) ve büyük eksen açısı (radyan, x eksenine göre)
    pub major_px: f64,
    pub minor_px: f64,
    pub angle_rad: f64,
    // Maske alanı (piksel)
    pub mask_area: f64,
    // Maske güvenilir mi (alan yeterli mi); değilse maske öznitelikleri kutudan türetilmiştir
    pub mask_ok: bool,
    // Kutu görüntü kenarına değiyor mu
    pub clipped: bool,
}

// Kutunun görüntü kenarına değip değmediğini döner (kırpılmış kutuda genişlik gerçek çapı yansıtmaz)
pub fn is_bbox_clipped(bbox: [u32; 4], width: u32, height: u32) -> bool {
    let [x, y, w, h] = bbox;
    x <= CLIP_MARGIN_PX
        || y <= CLIP_MARGIN_PX
        || x + w >= width.saturating_sub(CLIP_MARGIN_PX)
        || y + h >= height.saturating_sub(CLIP_MARGIN_PX)
}

// Bir pikselin 512 hücreli histogramdaki indeksini döner
fn bin_index(p: &image::Rgb<u8>) -> usize {
    let q = |c: u8| (c as usize * BINS) / 256;
    q(p[0]) * BINS * BINS + q(p[1]) * BINS + q(p[2])
}

// Kare ve kutudan 12 CPE özniteliğini ve ham ölçümleri hesaplar
//
// Yöntem: kutu iç elipsinden ön plan, kutu dışındaki halkadan arka plan renk histogramı kurulur;
// kutu içindeki her piksel P(ön plan) > 0.5 ise maskeye girer; en büyük bağlı bileşen alınır;
// ikinci dereceden momentlerden elips çıkarılır.
//
// Args: frame - RGB kare; bbox - [x, y, w, h]; conf - YOLO güveni (0..1)
// Returns: CpeFeatures
// Raises: kutu boş/geçersizse, kare dışındaysa veya conf [0,1] dışındaysa hata (Fail-Closed)
pub fn extract_features(frame: &RgbImage, bbox: [u32; 4], conf: f64) -> Result<CpeFeatures, Box<dyn Error>> {
    let (img_w, img_h) = frame.dimensions();
    let [bx, by, bw, bh] = bbox;
    if bw == 0 || bh == 0 {
        return Err("CPE: kutu genişliği ve yüksekliği sıfırdan büyük olmalıdır".into());
    }
    if bx >= img_w || by >= img_h {
        return Err("CPE: kutu kare sınırlarının dışında".into());
    }
    if !conf.is_finite() || !(0.0..=1.0).contains(&conf) {
        return Err("CPE: güven skoru 0 ile 1 arasında olmalıdır".into());
    }

    let (wf, hf) = (img_w as f64, img_h as f64);
    let bx1 = bx as f64;
    let by1 = by as f64;
    let bx2 = (bx + bw).min(img_w) as f64;
    let by2 = (by + bh).min(img_h) as f64;
    let (bcx, bcy) = ((bx1 + bx2) / 2.0, (by1 + by2) / 2.0);
    let (bwf, bhf) = (bx2 - bx1, by2 - by1);

    // İlgi bölgesi (ROI): kutunun her yönde %25 genişletilmişi
    let pad_x = 0.25 * bwf;
    let pad_y = 0.25 * bhf;
    let rx1 = (bx1 - pad_x).max(0.0) as u32;
    let ry1 = (by1 - pad_y).max(0.0) as u32;
    let rx2 = ((bx2 + pad_x).min(wf) as u32).max(rx1 + 1);
    let ry2 = ((by2 + pad_y).min(hf) as u32).max(ry1 + 1);

    // Ön plan (iç elips, yarıçap %35) ve arka plan (kutunun %10 dışı) histogramları
    let mut fg = vec![1.0f64; BINS * BINS * BINS];
    let mut bg = vec![1.0f64; BINS * BINS * BINS];
    let (in_rx, in_ry) = (0.35 * bwf, 0.35 * bhf);
    let (out_x1, out_x2) = (bx1 - 0.1 * bwf, bx2 + 0.1 * bwf);
    let (out_y1, out_y2) = (by1 - 0.1 * bhf, by2 + 0.1 * bhf);
    for y in ry1..ry2 {
        for x in rx1..rx2 {
            let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
            let p = frame.get_pixel(x, y);
            let dx = (px - bcx) / in_rx;
            let dy = (py - bcy) / in_ry;
            if dx * dx + dy * dy <= 1.0 {
                fg[bin_index(p)] += 1.0;
            } else if px < out_x1 || px > out_x2 || py < out_y1 || py > out_y2 {
                bg[bin_index(p)] += 1.0;
            }
        }
    }
    let fg_sum: f64 = fg.iter().sum();
    let bg_sum: f64 = bg.iter().sum();
    let p_fg = |p: &image::Rgb<u8>| {
        let i = bin_index(p);
        let a = fg[i] / fg_sum;
        let b = bg[i] / bg_sum;
        a / (a + b)
    };

    // Kutu (%5 genişletilmiş) içindeki aday maske pikselleri
    let mx1 = (bx1 - 0.05 * bwf).max(0.0) as u32;
    let my1 = (by1 - 0.05 * bhf).max(0.0) as u32;
    let mx2 = ((bx2 + 0.05 * bwf).min(wf) as u32).max(mx1 + 1);
    let my2 = ((by2 + 0.05 * bhf).min(hf) as u32).max(my1 + 1);
    let (mw, mh) = ((mx2 - mx1) as usize, (my2 - my1) as usize);
    let mut cand = vec![false; mw * mh];
    for y in 0..mh {
        for x in 0..mw {
            cand[y * mw + x] = p_fg(frame.get_pixel(mx1 + x as u32, my1 + y as u32)) > 0.5;
        }
    }
    let mask = largest_component(&cand, mw, mh);

    // Momentler
    let (mut n, mut sx, mut sy) = (0.0f64, 0.0f64, 0.0f64);
    let mut bottom_row: usize = 0;
    for y in 0..mh {
        for x in 0..mw {
            if mask[y * mw + x] {
                n += 1.0;
                sx += x as f64;
                sy += y as f64;
                bottom_row = bottom_row.max(y);
            }
        }
    }
    let mask_ok = n as usize >= MIN_MASK_AREA;
    let clipped = is_bbox_clipped(bbox, img_w, img_h);

    let (mcx, mcy, major, minor, angle, quality, bottom_px) = if mask_ok {
        let (mx, my) = (sx / n, sy / n);
        let (mut cxx, mut cyy, mut cxy) = (0.0, 0.0, 0.0);
        for y in 0..mh {
            for x in 0..mw {
                if mask[y * mw + x] {
                    let dx = x as f64 - mx;
                    let dy = y as f64 - my;
                    cxx += dx * dx;
                    cyy += dy * dy;
                    cxy += dx * dy;
                }
            }
        }
        cxx /= n;
        cyy /= n;
        cxy /= n;
        let tr = cxx + cyy;
        let det = cxx * cyy - cxy * cxy;
        let disc = ((tr * tr / 4.0) - det).max(0.0).sqrt();
        let l1 = tr / 2.0 + disc;
        let l2 = (tr / 2.0 - disc).max(0.0);
        // Dolu elipste varyans = (yarı eksen)^2 / 4  =>  tam eksen = 4 * sqrt(λ)
        let major = 4.0 * l1.sqrt();
        let minor = 4.0 * l2.sqrt();
        let angle = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
        let iou = ellipse_iou(&mask, mw, mh, mx, my, major / 2.0, minor / 2.0, angle);
        (
            mx1 as f64 + mx + 0.5,
            my1 as f64 + my + 0.5,
            major,
            minor,
            angle,
            iou,
            my1 as f64 + bottom_row as f64 + 1.0,
        )
    } else {
        (bcx, bcy, bwf.max(bhf), bwf.min(bhf), if bhf > bwf { std::f64::consts::FRAC_PI_2 } else { 0.0 }, 0.0, by2)
    };

    // ground_prob: maskenin hemen altındaki şeritte arka plana (zemine) benzeyen piksel oranı
    let band_h = (0.08 * bhf).max(2.0);
    let band_y1 = bottom_px.ceil() as i64;
    let band_y2 = (bottom_px + band_h).ceil() as i64;
    let band_x1 = (mcx - 0.3 * major).floor() as i64;
    let band_x2 = (mcx + 0.3 * major).ceil() as i64;
    let (mut band_n, mut band_bg) = (0.0f64, 0.0f64);
    for y in band_y1.max(0)..band_y2.min(img_h as i64) {
        for x in band_x1.max(0)..band_x2.min(img_w as i64) {
            band_n += 1.0;
            if p_fg(frame.get_pixel(x as u32, y as u32)) < 0.5 {
                band_bg += 1.0;
            }
        }
    }
    let ground_prob = if band_n > 0.0 { band_bg / band_n } else { 0.0 };

    // occlusion_ratio: max(şekil eksikliği, kutu çevresinin kenara değen oranı)
    let ellipse_area = std::f64::consts::PI / 4.0 * major * minor;
    let shape_deficit = if mask_ok && ellipse_area > 0.0 { (1.0 - n / ellipse_area).clamp(0.0, 1.0) } else { 1.0 };
    let border_fraction = border_contact_fraction(bbox, img_w, img_h);
    let occlusion_ratio = shape_deficit.max(border_fraction);

    let norm = wf.max(hf);
    let vector = [
        bcx / wf,
        bcy / hf,
        bwf / wf,
        bhf / hf,
        mcx / wf,
        mcy / hf,
        major / norm,
        minor / norm,
        quality,
        ground_prob,
        occlusion_ratio,
        conf,
    ];
    if vector.iter().any(|v| !v.is_finite()) {
        return Err("CPE: öznitelik vektöründe sonlu olmayan değer oluştu".into());
    }

    Ok(CpeFeatures {
        vector,
        mask_cx_px: mcx,
        mask_cy_px: mcy,
        major_px: major,
        minor_px: minor,
        angle_rad: angle,
        mask_area: n,
        mask_ok,
        clipped,
    })
}

// İkili maskede 4-komşuluklu en büyük bağlı bileşeni döner
fn largest_component(cand: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut label = vec![0u32; w * h];
    let mut best_label = 0u32;
    let mut best_size = 0usize;
    let mut next = 1u32;
    let mut stack = Vec::new();
    for start in 0..w * h {
        if !cand[start] || label[start] != 0 {
            continue;
        }
        let mut size = 0usize;
        label[start] = next;
        stack.push(start);
        while let Some(i) = stack.pop() {
            size += 1;
            let (x, y) = (i % w, i / w);
            let mut visit = |j: usize| {
                if cand[j] && label[j] == 0 {
                    label[j] = next;
                    stack.push(j);
                }
            };
            if x > 0 {
                visit(i - 1);
            }
            if x + 1 < w {
                visit(i + 1);
            }
            if y > 0 {
                visit(i - w);
            }
            if y + 1 < h {
                visit(i + w);
            }
        }
        if size > best_size {
            best_size = size;
            best_label = next;
        }
        next += 1;
    }
    label.iter().map(|&l| best_label != 0 && l == best_label).collect()
}

// Maske ile verilen elipsin (merkez, yarı eksenler, açı) kesişim/birleşim oranını hesaplar
#[allow(clippy::too_many_arguments)]
fn ellipse_iou(mask: &[bool], w: usize, h: usize, cx: f64, cy: f64, a: f64, b: f64, angle: f64) -> f64 {
    if a <= 0.0 || b <= 0.0 {
        return 0.0;
    }
    let (c, s) = (angle.cos(), angle.sin());
    let (mut inter, mut uni) = (0.0f64, 0.0f64);
    for y in 0..h {
        for x in 0..w {
            let dx = x as f64 - cx;
            let dy = y as f64 - cy;
            let u = (dx * c + dy * s) / a;
            let v = (-dx * s + dy * c) / b;
            let in_e = u * u + v * v <= 1.0;
            let in_m = mask[y * w + x];
            if in_e && in_m {
                inter += 1.0;
            }
            if in_e || in_m {
                uni += 1.0;
            }
        }
    }
    if uni > 0.0 { inter / uni } else { 0.0 }
}

// Kutu çevresinin görüntü kenarına değen kısmının oranını döner (0 = hiç değmiyor)
fn border_contact_fraction(bbox: [u32; 4], img_w: u32, img_h: u32) -> f64 {
    let [x, y, w, h] = bbox;
    let (wf, hf) = (w as f64, h as f64);
    let mut touch = 0.0;
    if x <= CLIP_MARGIN_PX {
        touch += hf;
    }
    if x + w >= img_w.saturating_sub(CLIP_MARGIN_PX) {
        touch += hf;
    }
    if y <= CLIP_MARGIN_PX {
        touch += wf;
    }
    if y + h >= img_h.saturating_sub(CLIP_MARGIN_PX) {
        touch += wf;
    }
    (touch / (2.0 * (wf + hf))).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    // Sentetik kare: gri-desenli zemin üzerinde verilen merkez ve yarıçapta kırmızı disk
    fn synthetic_disk(w: u32, h: u32, cx: f64, cy: f64, r: f64) -> RgbImage {
        RgbImage::from_fn(w, h, |x, y| {
            let dx = x as f64 + 0.5 - cx;
            let dy = y as f64 + 0.5 - cy;
            if dx * dx + dy * dy <= r * r {
                Rgb([230, 40, 60])
            } else if (x / 7 + y / 7) % 2 == 0 {
                Rgb([120, 130, 110])
            } else {
                Rgb([90, 100, 140])
            }
        })
    }

    // Disk maskesinin merkezini, eksenlerini ve kalitesini doğru bulduğunu doğrular
    #[test]
    fn test_features_on_synthetic_disk() {
        let img = synthetic_disk(300, 400, 150.0, 200.0, 40.0);
        let f = extract_features(&img, [110, 160, 80, 80], 0.8).unwrap();
        assert!(f.mask_ok);
        assert!(!f.clipped);
        assert!((f.mask_cx_px - 150.0).abs() < 1.0, "cx={}", f.mask_cx_px);
        assert!((f.mask_cy_px - 200.0).abs() < 1.0, "cy={}", f.mask_cy_px);
        assert!((f.major_px - 80.0).abs() < 2.0, "major={}", f.major_px);
        assert!((f.minor_px - 80.0).abs() < 2.0, "minor={}", f.minor_px);
        assert!(f.vector[8] > 0.95, "quality={}", f.vector[8]);
        assert!(f.vector[9] > 0.9, "ground_prob={}", f.vector[9]);
        assert!(f.vector[10] < 0.05, "occlusion={}", f.vector[10]);
        assert_eq!(f.vector[11], 0.8);
    }

    // Kenarda kırpılan diskte kırpılma ve örtülme özniteliklerinin yükseldiğini doğrular
    #[test]
    fn test_features_clipped_disk() {
        let img = synthetic_disk(300, 400, 20.0, 200.0, 40.0);
        let f = extract_features(&img, [0, 160, 60, 80], 0.7).unwrap();
        assert!(f.clipped);
        assert!(f.vector[10] > 0.2, "occlusion={}", f.vector[10]);
    }

    // Geçersiz girdilerin reddedildiğini doğrular (Fail-Closed)
    #[test]
    fn test_features_reject_invalid() {
        let img = synthetic_disk(100, 100, 50.0, 50.0, 10.0);
        assert!(extract_features(&img, [10, 10, 0, 10], 0.5).is_err());
        assert!(extract_features(&img, [200, 10, 10, 10], 0.5).is_err());
        assert!(extract_features(&img, [10, 10, 10, 10], 1.5).is_err());
    }
}
