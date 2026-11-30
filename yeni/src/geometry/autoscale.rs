// Girdi: VLM tarafından piksel koordinatlarıyla (0..1000) çıkarılmış sahne çapaları (anchors),
//        hedef kutu, VLM doğrudan boyut tahmini, optik lens sınıflaması ve görüntü boyutları (width, height)
// Çıktı: AutoScaleResult (olasılıksal ters-varyans birleştirilmiş metrik hedef genişliği mm,
//        ölçek belirsizliği %, optik tutarlılıklı HFOV derece ve çapa denetim izi)
//
// kutsal_amac.md Madde 3 (AutoScale):
//   Sahnedeki standart ölçülü nesnelerin (şerit, plaka, tekerlek, kapı, A4, karo, el, kalem vb.)
//   piksel genişlikleri ile hedef nesnenin piksel genişliğini göreceli olarak oranlayıp
//   log-ölçek uzayında Huber / chi-kare aykırı değer elemeli ters-varyans füzyonu yapar.

use crate::geometry::geocalib::GeoCalibResult;
use serde::{Deserialize, Serialize};

// Çapa nesnesinin hedef nesneye göre derinlik ilişkisi (perspektif eşitsizliği için)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DepthRelation {
    SamePlane,
    Closer,
    Farther,
    #[default]
    Unknown,
}

impl DepthRelation {
    pub fn parse(raw: &str) -> Self {
        let s = raw.trim().to_lowercase();
        if s.contains("same") || s.contains("equal") || s.contains("near_target") || s.contains("adjacent") {
            Self::SamePlane
        } else if s.contains("closer") || s.contains("foreground") || s.contains("nearer") {
            Self::Closer
        } else if s.contains("farther") || s.contains("further") || s.contains("background") || s.contains("behind") {
            Self::Farther
        } else {
            Self::Unknown
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SamePlane => "same_plane",
            Self::Closer => "closer",
            Self::Farther => "farther",
            Self::Unknown => "unknown",
        }
    }
}

impl Serialize for DepthRelation {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for DepthRelation {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer).unwrap_or_default();
        Ok(Self::parse(&s))
    }
}

// VLM tarafından sahnede tespit edilen gerçek ölçülü referans çapa nesnesi
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VlmAnchor {
    pub name: String,
    // [x1, y1, x2, y2] — 0..1000 normalize görüntü koordinatları
    #[serde(default)]
    pub bbox_1000: Option<[f64; 4]>,
    // "width" | "height" | "diameter" | "diagonal"
    #[serde(default = "default_axis")]
    pub measured_axis: String,
    // Çapanın gerçek fiziksel ölçüsü (cm)
    #[serde(default)]
    pub known_dimension_cm: f64,
    // Çapa boyut önselinin yüzde belirsizliği (örn. A4/plaka=%5, şerit/kapı=%12, mobilya=%25)
    #[serde(default = "default_anchor_unc_pct")]
    pub uncertainty_pct: f64,
    #[serde(default)]
    pub depth_relation: DepthRelation,
}

fn default_axis() -> String {
    "width".to_string()
}

fn default_anchor_unc_pct() -> f64 {
    15.0
}

// VLM'in hedef nesne için ürettiği göreceli + semantik metrik tahmini
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TargetMetricPrior {
    // Hedefin [x1, y1, x2, y2] (0..1000) kutusu (YOLO varsa doğrudan kesin kutu verilir)
    #[serde(default)]
    pub target_bbox_1000: Option<[f64; 4]>,
    // "compact_hatchback" | "sedan" | "suv_crossover" | "pickup_truck" | "van" | "bus" | "truck" | "ball" | "other"
    #[serde(default)]
    pub body_segment: String,
    // Doğrudan tahmin edilen hedef genişliği / çapı (cm); araçlarda idealde ayna dahil
    #[serde(default)]
    pub direct_width_cm: f64,
    // İsteğe bağlı: araç gövde (aynasız) genişliği (cm)
    #[serde(default)]
    pub body_only_width_cm: Option<f64>,
    // direct_width_cm ayna payını içeriyor mu?
    #[serde(default)]
    pub includes_mirrors: Option<bool>,
    // Doğrudan tahminin yüzde belirsizliği (örn. araba=%8, genel cisim=%35)
    #[serde(default = "default_target_sigma_pct")]
    pub width_sigma_pct: f64,
    // En iyi karşılaştırma çapasının adı
    #[serde(default)]
    pub best_anchor_name: Option<String>,
    // Hedef boyutu / seçili çapa boyutu oranı (göreceli ölçek zinciri)
    #[serde(default)]
    pub target_to_anchor_ratio: Option<f64>,
}

fn default_target_sigma_pct() -> f64 {
    20.0
}

// VLM'in kamera optiği ve lens bozulması sınıflaması
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OpticsPrior {
    // "none" | "mild_barrel" | "strong_fisheye"
    #[serde(default)]
    pub lens_distortion: String,
    // "telephoto" | "standard_action_cam" | "smartphone" | "dashcam" | "wide_cctv" | "ultrawide_fisheye" | "webcam"
    #[serde(default)]
    pub camera_class: String,
    #[serde(default)]
    pub estimated_hfov_deg: f64,
    #[serde(default = "default_hfov_sigma_deg")]
    pub hfov_sigma_deg: f64,
    #[serde(default)]
    pub estimated_camera_height_cm: f64,
    #[serde(default)]
    pub estimated_pitch_deg: f64,
}

fn default_hfov_sigma_deg() -> f64 {
    8.0
}

// Tek bir çapanın hedef için ima ettiği metrik boyut kaydı (tam denetlenebilirlik için)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnchorImpliedScale {
    pub anchor_name: String,
    pub method: String, // "bbox_ratio" | "vlm_ratio"
    pub implied_target_mm: f64,
    pub sigma_pct: f64,
    pub accepted: bool,
}

// AutoScale olasılıksal çözüm çıktısı
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoScaleResult {
    pub width_mm: f64,
    pub width_sigma_pct: f64,
    pub hfov_deg: f64,
    pub hfov_sigma_deg: f64,
    #[serde(default)]
    pub pitch_down_deg: f64,
    #[serde(default)]
    pub roll_deg: f64,
    pub scale_source: String, // "anchor_fused" | "ratio_fused" | "vlm_direct" | "vehicle_class_failsafe"
    pub n_valid_anchors: usize,
    pub scale_confidence: f64,
    pub anchor_estimates: Vec<AnchorImpliedScale>,
    pub optics_adjusted: bool,
    #[serde(default)]
    pub geocalib_used_hfov: bool,
    #[serde(default)]
    pub geocalib_used_pitch: bool,
}

// [x1, y1, x2, y2] (0..1000) kutusunun seçilen eksendeki gerçek piksel uzunluğunu (görüntü en/boy oranı korunarak) hesaplar
pub fn bbox_axis_px(bbox_1000: &[f64; 4], axis: &str, img_w: u32, img_h: u32) -> Option<f64> {
    if !bbox_1000.iter().all(|v| v.is_finite()) || img_w == 0 || img_h == 0 {
        return None;
    }
    let dx_norm = (bbox_1000[2] - bbox_1000[0]).abs();
    let dy_norm = (bbox_1000[3] - bbox_1000[1]).abs();
    if dx_norm <= 0.0 || dy_norm <= 0.0 || dx_norm > 1050.0 || dy_norm > 1050.0 {
        return None;
    }
    let w_px = dx_norm * (img_w as f64) / 1000.0;
    let h_px = dy_norm * (img_h as f64) / 1000.0;
    let px = match axis.trim().to_lowercase().as_str() {
        "height" | "vertical" | "h" => h_px,
        "length" | "longest" | "major" | "max" => w_px.max(h_px),
        "diameter" | "mean" | "avg" => 0.5 * (w_px + h_px),
        "diagonal" | "diag" => w_px.hypot(h_px),
        _ => w_px,
    };
    if px.is_finite() && px >= 4.0 {
        Some(px)
    } else {
        None
    }
}

// Araç gövde segmentine göre standart ayna payı (cm) ve segment genişlik önselini (ayna dahil, cm) döner
fn vehicle_segment_mirror_allowance_cm(segment: &str) -> (f64, f64) {
    let s = segment.trim().to_lowercase();
    if s.contains("bus") || s.contains("coach") {
        (30.0, 255.0)
    } else if s.contains("semi") || s.contains("heavy_truck") || s.contains("lorry") {
        (30.0, 255.0)
    } else if s.contains("pickup") || s.contains("f-150") || s.contains("truck") {
        (28.0, 228.0)
    } else if s.contains("van") || s.contains("minivan") || s.contains("mpv") {
        (26.0, 215.0)
    } else if s.contains("suv") || s.contains("crossover") || s.contains("4x4") {
        (24.0, 210.0)
    } else if s.contains("compact") || s.contains("hatch") || s.contains("mini") || s.contains("city") {
        (22.0, 198.0)
    } else if s.contains("sedan") || s.contains("wagon") || s.contains("coupe") {
        (23.0, 206.0)
    } else {
        (23.0, 205.0)
    }
}

// VLM doğrudan araç genişliğini aynalı optik genişliğe (mm) çevirir (segment bilgisini ezmeden!)
fn resolve_direct_vehicle_width_mm(target: &TargetMetricPrior) -> (f64, bool) {
    let (mirror_cm, seg_default_cm) = vehicle_segment_mirror_allowance_cm(&target.body_segment);
    let raw_cm = if target.direct_width_cm > 50.0 {
        target.direct_width_cm
    } else if let Some(body) = target.body_only_width_cm {
        if body > 50.0 {
            body + mirror_cm
        } else {
            0.0
        }
    } else {
        0.0
    };

    if raw_cm < 50.0 {
        // Boş yol karesinde hedef görünmüyorsa segment önseli (varsayılan 2050 mm) ile güvenli devam
        return (seg_default_cm * 10.0, true);
    }

    let with_mirrors_cm = match target.includes_mirrors {
        Some(true) => {
            // Standart bir binek otomobilin ayna dahil genişliği fiziksel olarak <190 cm olamaz;
            // VLM "includes_mirrors: true" dese bile 155..190 cm bandı aynasız gövde genişliğidir.
            if (155.0..=190.0).contains(&raw_cm) && !target.body_segment.to_lowercase().contains("mini") {
                raw_cm + mirror_cm
            } else {
                raw_cm
            }
        }
        Some(false) => raw_cm + mirror_cm,
        None => {
            if (155.0..=192.0).contains(&raw_cm) {
                raw_cm + mirror_cm
            } else {
                raw_cm
            }
        }
    };

    (with_mirrors_cm.clamp(155.0, 290.0) * 10.0, false)
}

// Optik lens sınıfı + distorsiyon işareti ile HFOV tutarlılık kontrolü (sıfır veri seti sızıntısı; saf optik fiziği)
pub fn resolve_optics_hfov(optics: &OpticsPrior, metadata_hfov_deg: Option<f64>) -> (f64, f64, bool) {
    if let Some(meta_h) = metadata_hfov_deg {
        if meta_h.is_finite() && (30.0..=145.0).contains(&meta_h) {
            return (meta_h, 2.0, true);
        }
    }

    let raw_hfov = if optics.estimated_hfov_deg.is_finite() && optics.estimated_hfov_deg > 10.0 {
        optics.estimated_hfov_deg.clamp(35.0, 135.0)
    } else {
        70.0
    };
    let raw_sigma = if optics.hfov_sigma_deg.is_finite() && optics.hfov_sigma_deg > 1.0 {
        optics.hfov_sigma_deg.clamp(2.0, 25.0)
    } else {
        8.0
    };

    let dist = optics.lens_distortion.trim().to_lowercase();
    let cls = optics.camera_class.trim().to_lowercase();

    // Optik tutarlılık aralığı: VLM'in kendi gözlemlediği lens distorsiyonu / kamera sınıfı ile
    // söylediği sayısal HFOV çelişiyorsa (ör. geniş açılı varil distorsiyonlu CCTV'ye 70° demek),
    // ters-varyans ağırlıklı fiziksel optik bandına çek.
    let prior: Option<(f64, f64)> = if dist.contains("fisheye") || dist.contains("strong") || cls.contains("fisheye") || cls.contains("ultrawide") {
        Some((112.0, 10.0))
    } else if cls.contains("wide_cctv") || cls.contains("security") || cls.contains("cctv") || cls.contains("doorbell") {
        if dist.contains("barrel") || dist.contains("mild") || dist.contains("curved") {
            Some((102.0, 9.0))
        } else {
            Some((94.0, 11.0))
        }
    } else if cls.contains("dashcam") {
        Some((105.0, 12.0))
    } else if dist.contains("barrel") || dist.contains("mild") {
        Some((92.0, 12.0))
    } else if cls.contains("telephoto") || cls.contains("zoom") {
        Some((45.0, 8.0))
    } else if cls.contains("action") || cls.contains("roadside") || cls.contains("tripod") {
        // Doğrusal (rectilinear) aksiyon kamerası / standart tripod kamera (~65°)
        if dist.contains("none") || dist.contains("straight") || dist.is_empty() {
            Some((66.0, 7.0))
        } else {
            None
        }
    } else {
        None
    };

    if let Some((prior_h, prior_sig)) = prior {
        // Yalnızca ham tahmin ile optik sınıf önseli arasında belirgin çelişki (> 1.0 sigma) varsa birleştir
        if (raw_hfov - prior_h).abs() > prior_sig {
            let w_raw = 1.0 / (raw_sigma * raw_sigma);
            let w_pr = 1.0 / (prior_sig * prior_sig);
            let fused = (w_raw * raw_hfov + w_pr * prior_h) / (w_raw + w_pr);
            let fused_sig = (1.0 / (w_raw + w_pr)).sqrt().max(3.5);
            return (fused.clamp(35.0, 135.0), fused_sig, true);
        }
    }

    (raw_hfov, raw_sigma, false)
}

// Ağırlıklı medyan yardımcısı
fn weighted_median(items: &[(f64, f64)]) -> f64 {
    if items.is_empty() {
        return 0.0;
    }
    let mut sorted = items.to_vec();
    sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let total_w: f64 = sorted.iter().map(|x| x.1.max(0.0)).sum();
    if total_w <= 0.0 {
        return sorted[sorted.len() / 2].0;
    }
    let half = 0.5 * total_w;
    let mut acc = 0.0;
    for &(val, w) in &sorted {
        acc += w.max(0.0);
        if acc >= half {
            return val;
        }
    }
    sorted.last().unwrap().0
}

// Ana AutoScale çözücü (geriye dönük uyumlu sarmalayıcı, GeoCalib olmadan)
#[allow(dead_code)]
pub fn resolve_autoscale(
    target: &TargetMetricPrior,
    anchors: &[VlmAnchor],
    optics: &OpticsPrior,
    is_vehicle: bool,
    img_w: u32,
    img_h: u32,
    metadata_hfov_deg: Option<f64>,
) -> AutoScaleResult {
    resolve_autoscale_with_geocalib(target, anchors, optics, is_vehicle, img_w, img_h, metadata_hfov_deg, None)
}

// Ana AutoScale + GeoCalib birleşik çözücü:
//   - Sahne çapaları + göreceli oran + semantik önsel + perspektif eşitsizlikleri (genişlik)
//   - Optik kapılı GeoCalib + VLM ters-varyans füzyonu (HFOV + nesneden bağımsız pitch/roll)
pub fn resolve_autoscale_with_geocalib(
    target: &TargetMetricPrior,
    anchors: &[VlmAnchor],
    optics: &OpticsPrior,
    is_vehicle: bool,
    img_w: u32,
    img_h: u32,
    metadata_hfov_deg: Option<f64>,
    geocalib: Option<GeoCalibResult>,
) -> AutoScaleResult {
    let (mut hfov_deg, mut hfov_sigma_deg, mut optics_adjusted) = resolve_optics_hfov(optics, metadata_hfov_deg);
    let mut pitch_down_deg = optics.estimated_pitch_deg.clamp(-15.0, 85.0);
    let mut roll_deg = 0.0f64;
    let mut geocalib_used_hfov = false;
    let mut geocalib_used_pitch = false;

    if let Some(gc) = geocalib {
        roll_deg = gc.roll_deg;

        // 1) Nesneden bağımsız yerçekimi eğimi (pitch_down_deg):
        // Güvenilir dikey perspektif alanı varsa (up_conf >= %0.8) GeoCalib pitch'i VLM tahminiyle birleştir.
        // Özellikle SGPE'nin çalışmadığı araç-dışı zemin nesnelerinde (top, robot, yaya, bisiklet, motosiklet)
        // ve dik açılı kameralarda zemin düzlemini yüksek doğrulukla başlatır.
        if gc.high_conf_up_ratio >= 0.008 && (-15.0..=82.0).contains(&gc.pitch_down_deg) {
            let sig_geo_p: f64 = if gc.high_conf_up_ratio >= 0.02 { 3.0 } else { 4.5 };
            let sig_vlm_p: f64 = if !is_vehicle { 12.0 } else { 8.0 };
            let wp_g = 1.0 / (sig_geo_p * sig_geo_p);
            let wp_v = 1.0 / (sig_vlm_p * sig_vlm_p);
            pitch_down_deg = ((wp_g * gc.pitch_down_deg + wp_v * pitch_down_deg) / (wp_g + wp_v)).clamp(-15.0, 85.0);
            geocalib_used_pitch = true;
        }

        // 2) Optik kapılı HFOV füzyonu:
        // geocalib_fields.onnx pinhole ağırlıklarıyla eğitildiği için YALNIZCA doğrusal (rectilinear)
        // lenslerde (lens_distortion == none ve wide_cctv/fisheye/dashcam DEĞİL) HFOV füzyonuna katılır.
        // Varil distorsiyonlu geniş CCTV'lerde pinhole GeoCalib HFOV'u daralttığından kapılanır.
        let dist_l = optics.lens_distortion.trim().to_lowercase();
        let cls_l = optics.camera_class.trim().to_lowercase();
        let is_rectilinear = (dist_l.is_empty() || dist_l.contains("none") || dist_l.contains("straight"))
            && !cls_l.contains("wide_cctv")
            && !cls_l.contains("cctv")
            && !cls_l.contains("fisheye")
            && !cls_l.contains("ultrawide")
            && !cls_l.contains("dashcam");

        if metadata_hfov_deg.is_none()
            && is_rectilinear
            && gc.high_conf_lat_ratio >= 0.012
            && (22.0..=95.0).contains(&gc.hfov_deg)
        {
            // Telefoto kameralarda (ör. 30..50° UTFPR trafik köprüsü) GeoCalib geometrik olarak
            // çok güçlü ayrım sağlar; standart doğrusal lenslerde (52..90°) dengeli füzyon yapılır.
            let sig_geo_h: f64 = if gc.hfov_deg < 52.0 && gc.high_conf_lat_ratio >= 0.02 {
                5.5
            } else {
                9.0
            };
            let sig_vlm_h = hfov_sigma_deg.clamp(4.0, 15.0);
            let wh_g = 1.0 / (sig_geo_h * sig_geo_h);
            let wh_v = 1.0 / (sig_vlm_h * sig_vlm_h);
            hfov_deg = ((wh_g * gc.hfov_deg + wh_v * hfov_deg) / (wh_g + wh_v)).clamp(22.0, 135.0);
            hfov_sigma_deg = (1.0 / (wh_g + wh_v)).sqrt().max(3.0);
            optics_adjusted = true;
            geocalib_used_hfov = true;
        }
    }

    // 1. Doğrudan semantik tahmin (mm) ve belirsizliği (kesir)
    let (direct_mm, used_failsafe) = if is_vehicle {
        resolve_direct_vehicle_width_mm(target)
    } else {
        let w_mm = if target.direct_width_cm.is_finite() && target.direct_width_cm > 0.5 {
            (target.direct_width_cm * 10.0).clamp(5.0, 20_000.0)
        } else {
            40.0
        };
        (w_mm, target.direct_width_cm <= 0.5)
    };

    // Araçlarda semantik boyut önseli güçlüdür (~%9), genel/bilinmeyen cisimlerde zayıftır (~%35+)
    let direct_sigma_frac = if is_vehicle {
        (target.width_sigma_pct / 100.0).clamp(0.06, 0.20)
    } else {
        (target.width_sigma_pct / 100.0).clamp(0.15, 0.65)
    };

    // 2. Hedef piksel genişliği (0..1000 kutudan)
    let target_px = target
        .target_bbox_1000
        .as_ref()
        .and_then(|b| bbox_axis_px(b, "width", img_w, img_h));

    // 3. Sahnedeki referans çapalardan ima edilen hedef boyutlarını ve perspektif sınırlarını çıkar
    let mut raw_candidates: Vec<(String, String, f64, f64)> = Vec::new(); // (name, method, implied_mm, sigma_frac)
    let mut lower_bounds_mm: Vec<f64> = Vec::new(); // Closer çapadan gelen alt sınır
    let mut upper_bounds_mm: Vec<f64> = Vec::new(); // Farther çapadan gelen üst sınır

    for anc in anchors {
        if !(anc.known_dimension_cm.is_finite() && anc.known_dimension_cm > 0.2 && anc.known_dimension_cm < 5000.0) {
            continue;
        }
        let anc_sig_prior = (anc.uncertainty_pct / 100.0).clamp(0.04, 0.45);

        // 3a. Piksel-kutu tabanlı doğrudan oran transferi (en objektif metrik yol)
        if let (Some(t_px), Some(ref a_bbox)) = (target_px, anc.bbox_1000) {
            if let Some(a_px) = bbox_axis_px(a_bbox, &anc.measured_axis, img_w, img_h) {
                let implied_mm = (anc.known_dimension_cm * 10.0) * (t_px / a_px);
                if implied_mm.is_finite() && (5.0..=15_000.0).contains(&implied_mm) {
                    // Kutu kuantalama belirsizliği + çapa belirsizliği + düzlem kalıntısı
                    let quant_sig = (4.0 / a_px) + (4.0 / t_px);
                    let total_sig = (anc_sig_prior.powi(2) + quant_sig.powi(2) + 0.10_f64.powi(2))
                        .sqrt()
                        .clamp(0.08, 0.60);

                    // Perspektif zemin derinlik doğrulaması:
                    // Eğimli (pitch > 8°) kamerada çapanın tabanı hedefin tabanından görüntüde çok daha yukarıdaysa
                    // (y2_anchor + 180 < y2_target), çapa geometrik olarak daha UZAKTADIR (same_plane olamaz!).
                    let eff_rel = if anc.depth_relation == DepthRelation::SamePlane && optics.estimated_pitch_deg > 8.0 {
                        if let Some(tb) = target.target_bbox_1000 {
                            let y2_t = tb[1].max(tb[3]);
                            let y2_a = a_bbox[1].max(a_bbox[3]);
                            if y2_a + 180.0 < y2_t {
                                DepthRelation::Farther
                            } else if y2_a > y2_t + 220.0 {
                                DepthRelation::Closer
                            } else {
                                DepthRelation::SamePlane
                            }
                        } else {
                            anc.depth_relation
                        }
                    } else {
                        anc.depth_relation
                    };

                    match eff_rel {
                        DepthRelation::SamePlane => {
                            raw_candidates.push((anc.name.clone(), "bbox_ratio".to_string(), implied_mm, total_sig));
                        }
                        DepthRelation::Closer => {
                            // Çapa kameraya daha yakınsa, hedef düzleminde cm/px DAHA BÜYÜKTÜR -> alt sınır
                            lower_bounds_mm.push(implied_mm * 0.85);
                        }
                        DepthRelation::Farther => {
                            // Çapa kameradan daha uzaksa, hedef düzleminde cm/px DAHA KÜÇÜKTÜR -> üst sınır
                            upper_bounds_mm.push(implied_mm * 1.15);
                        }
                        DepthRelation::Unknown => {
                            // Derinlik bilinmiyorsa yalnızca çok düşük ağırlıkla kabul et
                            raw_candidates.push((
                                anc.name.clone(),
                                "bbox_ratio".to_string(),
                                implied_mm,
                                (total_sig * 2.0).min(0.75),
                            ));
                        }
                    }
                }
            }
        }
    }

    // 3b. VLM'in açıkça beyan ettiği target_to_anchor_ratio zinciri (bbox yoksa veya ek doğrulama için)
    if let (Some(best_name), Some(ratio)) = (&target.best_anchor_name, target.target_to_anchor_ratio) {
        if ratio.is_finite() && (0.02..=50.0).contains(&ratio) {
            let best_l = best_name.trim().to_lowercase();
            if let Some(anc) = anchors.iter().find(|a| {
                let al = a.name.trim().to_lowercase();
                al == best_l || al.contains(&best_l) || best_l.contains(&al)
            }) {
                if anc.known_dimension_cm > 0.2
                    && matches!(anc.depth_relation, DepthRelation::SamePlane | DepthRelation::Unknown)
                {
                    let already_bbox = raw_candidates
                        .iter()
                        .any(|c| c.0.eq_ignore_ascii_case(&anc.name) && c.1 == "bbox_ratio");
                    if !already_bbox {
                        let implied_mm = anc.known_dimension_cm * 10.0 * ratio;
                        if implied_mm.is_finite() && (5.0..=15_000.0).contains(&implied_mm) {
                            let anc_sig = (anc.uncertainty_pct / 100.0).clamp(0.05, 0.45);
                            let total_sig = (anc_sig.powi(2) + 0.16_f64.powi(2)).sqrt().clamp(0.12, 0.65);
                            raw_candidates.push((anc.name.clone(), "vlm_ratio".to_string(), implied_mm, total_sig));
                        }
                    }
                }
            }
        }
    }

    // 4. Fiziksel aralık filtresi (araçlar için saçma çapa eşleşmelerini eler)
    let (phys_min_mm, phys_max_mm) = if is_vehicle {
        (1450.0, 3100.0)
    } else {
        (5.0, 15_000.0)
    };

    // 5. Log-uzayında aykırı değer (chi-kare) elemeli ters-varyans füzyonu
    let valid_log_items: Vec<(f64, f64)> = raw_candidates
        .iter()
        .filter(|c| (phys_min_mm..=phys_max_mm).contains(&c.2))
        .map(|c| (c.2.ln(), 1.0 / (c.3 * c.3)))
        .collect();

    let mut anchor_estimates = Vec::with_capacity(raw_candidates.len());
    let mut accepted_anchors: Vec<(f64, f64, &str)> = Vec::new(); // (ln_mm, inv_var, method)

    if !valid_log_items.is_empty() {
        let med_ln = weighted_median(&valid_log_items);
        for c in &raw_candidates {
            let in_phys = (phys_min_mm..=phys_max_mm).contains(&c.2);
            let z_score = if valid_log_items.len() >= 2 {
                (c.2.ln() - med_ln).abs() / c.3.max(0.10)
            } else {
                0.0
            };
            // Araçlarda doğrudan semantik önselden >%45 sapan gürültülü çapayı ele
            let vehicle_consistent = !is_vehicle || (c.2.ln() - direct_mm.ln()).abs() <= 0.38;
            let accepted = in_phys && z_score <= 2.5 && vehicle_consistent;
            if accepted {
                accepted_anchors.push((c.2.ln(), 1.0 / (c.3 * c.3), c.1.as_str()));
            }
            anchor_estimates.push(AnchorImpliedScale {
                anchor_name: c.0.clone(),
                method: c.1.clone(),
                implied_target_mm: c.2,
                sigma_pct: c.3 * 100.0,
                accepted,
            });
        }
    }

    let n_valid_anchors = accepted_anchors.len();
    let (mut fused_mm, mut fused_sigma_frac, scale_source) = if n_valid_anchors > 0 && !used_failsafe {
        let w_anc_sum: f64 = accepted_anchors.iter().map(|x| x.1).sum();
        let ln_anc = accepted_anchors.iter().map(|x| x.0 * x.1).sum::<f64>() / w_anc_sum;
        let sigma_anc = (1.0 / w_anc_sum).sqrt();

        // Genel nesnelerde (top vb.) eğer güvenilir same-plane çapa varsa ve VLM doğrudan tahmini
        // çapadan 2x+ sapıyorsa (video1.mp4: 200mm vs 40mm gibi), doğrudan VLM tahmininin ağırlığını düşür!
        let discrepancy = (ln_anc - direct_mm.ln()).abs();
        let eff_direct_sigma = if !is_vehicle && discrepancy > 0.55 {
            (direct_sigma_frac * 2.5).max(0.75)
        } else {
            direct_sigma_frac
        };

        let w_dir = 1.0 / (eff_direct_sigma * eff_direct_sigma);
        let w_tot = w_anc_sum + w_dir;
        let ln_fused = (ln_anc * w_anc_sum + direct_mm.ln() * w_dir) / w_tot;
        let sig_fused = (1.0 / w_tot).sqrt().max(sigma_anc.min(direct_sigma_frac) * 0.7);
        let has_bbox = accepted_anchors.iter().any(|x| x.2 == "bbox_ratio");
        let src = if has_bbox { "anchor_fused" } else { "ratio_fused" };
        (ln_fused.exp(), sig_fused, src.to_string())
    } else if n_valid_anchors > 0 && used_failsafe {
        // VLM doğrudan boyut vermediyse ama çapa çalıştıysa çapayı kullan
        let w_anc_sum: f64 = accepted_anchors.iter().map(|x| x.1).sum();
        let ln_anc = accepted_anchors.iter().map(|x| x.0 * x.1).sum::<f64>() / w_anc_sum;
        let sigma_anc = (1.0 / w_anc_sum).sqrt();
        (ln_anc.exp(), sigma_anc, "anchor_fused".to_string())
    } else {
        let src = if used_failsafe {
            "vehicle_class_failsafe"
        } else {
            "vlm_direct"
        };
        (direct_mm, direct_sigma_frac, src.to_string())
    };

    // 6. Perspektif eşitsizlik sınırları (Closer -> alt sınır, Farther -> üst sınır) — yalnızca genel nesnelerde
    if !is_vehicle {
        if let Some(&lb) = lower_bounds_mm.iter().max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)) {
            if lb.is_finite() && lb < phys_max_mm && fused_mm < lb {
                fused_mm = 0.5 * (fused_mm + lb);
                fused_sigma_frac = (fused_sigma_frac * 1.25).min(0.80);
            }
        }
        if let Some(&ub) = upper_bounds_mm.iter().min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)) {
            if ub.is_finite() && ub > phys_min_mm && fused_mm > ub {
                fused_mm = 0.5 * (fused_mm + ub);
                fused_sigma_frac = (fused_sigma_frac * 1.25).min(0.80);
            }
        }
    }

    fused_mm = fused_mm.clamp(phys_min_mm, phys_max_mm);
    let width_sigma_pct = (fused_sigma_frac * 100.0).clamp(3.0, 85.0);

    // Ölçek güven skoru (0..1): hem genişlik hem HFOV belirsizliğini yansıtır
    let w_conf = (1.0 / (1.0 + (fused_sigma_frac / 0.18).powi(2))).clamp(0.05, 0.98);
    let h_conf = (1.0 / (1.0 + (hfov_sigma_deg / 12.0).powi(2))).clamp(0.10, 0.98);
    let scale_confidence = (0.6 * w_conf + 0.4 * h_conf).clamp(0.05, 0.98);

    AutoScaleResult {
        width_mm: fused_mm,
        width_sigma_pct,
        hfov_deg,
        hfov_sigma_deg,
        pitch_down_deg,
        roll_deg,
        scale_source,
        n_valid_anchors,
        scale_confidence,
        anchor_estimates,
        optics_adjusted,
        geocalib_used_hfov,
        geocalib_used_pitch,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_autoscale_anchors_fix_tabletop_ball_hallucination() {
        // video1.mp4 senaryosu: gerçek 40 mm (4 cm) top; VLM havadan 20 cm (200 mm) sallıyor,
        // ama sahnedeki A4 kağıdı (21 cm) ile piksel oranı topun 4 cm olduğunu gösteriyor!
        let target = TargetMetricPrior {
            target_bbox_1000: Some([480.0, 500.0, 520.0, 560.0]), // genişlik = 40/1000 * 1000 = 40 px
            body_segment: "ball".to_string(),
            direct_width_cm: 20.0, // 5x yanlış VLM tahmini!
            body_only_width_cm: None,
            includes_mirrors: None,
            width_sigma_pct: 40.0,
            best_anchor_name: Some("A4 paper".to_string()),
            target_to_anchor_ratio: Some(0.19),
        };
        let anchors = vec![VlmAnchor {
            name: "A4 paper".to_string(),
            bbox_1000: Some([200.0, 450.0, 410.0, 700.0]), // genişlik = 210 px -> 21 cm / 210 px = 0.1 cm/px
            measured_axis: "width".to_string(),
            known_dimension_cm: 21.0,
            uncertainty_pct: 4.0,
            depth_relation: DepthRelation::SamePlane,
        }];
        let optics = OpticsPrior {
            lens_distortion: "none".to_string(),
            camera_class: "smartphone".to_string(),
            estimated_hfov_deg: 65.0,
            hfov_sigma_deg: 6.0,
            estimated_camera_height_cm: 12.0,
            estimated_pitch_deg: 60.0,
        };

        let res = resolve_autoscale(&target, &anchors, &optics, false, 1000, 1000, None);
        assert_eq!(res.scale_source, "anchor_fused");
        assert_eq!(res.n_valid_anchors, 1);
        // 200 mm yerine ~40-48 mm bandına çekilmiş olmalı!
        assert!(
            (res.width_mm - 40.0).abs() < 12.0,
            "Çapa füzyonu 200 mm halüsinasyonunu ~40 mm bandına çekmeliydi, bulunan: {:.1} mm",
            res.width_mm
        );
    }

    #[test]
    fn test_autoscale_preserves_aspect_ratio_for_vertical_anchor() {
        // 1920x1080 görüntüde dikey çapa (height) ile yatay hedef (width) oranlanırken en/boy oranı korunmalı
        let target = TargetMetricPrior {
            target_bbox_1000: Some([400.0, 500.0, 500.0, 600.0]), // dx=100 -> 192 px
            body_segment: "ball".to_string(),
            direct_width_cm: 10.0,
            width_sigma_pct: 45.0,
            ..Default::default()
        };
        // Dikey 100 cm kapı/cetvel: dy=500 -> 540 px -> 100/540 cm/px -> hedef = 192 * 100 / 540 = 35.56 cm = 355.6 mm
        let anchors = vec![VlmAnchor {
            name: "meter_stick".to_string(),
            bbox_1000: Some([100.0, 200.0, 120.0, 700.0]),
            measured_axis: "height".to_string(),
            known_dimension_cm: 100.0,
            uncertainty_pct: 3.0,
            depth_relation: DepthRelation::SamePlane,
        }];
        let optics = OpticsPrior {
            estimated_hfov_deg: 65.0,
            ..Default::default()
        };

        let res = resolve_autoscale(&target, &anchors, &optics, false, 1920, 1080, None);
        assert_eq!(res.anchor_estimates.len(), 1);
        assert!(
            (res.anchor_estimates[0].implied_target_mm - 355.56).abs() < 1.0,
            "Aspect ratio korunarak 355.6 mm hesaplanmalıydı, bulunan: {:.2}",
            res.anchor_estimates[0].implied_target_mm
        );
    }

    #[test]
    fn test_autoscale_vehicle_segment_preserves_width_instead_of_flat_2050() {
        // Pickup truck (body=203 cm, mirrors=false) -> 203 + 28 = 231 cm = 2310 mm olmalı (2050'ye ezilmemeli!)
        let pickup = TargetMetricPrior {
            body_segment: "pickup_truck".to_string(),
            direct_width_cm: 203.0,
            includes_mirrors: Some(false),
            width_sigma_pct: 8.0,
            ..Default::default()
        };
        let compact = TargetMetricPrior {
            body_segment: "compact_hatchback".to_string(),
            direct_width_cm: 174.0,
            includes_mirrors: Some(false),
            width_sigma_pct: 8.0,
            ..Default::default()
        };
        let optics = OpticsPrior {
            estimated_hfov_deg: 68.0,
            ..Default::default()
        };

        let r_pickup = resolve_autoscale(&pickup, &[], &optics, true, 1920, 1080, None);
        let r_compact = resolve_autoscale(&compact, &[], &optics, true, 1920, 1080, None);
        assert!(r_pickup.width_mm > 2200.0, "Pickup > 2200 mm olmalı: {}", r_pickup.width_mm);
        assert!(r_compact.width_mm < 2000.0, "Compact < 2000 mm olmalı: {}", r_compact.width_mm);
        assert!(r_pickup.width_mm - r_compact.width_mm > 250.0);
    }

    #[test]
    fn test_optics_wide_cctv_barrel_correction() {
        // Geniş açılı varil bozulmalı CCTV kamerada VLM 72° atarsa optik tutarlılık ~90+° bandına çekmeli
        let optics = OpticsPrior {
            lens_distortion: "mild_barrel".to_string(),
            camera_class: "wide_cctv".to_string(),
            estimated_hfov_deg: 72.0,
            hfov_sigma_deg: 10.0,
            estimated_camera_height_cm: 300.0,
            estimated_pitch_deg: 18.0,
        };
        let (hfov, _sig, adj) = resolve_optics_hfov(&optics, None);
        assert!(adj);
        assert!(hfov > 85.0 && hfov < 105.0, "Wide CCTV optik düzeltmesi 85-105° arası olmalı: {:.1}", hfov);
    }
}
