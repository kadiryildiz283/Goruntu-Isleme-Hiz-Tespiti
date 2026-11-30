// Girdi: PinholeCamera, isteğe bağlı GroundPlane, YOLO kutusu [x, y, w, h], CPE temas kestirimi (u, v, σu, σv),
//        gerçek top çapı (mm), kutu genişliği gürültüsü σ_w (px)
//   Örnek: bbox=[172,34,80,89], contact=(212, 123, σv=26.7), D=85 mm
// Çıktı: DualDepthResult — top MERKEZİ derinliği için Z_pinhole ± σ, Z_ground ± σ, χ² tutarlılık testi,
//        zeminde mi bayrağı ve ters-varyans füzyon derinliği ± σ

use crate::cpe::CpeEstimate;
use crate::geometry::{GroundPlane, PinholeCamera};
use std::error::Error;

// χ² eşiği (1 serbestlik derecesi, ~%99.7 güven = 3σ)
pub const DEFAULT_CHI2_THRESHOLD: f64 = 9.0;

// Standart ön/arka araç en-boy oranı (W/H ≈ 2.06m / 1.42m ≈ 1.45) ve maksimum yan/ön oranı (L/W ≈ 2.35)
const VEHICLE_FRONTAL_ASPECT_RATIO: f64 = 1.45;
const VEHICLE_MAX_YAW_WIDTH_SCALE: f64 = 2.35;

// Yatay/dikey kutu oranından (bw/bh) aracın bakış açısına (yaw) göre görünür genişliğini hesaplar.
// Ön/arka görünümde (bw/bh <= 1.45) doğrudan D kullanılır; yan/çapraz açıda araç yüksekliği sabit
// kalıp yatay kutu araç boyuna uzadığından D, en fazla 2.35 katına kadar ölçeklenir.
// Küresel/küçük nesnelerde (D < 500 mm) veya açık uzunluk önselinde (D >= 3000 mm) değiştirilmez.
pub fn effective_vehicle_width_mm(real_diameter_mm: f64, w_eff_px: f64, h_px: f64) -> f64 {
    if !(500.0..3000.0).contains(&real_diameter_mm) || h_px <= 1.0 || w_eff_px <= 1.0 {
        return real_diameter_mm;
    }
    let ar = w_eff_px / h_px;
    let yaw_scale = (ar / VEHICLE_FRONTAL_ASPECT_RATIO).clamp(1.0, VEHICLE_MAX_YAW_WIDTH_SCALE);
    real_diameter_mm * yaw_scale
}

// Çift derinlik çapraz doğrulama sonucu (tüm derinlikler top MERKEZİNE aittir)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DualDepthResult {
    // Boyut tabanlı Pinhole derinliği; kutu kenarda kırpılmışsa geçersizdir (None)
    pub z_pinhole: Option<f64>,
    pub sigma_pinhole: f64,
    // Temas noktasından zemine ışın atılarak bulunan derinlik (merkeze taşınmış); zemin yoksa None
    pub z_ground: Option<f64>,
    pub sigma_ground: f64,
    // Normalize tutarsızlık: (Zp - Zg)^2 / (σp^2 + σg^2); iki ölçüm de yoksa None
    pub chi2: Option<f64>,
    // Bilgi amaçlı bağıl fark (%); karar χ² ile verilir
    pub relative_discrepancy_pct: f64,
    // Zemin ışını ile Pinhole tutarlı mı (χ² ≤ eşik)
    pub is_on_ground: bool,
    // Füzyon derinliği ve belirsizliği; hiçbir geçerli ölçüm yoksa None
    pub fused_z: Option<f64>,
    pub sigma_fused: f64,
}

// Çift Derinlik Doğrulayıcısı: Pinhole ve zemin ışını derinliklerini belirsizlikleriyle birleştirir
pub struct DualDepthVerifier {
    // Tutarlılık için χ² eşiği
    pub chi2_threshold: f64,
    // Kutu genişliği ölçüm gürültüsü (px); Pinhole belirsizliği σ_Z = Z² σ_w / (f D)
    pub sigma_w_px: f64,
    // Hedefin fiziksel şekil/eliptiklik, bakış açısı ve arka plan kenar kontrastı kaynaklı
    // ölçekten bağımsız bağıl genişlik toleransı (örn. 0.045 = %4.5 -> 3σ = %13.5)
    pub rel_shape_sigma: f64,
}

impl Default for DualDepthVerifier {
    // Varsayılan: 3σ eşiği, 1 px kutu genişliği gürültüsü ve %4.5 ölçekten bağımsız şekil toleransı
    fn default() -> Self {
        Self {
            chi2_threshold: DEFAULT_CHI2_THRESHOLD,
            sigma_w_px: 1.0,
            rel_shape_sigma: 0.045,
        }
    }
}

impl DualDepthVerifier {
    // Pinhole ve zemin derinliklerini hesaplar, χ² ile doğrular ve ters-varyans ile birleştirir
    //
    // Args: camera, ground (None ise zemin yolu kapalı), bbox, contact (CPE), real_diameter_mm, clipped
    // Returns: DualDepthResult
    // Raises: kutu boyutu sıfırsa veya top çapı geçersizse hata
    pub fn verify(
        &self,
        camera: &PinholeCamera,
        ground: Option<&GroundPlane>,
        bbox: [u32; 4],
        contact: &CpeEstimate,
        real_diameter_mm: f64,
        clipped: bool,
    ) -> Result<DualDepthResult, Box<dyn Error>> {
        let [_, _, w, h] = bbox;
        if w == 0 || h == 0 {
            return Err("Sınırlayıcı kutu boyutları sıfırdan büyük olmalıdır".into());
        }
        if !(real_diameter_mm > 0.0 && real_diameter_mm.is_finite()) {
            return Err("Top çapı sıfırdan büyük ve sonlu olmalıdır".into());
        }

        // 1. Pinhole: Z = f D / w_eff ; σ_Z = Z² σ_w / (f D). Kırpılmış kutuda genişlik çapı yansıtmaz.
        // Araçlarda (D >= 500mm) 640x640 YOLO letterbox alıcı alan (receptive field) kenar payı (~2.8 px @ 1080p)
        // uzak mesafede (Z > 30m) derinlik sıkışmasını önlemek için düşülür.
        let (z_pinhole, sigma_pinhole) = if clipped {
            (None, f64::INFINITY)
        } else {
            let w_f = w as f64;
            let w_eff = if real_diameter_mm >= 500.0 {
                let pad_px = 2.8 * (camera.width as f64 / 1920.0);
                (w_f - pad_px).max(w_f * 0.82)
            } else {
                w_f
            };
            let z = camera.fx * real_diameter_mm / w_eff;
            (Some(z), z * z * self.sigma_w_px / (camera.fx * real_diameter_mm))
        };

        // 2. Zemin ışını: temas noktası -> zemin; merkez temas noktasının R kadar üstündedir:
        //    n = (0, cos p, sin p) zemine doğru normal  =>  Z_merkez = Z_temas - R sin p
        //    NOT: Kutu alt kenardan kırpılmışsa (y + h >= H - margin), gerçek zemin temas noktası
        //    görüntünün altındadır; alt çerçeveye sabitlenmiş sahte v = H ışını durağan derinlik üretir -> reddet.
        let bottom_clipped = (bbox[1] + bbox[3]) >= camera.height.saturating_sub(crate::cpe::features::CLIP_MARGIN_PX);
        let (z_ground, sigma_ground) = match (ground, bottom_clipped) {
            (None, _) | (_, true) => (None, f64::INFINITY),
            (Some(gp), false) => match gp.ray_cast(camera, contact.u, contact.v) {
                Err(_) => (None, f64::INFINITY),
                Ok(pt) => {
                    let r = real_diameter_mm / 2.0;
                    let z_center = pt.z - r * gp.pitch_deg.to_radians().sin();
                    // σ aktarımı: Z_temas'ın v ve u'ya göre sayısal türevi (Jacobian) ile
                    let eps = 0.5;
                    let dz_dv = match (gp.ray_cast(camera, contact.u, contact.v - eps), gp.ray_cast(camera, contact.u, contact.v + eps)) {
                        (Ok(a), Ok(b)) => (b.z - a.z) / (2.0 * eps),
                        _ => f64::INFINITY,
                    };
                    let sigma = (dz_dv * contact.sigma_v).abs();
                    if z_center > 0.0 && sigma.is_finite() {
                        (Some(z_center), sigma)
                    } else {
                        (None, f64::INFINITY)
                    }
                }
            },
        };

        // 3. χ² tutarlılık testi ve füzyon
        // Ufuk çizgisine (horizon) çok yakın ışınlarda Z_ground ve σ_ground sonsuza ıraksar;
        // σ_ground devasa olduğunda χ² paydası büyüyüp sahte tutarlılık (χ² ≈ 0) üretmemelidir.
        let (chi2, rel_pct, is_on_ground) = match (z_pinhole, z_ground) {
            (Some(zp), Some(zg)) => {
                // Zemin ışını geometrik olarak keskinse (σ_g / Z_g < %5; dik veya yakın bakış),
                // fiziksel şekil/eliptiklik belirsizliği Pinhole test alt sınırını belirler.
                // Ufuk çizgisine yakın sığ açılarda (σ_g / Z_g >= %5) payda şişirilmez.
                let ground_sharpness = 1.0 - (sigma_ground / (zg * 0.05)).clamp(0.0, 1.0);
                let sigma_pin_test = sigma_pinhole.max(zp * self.rel_shape_sigma.max(0.0) * ground_sharpness);
                let c = (zp - zg).powi(2) / (sigma_pin_test.powi(2) + sigma_ground.powi(2));
                let pct = (zp - zg).abs() / zp.max(zg) * 100.0;
                let horizon_degenerate = sigma_ground > zg * 0.5 || zg > 150_000.0 || pct > 50.0;
                (Some(c), pct, c <= self.chi2_threshold && !horizon_degenerate)
            }
            _ => (None, 0.0, false),
        };

        let (fused_z, sigma_fused) = match (z_pinhole, z_ground) {
            (Some(zp), Some(zg)) if is_on_ground => {
                let wp = 1.0 / sigma_pinhole.powi(2);
                let wg = 1.0 / sigma_ground.powi(2);
                (Some((wp * zp + wg * zg) / (wp + wg)), (1.0 / (wp + wg)).sqrt())
            }
            // Zemin tutarsızsa (havada/hatalı temas/gölge sıçraması) Pinhole kullanılır
            (Some(zp), _) => (Some(zp), sigma_pinhole),
            // Kutu kırpılmışsa yalnızca zemin yolu geçerlidir
            (None, Some(zg)) => (Some(zg), sigma_ground),
            (None, None) => (None, f64::INFINITY),
        };

        Ok(DualDepthResult {
            z_pinhole,
            sigma_pinhole,
            z_ground,
            sigma_ground,
            chi2,
            relative_discrepancy_pct: rel_pct,
            is_on_ground,
            fused_z,
            sigma_fused,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpe::CpeSource;

    // Test kamerası: 1000x1000, f=1000, merkez (500,500)
    fn cam() -> PinholeCamera {
        PinholeCamera::from_intrinsics(1000, 1000, 1000.0, 1000.0, 500.0, 500.0).unwrap()
    }

    // Verilen temas pikseli ve σv ile CPE kestirimi üretir
    fn contact(u: f64, v: f64, sigma_v: f64) -> CpeEstimate {
        CpeEstimate { u, v, sigma_u: 1.0, sigma_v, source: CpeSource::Learned }
    }

    // pitch=0, h_cam=48: Z=800 mm'deki 80 mm top. Merkez y=8, temas y=48 -> v=560. İki yol 800 mm vermeli.
    #[test]
    fn test_dual_depth_consistent_geometry() {
        let gp = GroundPlane::new(48.0, 0.0).unwrap();
        let bbox = [450, 460, 100, 100];
        let r = DualDepthVerifier::default().verify(&cam(), Some(&gp), bbox, &contact(500.0, 560.0, 1.0), 80.0, false).unwrap();
        assert!((r.z_pinhole.unwrap() - 800.0).abs() < 1e-6);
        assert!((r.z_ground.unwrap() - 800.0).abs() < 1e-6);
        assert!(r.chi2.unwrap() < 1e-9);
        assert!(r.is_on_ground);
        assert!((r.fused_z.unwrap() - 800.0).abs() < 1e-6);
        // Füzyon belirsizliği tek tek ölçümlerden küçük olmalı
        assert!(r.sigma_fused < r.sigma_pinhole && r.sigma_fused < r.sigma_ground);
    }

    // Temas noktası çok yukarıda (havada top): zemin derinliği tutarsız -> χ² büyük, Pinhole kullanılır
    #[test]
    fn test_dual_depth_airborne_rejected() {
        let gp = GroundPlane::new(48.0, 0.0).unwrap();
        let r = DualDepthVerifier::default().verify(&cam(), Some(&gp), [450, 420, 100, 100], &contact(500.0, 520.0, 1.0), 80.0, false).unwrap();
        assert!((r.z_ground.unwrap() - 2400.0).abs() < 1e-6);
        assert!(!r.is_on_ground);
        assert_eq!(r.fused_z, r.z_pinhole);
    }

    // Pitch>0 iken merkez derinliği Z_temas - R sin(p) olmalı (merkez/temas karışıklığı önlenir)
    #[test]
    fn test_ground_depth_is_center_depth() {
        let gp = GroundPlane::new(500.0, 30.0).unwrap();
        let c = contact(500.0, 700.0, 1.0);
        let pt = gp.ray_cast(&cam(), c.u, c.v).unwrap();
        let r = DualDepthVerifier::default().verify(&cam(), Some(&gp), [450, 600, 100, 100], &c, 80.0, false).unwrap();
        assert!((r.z_ground.unwrap() - (pt.z - 40.0 * 0.5)).abs() < 1e-9);
    }

    // Kırpılmış kutu: Pinhole geçersiz, zemin varsa yalnız zemin; zemin yoksa füzyon yok (uydurma yok)
    #[test]
    fn test_clipped_box_uses_ground_only() {
        let gp = GroundPlane::new(48.0, 0.0).unwrap();
        let c = contact(500.0, 560.0, 1.0);
        let with_ground = DualDepthVerifier::default().verify(&cam(), Some(&gp), [0, 460, 60, 100], &c, 80.0, true).unwrap();
        assert!(with_ground.z_pinhole.is_none());
        assert_eq!(with_ground.fused_z, with_ground.z_ground);
        let no_ground = DualDepthVerifier::default().verify(&cam(), None, [0, 460, 60, 100], &c, 80.0, true).unwrap();
        assert!(no_ground.fused_z.is_none());
        assert!(no_ground.sigma_fused.is_infinite());
    }

    // Alt kenardan kırpılmış kutu: gerçek zemin temas noktası çerçeve dışındadır -> sahte Z_ground reddedilmeli
    #[test]
    fn test_bottom_clipped_box_rejects_fake_ground_depth() {
        let gp = GroundPlane::new(7500.0, 28.0).unwrap();
        let c = contact(500.0, 999.0, 2.0);
        let r = DualDepthVerifier::default()
            .verify(&cam(), Some(&gp), [400, 820, 200, 180], &c, 2050.0, true)
            .unwrap();
        assert!(r.z_ground.is_none(), "Alt kenardan kırpılmış kutuda Z_ground üretilmemeli");
        assert!(r.fused_z.is_none(), "Hem yan/alt kırpılmış hem alt temas yokken ölçüm üretilmemeli");
    }

    // Pinhole belirsizliği Z² ile büyümeli (kural 2.1): Z iki katına çıkınca σ dört katına çıkar
    #[test]
    fn test_pinhole_sigma_scales_with_z_squared() {
        let v = DualDepthVerifier::default();
        let c = contact(500.0, 560.0, 1.0);
        let near = v.verify(&cam(), None, [450, 450, 100, 100], &c, 80.0, false).unwrap();
        let far = v.verify(&cam(), None, [475, 475, 50, 50], &c, 80.0, false).unwrap();
        assert!((far.sigma_pinhole / near.sigma_pinhole - 4.0).abs() < 1e-9);
    }

    // Doğal arka plan / hafif şekil daralmasında (%4 kutu farkı) üstten bakışta zemin kilidi korunmalı,
    // ancak ciddi sapmada (%30 havada/uyumsuz) yine reddedilmelidir
    #[test]
    fn test_scale_invariant_shape_tolerance_preserves_ground_lock() {
        let gp = GroundPlane::new(691.0, 89.0).unwrap();
        let c = contact(500.0, 500.0, 2.0);
        // Gerçek merkez derinliği ~657.8 mm iken kutu genişliği %4 dar ölçülürse (Z_pin ≈ 685 mm)
        let small_jitter = DualDepthVerifier::default()
            .verify(&cam(), Some(&gp), [450, 450, 97, 97], &c, 66.5, false)
            .unwrap();
        assert!(small_jitter.is_on_ground, "küçük %4 şekil sapması zeminde kalmalı: chi2={:?}", small_jitter.chi2);
        // %35 kutu sapması (Z_pin ≈ 950 mm vs Z_gnd ≈ 658 mm): kesinlikle reddedilmeli
        let big_mismatch = DualDepthVerifier::default()
            .verify(&cam(), Some(&gp), [465, 465, 70, 70], &c, 66.5, false)
            .unwrap();
        assert!(!big_mismatch.is_on_ground, "büyük %35 sapma reddedilmeli: chi2={:?}", big_mismatch.chi2);
    }

    // Yaw açısına duyarlı görünür genişlik: küçük toplara ve uzunluk oracle'ına dokunmaz, yan araçta ölçekler
    #[test]
    fn test_effective_vehicle_width_yaw_scaling() {
        // Küçük top (D < 500 mm) asla değişmemeli
        assert!((effective_vehicle_width_mm(80.0, 260.0, 100.0) - 80.0).abs() < 1e-9);
        // Ön/arka araç (ar = 1.30 <= 1.45) sabit kalmalı
        assert!((effective_vehicle_width_mm(2060.0, 130.0, 100.0) - 2060.0).abs() < 1e-9);
        // Yan geçen araç (ar = 2.61) orantılı olarak artmalı (2.61 / 1.45 = 1.80)
        let side = effective_vehicle_width_mm(2060.0, 261.0, 100.0);
        assert!((side - 2060.0 * 1.80).abs() < 1e-6);
        // Çok geniş oranlarda 2.35 tavanında sınırlanmalı
        let capped = effective_vehicle_width_mm(2060.0, 500.0, 100.0);
        assert!((capped - 2060.0 * VEHICLE_MAX_YAW_WIDTH_SCALE).abs() < 1e-6);
        // Açık uzunluk oracle'ı (D >= 3000 mm) iki kez ölçeklenmemeli
        assert!((effective_vehicle_width_mm(5890.0, 260.0, 100.0) - 5890.0).abs() < 1e-9);
    }
}
