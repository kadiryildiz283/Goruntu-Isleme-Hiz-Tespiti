// Girdi: Görüntü boyutları (width, height), HFOV (derece), piksel koordinatları (u, v, w_px), gerçek nesne çapı (mm)
// Çıktı: Kamera koordinat sisteminde 3B konum (Point3D: X, Y, Z mm) ve Öklid mesafesi

pub mod autoscale;
pub mod geocalib;
pub mod ground_plane;
pub mod sgpe;

#[allow(unused_imports)]
pub use autoscale::{
    resolve_autoscale, resolve_autoscale_with_geocalib, AnchorImpliedScale, AutoScaleResult, DepthRelation, OpticsPrior,
    TargetMetricPrior, VlmAnchor,
};
#[allow(unused_imports)]
pub use geocalib::{calibrate_image_with_geocalib, calibrate_images_with_geocalib, GeoCalibResult};
pub use ground_plane::GroundPlane;
#[allow(unused_imports)]
pub use sgpe::{
    calibrate_video_ground_plane, infer_sgpe_v1, infer_sgpe_v2, load_sgpe_v1_model, load_sgpe_v2_model, SgpeCalibration,
    SGPE_V1_FEATURE_NAMES, SGPE_V2_FEATURE_NAMES,
};

use std::error::Error;

// 3B Öklid uzayında nokta (Kamera koordinat sistemi: X sağa, Y aşağı, Z derinlik/ileri - birim mm)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point3D {
    pub x: f64, // mm (yatay eksen)
    pub y: f64, // mm (dikey eksen)
    pub z: f64, // mm (kameraya olan derinlik/mesafe)
}

impl Point3D {
    // İki 3B nokta arasındaki Öklid mesafesini hesaplar (mm)
    pub fn distance_to(&self, other: &Point3D) -> f64 {
        ((self.x - other.x).powi(2) + (self.y - other.y).powi(2) + (self.z - other.z).powi(2)).sqrt()
    }
}

// İğne deliği (Pinhole) kamera modeli iç parametreleri
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PinholeCamera {
    pub width: u32,
    pub height: u32,
    pub hfov_deg: f64,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
}

impl PinholeCamera {
    // HFOV ve çözünürlükten Pinhole kamera modeli parametrelerini türetir
    pub fn from_hfov(width: u32, height: u32, hfov_deg: f64) -> Result<Self, Box<dyn Error>> {
        if width == 0 || height == 0 {
            return Err("Görüntü genişliği ve yüksekliği sıfırdan büyük olmalıdır".into());
        }
        if hfov_deg <= 0.0 || hfov_deg >= 180.0 || !hfov_deg.is_finite() {
            return Err("HFOV 0 ile 180 derece arasında sonlu bir sayı olmalıdır".into());
        }

        let hfov_rad = hfov_deg.to_radians();
        let fx = (width as f64 / 2.0) / (hfov_rad / 2.0).tan();
        let fy = fx; // Kare piksel varsayımı
        let cx = width as f64 / 2.0;
        let cy = height as f64 / 2.0;

        Ok(Self {
            width,
            height,
            hfov_deg,
            fx,
            fy,
            cx,
            cy,
        })
    }

    // Ölçülmüş iç parametrelerden (fx, fy, cx, cy) Pinhole kamera modeli kurar; HFOV fx'ten türetilir
    pub fn from_intrinsics(width: u32, height: u32, fx: f64, fy: f64, cx: f64, cy: f64) -> Result<Self, Box<dyn Error>> {
        if width == 0 || height == 0 {
            return Err("Görüntü genişliği ve yüksekliği sıfırdan büyük olmalıdır".into());
        }
        if !(fx > 0.0 && fy > 0.0 && fx.is_finite() && fy.is_finite() && cx.is_finite() && cy.is_finite()) {
            return Err("fx ve fy sıfırdan büyük, cx ve cy sonlu olmalıdır".into());
        }
        let hfov_deg = 2.0 * ((width as f64 / 2.0) / fx).atan().to_degrees();
        Ok(Self { width, height, hfov_deg, fx, fy, cx, cy })
    }

    // Pinhole ters izdüşümü ile 2B piksel kutusundan 3B koordinatları (X, Y, Z mm) hesaplar
    #[allow(dead_code)]
    // Kural 2.1 gereği w_px <= 0 durumunda derinlik tanımsızdır (Fail-Closed).
    pub fn pixel_to_camera_point(
        &self,
        u: f64,
        v: f64,
        w_px: f64,
        real_diameter_mm: f64,
    ) -> Result<Point3D, Box<dyn Error>> {
        if w_px <= 0.0 || !w_px.is_finite() {
            return Err("Kutu genişliği (w_px) sıfırdan büyük ve sonlu olmalıdır (Tanımsız Derinlik)".into());
        }
        if real_diameter_mm <= 0.0 || !real_diameter_mm.is_finite() {
            return Err("Gerçek nesne boyutu sıfırdan büyük ve sonlu olmalıdır".into());
        }

        // Pinhole derinlik formülü: Z = (fx * W_real) / w_px
        let z = (self.fx * real_diameter_mm) / w_px;

        // Ters perspektif izdüşümü: X = (u - cx) * Z / fx, Y = (v - cy) * Z / fy
        let x = (u - self.cx) * z / self.fx;
        let y = (v - self.cy) * z / self.fy;

        Ok(Point3D { x, y, z })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pinhole_camera_creation() {
        let cam = PinholeCamera::from_hfov(640, 480, 60.0).expect("Kamera oluşturulamadı");
        assert_eq!(cam.cx, 320.0);
        assert_eq!(cam.cy, 240.0);
        // tan(30 deg) = 1 / sqrt(3) ~= 0.57735 -> fx = 320 / 0.57735 ~= 554.25
        assert!((cam.fx - 554.256).abs() < 0.01);
    }

    #[test]
    fn test_fail_closed_zero_width() {
        let cam = PinholeCamera::from_hfov(640, 480, 60.0).unwrap();
        // w_px <= 0 olamaz
        assert!(cam.pixel_to_camera_point(320.0, 240.0, 0.0, 40.0).is_err());
        assert!(cam.pixel_to_camera_point(320.0, 240.0, -10.0, 40.0).is_err());
    }

    #[test]
    fn test_pinhole_optical_center() {
        let cam = PinholeCamera::from_hfov(640, 480, 60.0).unwrap();
        // Optik merkezde (u=cx, v=cy) X=0, Y=0 olmalıdır
        let pt = cam.pixel_to_camera_point(320.0, 240.0, 50.0, 40.0).unwrap();
        assert_eq!(pt.x, 0.0);
        assert_eq!(pt.y, 0.0);
        // Z = (fx * 40) / 50
        assert!((pt.z - (cam.fx * 40.0 / 50.0)).abs() < 1e-6);
    }

    #[test]
    fn test_z_squared_error_propagation() {
        // Kural 2.1: Derinlik hatası mesafenin karesiyle orantılı yayılır
        let cam = PinholeCamera::from_hfov(640, 480, 60.0).unwrap();
        let w1 = 100.0; // Yakın nesne
        let w2 = 50.0;  // Uzak nesne (2 kat mesafe)

        let pt1 = cam.pixel_to_camera_point(320.0, 240.0, w1, 40.0).unwrap();
        let pt2 = cam.pixel_to_camera_point(320.0, 240.0, w2, 40.0).unwrap();

        // 1 piksellik kutu titremesi (w - 1.0)
        let pt1_err = cam.pixel_to_camera_point(320.0, 240.0, w1 - 1.0, 40.0).unwrap();
        let pt2_err = cam.pixel_to_camera_point(320.0, 240.0, w2 - 1.0, 40.0).unwrap();

        let delta_z1 = pt1_err.z - pt1.z;
        let delta_z2 = pt2_err.z - pt2.z;

        // Mesafe 2 katına çıktığında delta_z yaklaşık 4 katına çıkmalıdır (Z^2 ilişkisi)
        let ratio = delta_z2 / delta_z1;
        assert!((ratio - 4.0).abs() < 0.2, "Karesel hata yayılım oranı ~4 olmalıdır, bulunan: {}", ratio);
    }
}
