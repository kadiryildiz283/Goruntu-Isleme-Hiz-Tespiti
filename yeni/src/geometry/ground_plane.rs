// Girdi: PinholeCamera, kamera yüksekliği (h_cam mm), eğim açısı (pitch_deg), piksel koordinatları (u, v)
// Çıktı: Zemin koordinatları (Point3D: X, Y, Z mm ve Zemin düzlem mesafesi)

use super::{PinholeCamera, Point3D};
use std::error::Error;

/// Zemin düzlemini (Ground Plane) ve kamera-zemin bağıntısını temsil eden yapı.
///
/// Koordinat Sistemi (Kamera Referanslı):
/// - X ekseni: Sağa doğru pozitif (mm)
/// - Y ekseni: Aşağı doğru pozitif (mm)
/// - Z ekseni: Optik eksen boyunca ileri doğru pozitif (mm)
///
/// Zemin Düzlemi Denklemi:
/// n · P = h_cam
/// Burada n normal vektörü, h_cam ise kameranın optik merkezinin zemine olan dik yüksekliğidir.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundPlane {
    /// Kameranın optik merkezinin zeminden dik yüksekliği (mm)
    pub h_cam_mm: f64,
    /// Kameranın aşağı doğru eğim açısı (pitch, derece; 0 = ufka paralel, > 0 = aşağı bakıyor)
    pub pitch_deg: f64,
}

impl GroundPlane {
    /// Yeni bir Zemin Düzlemi oluşturur.
    ///
    /// # Argümanlar
    /// * `h_cam_mm` - Kameranın zeminden yüksekliği (mm cinsinden, > 0 olmalıdır)
    /// * `pitch_deg` - Kameranın aşağı eğim açısı (derece cinsinden, -89.0 ile +89.0 arasında)
    pub fn new(h_cam_mm: f64, pitch_deg: f64) -> Result<Self, Box<dyn Error>> {
        if h_cam_mm <= 0.0 || !h_cam_mm.is_finite() {
            return Err("Kamera zemin yüksekliği (h_cam_mm) sıfırdan büyük ve sonlu bir değer olmalıdır (Fail-Closed)".into());
        }
        if pitch_deg <= -90.0 || pitch_deg >= 90.0 || !pitch_deg.is_finite() {
            return Err("Kamera eğim açısı (pitch_deg) -90 ile +90 derece arasında sonlu olmalıdır".into());
        }

        Ok(Self {
            h_cam_mm,
            pitch_deg,
        })
    }

    /// Zeminde durduğu bilinen bir referans toptan kamera yüksekliğini (h_cam) otomatik türetir.
    ///
    /// # Argümanlar
    /// * `camera` - Pinhole kamera modeli
    /// * `ball_v` - Topun merkez dikey piksel konumu
    /// * `ball_w_px` - Topun görüntüdeki piksel genişliği
    /// * `ball_real_diameter_mm` - Topun gerçek fiziksel çapı (mm)
    /// * `pitch_deg` - Kameranın eğim açısı (derece, bilinmiyorsa 0.0)
    #[allow(dead_code)]
    pub fn from_reference_ball(
        camera: &PinholeCamera,
        ball_v: f64,
        ball_w_px: f64,
        ball_real_diameter_mm: f64,
        pitch_deg: f64,
    ) -> Result<Self, Box<dyn Error>> {
        if ball_w_px <= 0.0 || !ball_w_px.is_finite() {
            return Err("Top piksel genişliği sıfırdan büyük ve sonlu olmalıdır".into());
        }
        if ball_real_diameter_mm <= 0.0 || !ball_real_diameter_mm.is_finite() {
            return Err("Top gerçek çapı sıfırdan büyük ve sonlu olmalıdır".into());
        }

        // Pinhole derinliği: Z = fx * W / w_px
        let z = (camera.fx * ball_real_diameter_mm) / ball_w_px;

        // Top merkezinin kameraya göre dikey konumu Y_center (mm)
        let y_center = (ball_v - camera.cy) * z / camera.fy;

        // Topun yarıçapı R (mm)
        let radius = ball_real_diameter_mm / 2.0;

        // Top zeminde durduğu için en alt temas noktasının dikey konumu:
        let y_bottom = y_center + radius;

        // Eğim açısı dikkate alınarak h_cam türetimi:
        // pitch = 0 durumunda h_cam doğrudan y_bottom'a eşittir.
        let pitch_rad = pitch_deg.to_radians();
        let h_cam = y_bottom * pitch_rad.cos() + z * pitch_rad.sin();

        Self::new(h_cam, pitch_deg)
    }

    /// Verilen bir piksel koordinatından (u, v) zemine doğru ışın fırlatarak (Ray-Casting)
    /// zemin üzerindeki 3B kesişim noktasını (X, Y, Z mm) hesaplar.
    ///
    /// # Kural 2.1 & 2.3 Değişmezi (Fail-Closed):
    /// Işın ufuk çizgisine paralel veya ufkun üzerindeyse (gökyüzüne bakıyorsa),
    /// zeminle kesişim imkansızdır; sessizce değer atanamaz, explicit hata fırlatılır.
    pub fn ray_cast(&self, camera: &PinholeCamera, u: f64, v: f64) -> Result<Point3D, Box<dyn Error>> {
        if !u.is_finite() || !v.is_finite() {
            return Err("Piksel koordinatları (u, v) sonlu olmalıdır".into());
        }

        let pitch_rad = self.pitch_deg.to_radians();
        let cos_pitch = pitch_rad.cos();
        let sin_pitch = pitch_rad.sin();

        // Işının optik eksene göre doğrultusu:
        // Payda: D = (v - cy) * cos(theta) + fy * sin(theta)
        let denom = (v - camera.cy) * cos_pitch + camera.fy * sin_pitch;

        // Denom <= 0 durumu: Işın ufuk çizgisinde veya yukarısında (zeminle kesişmez)
        if denom <= 1e-6 {
            return Err(format!(
                "Işın ufuk çizgisinde veya yukarısında; zemin düzlemiyle kesişmiyor (v={:.1}, cy={:.1}, D={:.4})",
                v, camera.cy, denom
            ).into());
        }

        // Z derinliği: Z_ground = (fy * h_cam) / D
        let z = (camera.fy * self.h_cam_mm) / denom;

        if z <= 0.0 || !z.is_finite() {
            return Err("Hesaplanan zemin derinliği geçersiz veya sonsuzdur (Fail-Closed)".into());
        }

        // 3B kamera koordinatları
        let x = (u - camera.cx) * z / camera.fx;
        let y = (v - camera.cy) * z / camera.fy;

        Ok(Point3D { x, y, z })
    }

    /// Zemin düzlemi üzerindeki 2B dünya koordinatlarını (X_ground, Z_ground mm) döner.
    ///
    /// Kamera eğim açısını (pitch) düzelterek doğrudan zemin yüzeyindeki mesafeyi verir.
    #[allow(dead_code)]
    pub fn pixel_to_ground_plane_coords(
        &self,
        camera: &PinholeCamera,
        u: f64,
        v: f64,
    ) -> Result<(f64, f64), Box<dyn Error>> {
        let pt = self.ray_cast(camera, u, v)?;
        let pitch_rad = self.pitch_deg.to_radians();

        // Eğim dönüşümü:
        // Z_ground = Z * cos(theta) - Y * sin(theta)
        let x_ground = pt.x;
        let z_ground = pt.z * pitch_rad.cos() - pt.y * pitch_rad.sin();

        Ok((x_ground, z_ground))
    }

    /// Kuş Bakışı (BEV / IPM) zemin koordinatını (X_ground, Z_ground mm) kamera pikseline (u, v) dönüştürür.
    ///
    /// Matematiksel Formülasyon (Pinhole + Düzlemsel Homografi Dönüşümü):
    /// X_c = X_g
    /// Y_c = h_cam * cos(theta) - Z_g * sin(theta)
    /// Z_c = h_cam * sin(theta) + Z_g * cos(theta)
    ///
    /// Kamera Pikseli:
    /// u = cx + fx * (X_c / Z_c)
    /// v = cy + fy * (Y_c / Z_c)
    #[allow(dead_code)]
    pub fn ground_to_pixel(&self, camera: &PinholeCamera, x_g: f64, z_g: f64) -> Option<(f64, f64)> {
        let pitch_rad = self.pitch_deg.to_radians();
        let cos_p = pitch_rad.cos();
        let sin_p = pitch_rad.sin();

        let z_c = self.h_cam_mm * sin_p + z_g * cos_p;
        if z_c <= 1.0 {
            return None; // Kamera optik düzleminin arkasında veya ufukta
        }

        let x_c = x_g;
        let y_c = self.h_cam_mm * cos_p - z_g * sin_p;

        let u = camera.cx + camera.fx * (x_c / z_c);
        let v = camera.cy + camera.fy * (y_c / z_c);

        if u >= 0.0 && u < camera.width as f64 && v >= 0.0 && v < camera.height as f64 {
            Some((u, v))
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ground_plane_horizontal_raycast() {
        // Yatay kamera (pitch = 0), h_cam = 50.0 mm
        let cam = PinholeCamera::from_hfov(640, 480, 60.0).unwrap();
        let gp = GroundPlane::new(50.0, 0.0).unwrap();

        // v = cy + 100 (ufkun 100 piksel altı)
        let v = cam.cy + 100.0;
        let pt = gp.ray_cast(&cam, cam.cx, v).expect("Işın kesişimi başarısız");

        // Teorik derinlik: Z = fy * h_cam / (v - cy) = cam.fy * 50 / 100 = cam.fy * 0.5
        let expected_z = cam.fy * 0.5;
        assert!((pt.z - expected_z).abs() < 1e-4);
        assert_eq!(pt.x, 0.0); // cx üzerinde X=0 olmalı
        assert!((pt.y - 50.0).abs() < 1e-4); // Y doğrudan h_cam olmalı
    }

    #[test]
    fn test_ground_plane_fail_closed_horizon() {
        let cam = PinholeCamera::from_hfov(640, 480, 60.0).unwrap();
        let gp = GroundPlane::new(50.0, 0.0).unwrap();

        // v <= cy durumunda zemin kesişimi olamaz (ufuk veya gökyüzü)
        assert!(gp.ray_cast(&cam, cam.cx, cam.cy).is_err());
        assert!(gp.ray_cast(&cam, cam.cx, cam.cy - 10.0).is_err());
    }

    #[test]
    fn test_from_reference_ball() {
        // Referans top testi: fx = 1000, top w = 100 px, W = 80 mm -> Z = 800 mm
        // cy = 500, ball_v = 510 -> Y_center = 10 * 800 / 1000 = 8 mm
        // R = 40 mm -> Y_bottom = 8 + 40 = 48 mm -> h_cam = 48 mm
        let cam = PinholeCamera {
            width: 1000,
            height: 1000,
            hfov_deg: 53.13,
            fx: 1000.0,
            fy: 1000.0,
            cx: 500.0,
            cy: 500.0,
        };

        let gp = GroundPlane::from_reference_ball(&cam, 510.0, 100.0, 80.0, 0.0).unwrap();
        assert!((gp.h_cam_mm - 48.0).abs() < 1e-4);

        // Şimdi bu h_cam ile topun alt temas noktası (v=510 + 40/80*100 ? hayır, raycast) test edelim
        // Taban noktası v_bottom: Y_bottom = 48 mm olduğunda (v - 500)*800/1000 = 48 -> v - 500 = 60 -> v = 560
        let pt = gp.ray_cast(&cam, 500.0, 560.0).unwrap();
        assert!((pt.z - 800.0).abs() < 1e-4);
    }

    #[test]
    fn test_ground_to_pixel_roundtrip() {
        let cam = PinholeCamera::from_hfov(1920, 1080, 70.0).unwrap();
        let gp = GroundPlane::new(1500.0, 5.0).unwrap();

        // Ufkun altındaki bir piksel seç (u=1000, v=650)
        let (u_orig, v_orig) = (1000.0, 650.0);
        let (x_g, z_g) = gp.pixel_to_ground_plane_coords(&cam, u_orig, v_orig).unwrap();
        assert!(z_g > 0.0);

        let (u_back, v_back) = gp.ground_to_pixel(&cam, x_g, z_g).unwrap();
        assert!((u_back - u_orig).abs() < 1e-3, "u_back ({}) != u_orig ({})", u_back, u_orig);
        assert!((v_back - v_orig).abs() < 1e-3, "v_back ({}) != v_orig ({})", v_back, v_orig);
    }
}
