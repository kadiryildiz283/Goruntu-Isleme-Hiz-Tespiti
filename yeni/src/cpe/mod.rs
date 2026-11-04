// Girdi: RGB kare + YOLO kutusu + güven skoru (features), isteğe bağlı eğitilmiş CPE modeli (model)
// Çıktı: 12 kutsal CPE özniteliği (CpeFeatures) ve temas noktası kestirimi (CpeEstimate: u, v, σu, σv)
//
// Zemin Temas Noktası Kestirimi (Contact Point Estimation) modülü.
// - features: öznitelik çıkarımının tek kaynağı (eğitim ve çalışma anı aynı kodu kullanır)
// - model: ONNX model + meta.json doğrulama ve taban çizgisi kestiricisi

pub mod features;
pub mod model;

#[allow(unused_imports)]
pub use features::{extract_features, is_bbox_clipped, CpeFeatures, FEATURE_NAMES, FEATURE_VERSION};
#[allow(unused_imports)]
pub use model::{CpeEstimate, CpeEstimator, CpeSource};
