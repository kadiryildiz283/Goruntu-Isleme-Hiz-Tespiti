"""CPE eğitim altyapısı paketi.

Girdi: Rust pipeline'ının ürettiği ``cpe_features.csv`` ve ölçümlü ``session.json``.
Çıktı: ``cpe_vN.onnx`` + ``cpe_vN.meta.json`` (Rust ``src/cpe/model.rs`` tarafından yüklenir).

Öznitelikler yalnızca Rust'ta hesaplanır; bu paket öznitelik HESAPLAMAZ, yalnızca etiket üretir,
eğitir, belirsizliği kalibre eder ve dışa aktarır.
"""
