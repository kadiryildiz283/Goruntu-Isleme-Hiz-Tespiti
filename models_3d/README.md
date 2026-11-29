# 3D Mekanik Parçalar ve Montaj Kılavuzu

Bu dizin, **Görüntü İşleme ile Hız Tespiti** projesinin mekatronik zemin gerçeği (Ground Truth) düzeneğinde kullanılan 3B yazıcı parçalarını içerir.

Tüm modeller **FreeCAD** ile milimetrik toleranslı (+0.2 mm 3D baskı payı) olarak parametrik üretilmiş olup her parça için **.STEP**, **.STL** ve **.3MF** formatları mevcuttur.

---

## 📦 Parça Listesi

### 1. Taşıyıcı Araba (`tasiyici_araba.*`)
* **Boyutlar:** 104 mm x 76 mm x 32 mm
* **Kılavuz Miller:** 2x Ø12 mm krom mil (Aks aralığı: 70.0 mm)
* **Rulman Yatakları:** 4x LM12UU (Her milde 2'şer adet, Ø21.2 mm yuva)
* **Tahrik:** T8 Vidalı Mil serbest geçiş deliği (Ø11 mm) + 4 delikli T8 pirinç flanş somun yuvası (Ø22.5 mm x 4.5 mm, PCD 16 mm 4x M3 delik)
* **Üst Yüzey:** Ø185 mm test topu için 7.5 mm derinlikte küresel beşik oyuntusu + 4x M4 üniversal aksesuar deliği.

### 2. Kalibrasyon Test Topu (`test_topu_185mm.*`)
* **Çap:** Ø185 mm (Projedeki `DEFAULT_BALL_WIDTH_M = 0.185` ile %100 birebir)
* **Yapı:** İçi boş (3.5 mm kabuk et kalınlığı - motorun rahat taşıması için hafif)
* **Taban:** Alt kısmında 40 mm çapında düzleşmiş basma yüzeyi (3D yazıcı tablasına destek gerektirmeden yapışır ve araba beşiğine kilitlenir).

### 3. Motor Tarafı Uç Montaj Tablası (`motor_uc_tablasi.*`)
* **Boyutlar:** 120 mm x 85 mm x 10 mm taban
* **SK12 Bağlantısı:** 2 adet SK12 mil tutucuyu tam 70.0 mm aks aralığında sabitleyen 4x M5 vida delikleri.
* **NEMA 17 Motor Montajı:** Entegre dikey motor braketi (Motor şaft merkezi Z = 33 mm, Ø23 mm bilezik deliği + 31x31 mm 4x M3 cıvata delikleri).
* **Zemine Sabitleme:** Çalışma masasına veya profillere vidalamak için 4 köşede M4 montaj delikleri.

### 4. Karşı Uç Yataklama Tablası (`karsi_uc_tablasi.*`)
* **Boyutlar:** 120 mm x 50 mm x 10 mm taban
* **SK12 Bağlantısı:** 2 adet SK12 tutucuyu tam 70.0 mm aks aralığında sabitleyen 4x M5 vida delikleri.
* **T8 Mil Yataklama:** T8 vidalı milin serbest ucunu tutmak için standart 608ZZ rulman yuvası (Ø22.2 mm x 7.5 mm derinlik).
* **Zemine Sabitleme:** 4 köşede M4 montaj delikleri.

---

## 🖨️ Önerilen Dilimleme (Slicer) Ayarları

| Parametre | Taşıyıcı Araba & Uç Tablaları | Test Topu (185mm) |
| :--- | :--- | :--- |
| **Malzeme** | PETG (Önerilen) veya PLA | PLA veya PETG |
| **Dolgu Oranı (Infill)** | %30 – %35 (Gyroid / Grid) | %10 – %15 (Gyroid / Lightning) |
| **Duvar Sayısı (Walls)** | 4 Duvar | 2 – 3 Duvar |
| **Katman Kalınlığı** | 0.20 mm | 0.20 mm veya 0.28 mm |
| **Destek (Support)** | İsteğe bağlı (Tree Support) | Gerekmez (Düz tabanlıdır) |
