# SCI-E Q2 Makale ve Tez İçin Amaç, Vizyon, Misyon ve Kapsam Değerlendirme Raporu

**Tarih:** 29 Ekim 2026  
**Proje:** Monoküler Görüntü İşleme ve Mekatronik Yer Gerçeği (Ground Truth) ile 3B Hız Tespiti  
**Araştırmacı:** Kadir Yıldız  
**Danışman:** Dr. Öğr. Üyesi Ersan Okatan  

---

## 1. Genel Karar: Q2 Makale Çıkar mı?

**Evet, bu projeden kesinlikle SCI-E Q2 (hatta doğru kurgulanırsa *Elsevier Measurement* gibi Q1) seviyesinde bir makale çıkar.**

Ancak geçmiş dönemlerde yapılan farklı denemeler (otoyol araç/plaka takibi, elle kronometreli top testleri, sezgisel köşegen oranları ve yeni ESP32 vidalı mil düzeneği) üst üste biriktiği için projede bir **"odak / kimlik bölünmesi"** oluşmuştur. Bir Q2 dergi hakeminin çalışmayı okuduğunda *"Bu çalışma tam olarak neyi çözüyor ve 20 cm'lik vidalı mil ile gerçek trafik arasındaki bağ nedir?"* sorusuna ikna olması için **Amaç, Vizyon ve Misyonun** netleştirilmesi, zayıf/eski kısımların çıkarılması ve ölçek köprüsünün eklenmesi şarttır.

* **Hedeflenebilecek En Uygun Q2 / Q1 Dergiler:**
  1. **Measurement (Elsevier — SCI-E Q1/Q2):** Mekatronik vidalı mil "Ground Truth" düzeneği, ölçüm belirsizliği ve hata yayılımı (error propagation) analizi bu derginin doğrudan kapsamıdır.
  2. **Sensors (MDPI — SCI-E Q2):** Kamera tabanlı optik metroloji, donanım-yazılım bütünleşik (Hardware-in-the-Loop) doğrulama ve hibrit yapay zekâ kalibrasyonu için çok uygundur.
  3. **IEEE Access (SCI-E Q2):** Akıllı ulaşım sistemleri (ITS), gerçek zamanlı görüntü işleme ve fizik-destekli makine öğrenmesi çalışmaları için hızlı ve yüksek görünürlüklü bir hedeftir.
  4. **IET Intelligent Transport Systems (SCI-E Q2).**

---

## 2. Amaç, Vizyon ve Misyon Kurgusu

### 📌 Mevcut Durumdaki Temel Çelişki (Hakemin İlk Soracağı Soru)
Projede şu an iki farklı dünya yan yana durmaktadır:
1. **Dünya 1:** Otoyoldaki araçların plaka/far genişliğinden hızını ($50\text{–}120\text{ km/s}$) ölçmek.
2. **Dünya 2:** Masadaki $20\text{ cm}$'lik vidalı mil üzerinde saniyede $1.5\text{–}4.5\text{ cm}$ hızla giden bir nesneyi (topu) ESP32 ile ölçmek.

Eğer makalenin amacı *"Araç hızı tespit sistemi yaptık, doğrulamasını da 20 cm'lik vidalı milde topla yaptık"* şeklinde sunulursa, hakem **"20 cm'lik vidalı mildeki top ile otoyoldaki arabanın ölçeği ve fiziği aynı değil"** diyerek makaleyi reddeder. Bu nedenle proje "araba" veya "top" nesnesinden çıkarılıp **optik fizik ve ölçüm bilimi (metroloji)** eksenine oturtulmalıdır:

### 🎯 AMAÇ (Ne Yapıyoruz?)
Tek kameralı (monoküler) 3B hız ölçüm sistemlerinde en temel fiziksel darboğaz olan **"sınırlayıcı kutu (bounding box) piksel titremesinin, ters orantı ($Z \propto 1/w_{\text{px}}$) nedeniyle derinlik ve hız türevinde karesel hata patlamasına ($\sigma_v \propto Z^2$) yol açması"** problemini; **Fizik-Destekli Nöral Artık Kalibrasyon (Neural Residual Calibrator - NRC)** ile çözmek ve bu çözümü mikrometre ($2.5\ \mu\text{m}$) hassasiyetli mekatronik bir **Yer Gerçeği (Ground Truth)** düzeneğiyle kanıtlamaktır.

### 🔭 VİZYON (Literatüre Ne Katıyoruz?)
Pahalı radar veya LiDAR sensörlerine gerek kalmadan, sıradan tek bir kamerayı **"kendi optik ve algısal belirsizliğini tanıyan, fizik kurallarından sapmadan hatasını kalibre edebilen akıllı bir optik hız sensörüne"** dönüştürmek; laboratuvar ölçeğindeki kontrollü mekatronik doğrulamayı **boyutsuz (scale-invariant)** optik yasalarla gerçek dünya Akıllı Ulaşım Sistemlerine (ITS) bağlayan standart bir metodoloji sunmaktır.

### 🛠️ MİSYON (Nasıl Başaracağız?)
1. **Açıklanabilir Fiziksel Temel:** Hızın ana gövdesini kara-kutu (black-box) yapay zekâya bırakmayıp açıklanabilir **Pinhole Geometri + 3B Kalman Filtresi** ile hesaplamak.
2. **Fizik-Destekli Artık Öğrenme (Residual AI):** Yapay sinir ağına doğrudan hızı tahmin ettirmek yerine, sadece optik/algısal gürültüden kaynaklanan **artık hatayı ($\Delta v = v_{\text{gerçek}} - v_{\text{ham}}$)** 5 fiziksel ipucuyla (`ham hız`, `piksel genişliği`, `dikey konum`, `en/boy oranı`, `güven skoru`) öğreterek hatayı sönümlemek.
3. **Donanımsal Kanıt (Hardware-in-the-Loop):** İnsan hatasına veya tahmine dayalı doğrulamayı terk edip, ESP32 + TMC2208 + T8 vidalı mil tezgâhını ($400\text{ adım/mm}$) **"ölçüm belirsizliği bilinen bir kalibrasyon standardı"** olarak kullanmak.

---

## 3. Projede Neler İyi? (Q2'ye Taşıyacak Güçlü Yönler)

1. **Mekatronik "Ground Truth" (Yer Gerçeği) Düzeneği (En Büyük Akademik Koz):**
   * Monoküler hız tahmini makalelerinin %80'i *"Gerçek hızı neyle ölçtünüz? Referansınızın hata payı nedir?"* sorusu yüzünden reddedilir.
   * **ESP32 + TMC2208 + T8 vidalı mil ($400\text{ adım/mm} = 2.5\ \mu\text{m/adım}$)** düzeneği, mikrometre hassasiyetinde tekrarlanabilir fiziksel referans sağlar.
2. **Fizik-Destekli Hibrit Mimari (Pinhole + 3B Kalman + 5 Girdili NRC):**
   * Yalnızca `YOLO + Pinhole + Kalman` kullanmak güncel literatürde *"Novelty (Özgünlük) yok"* gerekçesiyle reddedilir.
   * Pinhole modelindeki $\sigma_Z \propto Z^2 \cdot \sigma_w$ karesel hata patlamasını matematiksel olarak teşhis edip, doğrudan hız yerine klasik fiziğin **artık hatasını ($\Delta v = v_{\text{gt}} - v_{\text{raw}}$)** öğrenen 5 girdili (`v_raw`, `w_px`, `y_norm`, `AR`, `conf`) hafif MLP mimarisi makaleye doğrudan **metodolojik özgünlük** kazandırır.
3. **Asimetrik Ping-Pong Hız Profili Kurgusu:**
   * `HIZ_PROFILI_NOTLARI.md` içinde kurgulanan **"Sabit hızlı gidiş ($15\text{ mm/s}$) + Her turda kademeli artan hızlı dönüş ($22.5 \to 30 \to 37.5 \to 45\text{ mm/s}$)"** döngüsü, aynı deney içinde hem sabit referans (drift kontrolü) hem de dinamik hız/ivme cevabını ölçmek için çok güçlü bir deneysel tasarımdır.

---

## 4. Q2 Makale İçin Neler ÇIKARILMALI? (Budama Listesi)

Bir Q2 makalede **"zayıf halkalar"** güçlü halkaları da gölgeler ve hakeme saldıracak açık hedef verir. Geçmiş iterasyonlardan kalan şu 5 unsur makale kurgusundan **kesinlikle çıkarılmalıdır**:

1. ❌ **Eski "Köşegen Değişim Oranı Sezgiseli" ve Sabit Çarpanlar (`0.8`, `1.7`):**
   * *Neden Çıkarılmalı?* `Makaleyeni.pdf` içindeki *"Köşegen değişim hızı 40'tan büyükse hızı 0.8 ile çarp, -15'ten küçükse 1.7 ile çarp"* gibi elle verilmiş eşikler (*magic numbers / ad-hoc heuristics*) Q2 dergilerde "bilimsel olmayan ezbere katsayılar" olarak görülür ve doğrudan ret sebebidir. 5 girdili NRC modeli zaten bunun bilimsel ve öğrenilebilir karşılığıdır.
2. ❌ **"Özel Basit IoU Takipçisi Yaptık" İddiası:**
   * *Neden Çıkarılmalı?* ByteTrack, BoT-SORT ve Kalman tabanlı izleyiciler varken "sadece basit IoU kullandık" demek bir katkı değil, zayıflıktır. Nesne takibi makalede bir "yenilik" olarak değil, standart bir ön adım olarak 1-2 cümleyle geçilmelidir.
3. ❌ **"Far Arası Mesafe = 150 cm" Varsayımı ve Farklı Araç Sınıflarına Tek Genişlik Atama:**
   * *Neden Çıkarılmalı?* Hakem hemen şunu sorar: *"Otobüsün, SUV'un ve küçük hatchback aracın far aralığı 150 cm midir? %15 boyut farkı doğrudan %15 hız hatası üretmez mi?"* Trafik uygulamasında yalnızca **boyutu yasayla sabitlenmiş tek bir referans** (ör. standart plaka: $520\text{ mm}$) üzerinden konuşulmalı, far genişliği makaleden çıkarılmalıdır.
4. ❌ **YOLO Mimarilerini (Backbone, Neck, Head, YOLOv8n/s/m/l/x) Uzun Uzun Anlatmak:**
   * *Neden Çıkarılmalı?* Yüksek lisans tezinde literatür bölümüne konabilir ama Q2 makalede YOLO'nun iç yapısını anlatmak "dolgu (filler) metin" sayılır. Makalede YOLO sadece **"üzerinde $\pm \sigma_{\text{px}}$ gürültü barındıran bir sınırlayıcı kutu sensörü"** olarak tanımlanmalıdır.
5. ❌ **Elle Kronometre Tutulan Eski Top Deneyleri (`ersanhocama` notları):**
   * *Neden Çıkarılmalı?* Elde milimetrenin 400'de 1'i hassasiyetinde ESP32 step motor düzeneği varken, telefonla/kronometreyle elle ölçülmüş eski süreleri makaleye koymak çalışmanın metrolojik ciddiyetini zedeler.

---

## 5. Q2 Makale İçin Neler EKLENMELİ? (Q2/Q1 Kapısını Açacak Katkılar)

Makalenin hakemlerden **"Accept"** almasını sağlayacak, vizyona ve deney kurgusuna eklenmesi gereken **5 kritik bileşen** şunlardır:

### ➕ 1. "Boyutsuz Ölçek Köprüsü" (Scale-Invariance / Dimensionless Formulation) — *En Kritik Ekleme*
* **Sorun:** Hakem *"20 cm'lik vidalı milde 1.5–4.5 cm/s hızla yaptığın deney, 30 metre uzakta 20 m/s (72 km/s) hızla giden arabaya nasıl genellenir?"* diye soracaktır.
* **Eklenecek Vizyon:** Kameradaki Pinhole fiziği **ölçekten bağımsızdır (scale-invariant)**.
  * $1\text{ metre}$ uzaktaki $10\text{ cm}$'lik bir nesnenin kameradaki piksel boyutu ve 1 piksellik kutu titremesinin yarattığı bağıl hata ($\frac{\Delta Z}{Z} \approx -\frac{\Delta w_{\text{px}}}{w_{\text{px}}}$) ile;
  * $30\text{ metre}$ uzaktaki $3\text{ metrelik}$ bir nesnenin kameradaki piksel boyutu ve 1 piksellik kutu titremesinin yarattığı bağıl hata **matematiksel olarak birebir aynıdır (izomorfiktir)!**
* Makaleye **"Boyutsuz Optik Benzerlik (Optical Dynamic Similarity)"** alt başlığı eklendiğinde, 20 cm'lik vidalı mil düzeneği "küçük bir masaüstü deneyi" olmaktan çıkar; gerçek trafiğin optik kuantizasyon gürültüsünü birebir simüle eden bir **"Ölçekli Optik Kalibrasyon Tezgâhı"** statüsü kazanır.

### ➕ 2. Vidalı Mil Üzerine "Ölçekli Plaka / Araç Hedefi" Yerleştirilmesi
* Vidalı milin vagonuna sadece küresel top değil, **ölçekli bir standart plaka/araç maketi** de takılmalıdır.
* **Neden?** Küresel top her açıdan simetriktir; oysa NRC ağının 4. girdisi olan **En/Boy Oranı ($AR = w/h$)**, nesnenin kameraya göre **bakış açısını (yaw angle / perspektif daralmasını)** düzeltmek için tasarlanmıştır. Topta $AR \approx 1.0$ sabit kalır; ancak ölçekli bir plaka/hedef farklı açılarla ($0^\circ, 15^\circ, 30^\circ$) kızağa konduğunda $AR$ girdisinin açısal hatayı nasıl düzelttiği bilimsel olarak ispatlanır.

### ➕ 3. "Sabit Gidiş + Artan Dönüş" (Ping-Pong) Kurgusunun 3 Rejimli Benchmark Olarak Sunulması
* `HIZ_PROFILI_NOTLARI.md` içindeki kurgu ($6000\text{ step/s}$ sabit gidiş, $9000 \to 12000 \to 15000 \to 18000\text{ step/s}$ artan dönüş) makalede **"Üç Rejimli Dinamik Stres Testi (Three-Regime Dynamic Benchmark)"** olarak tanımlanmalıdır:
  1. **Sabit Hız Rejimi (Constant-Velocity Cruise):** Algoritmanın gürültü sönümleme kararlılığını (Precision / Jitter) ölçer.
  2. **İvmelenme / Yavaşlama Rampası (Acceleration/Deceleration Ramp):** Kalman filtresinin gecikmesini (Phase Lag) ve NRC'nin bu gecikmeyi nasıl telafi ettiğini ölçer.
  3. **Çoklu Hız Kademesi (Multi-Speed Step Response):** Hız arttıkça oluşan hareket bulanıklığının (motion blur) tespit kutusuna ve hız hatasına etkisini ölçer.

### ➕ 4. Belirsizlik-Farkındalıklı (Derinliğe Duyarlı) Kalman Filtresi Kavramı
* Mimari şemadaki "Kalman Filtresi", standart sabit gürültülü bir filtre olarak bırakılmamalı; **"Derinliğe Bağlı Adaptif Kalman (Uncertainty-Aware Adaptive Kalman)"** olarak tanımlanmalıdır:
  $$\sigma_Z(Z) = \frac{Z^2}{f \cdot W} \sigma_{w}$$
* Nesne kameraya yakınken ($w_{\text{px}}$ büyükken) kamera ölçümüne çok güvenen, nesne uzaklaştıkça ($w_{\text{px}}$ küçülüp hata $Z^2$ ile patladığında) kamera ölçümüne güveni azaltıp kinematik harekete güvenen yapı makalenin teorik derinliğini ikiye katlar.

### ➕ 5. Zorunlu Akademik Kanıt Tabloları (Ablasyon ve Hassasiyet Analizi)
Makale vizyonuna şu 3 deney tablosu hedef olarak konmalıdır:
1. **Mimari Ablasyon Tablosu:**
   * *Yöntem 1:* Saf Pinhole (Yüksek gürültü / sıçrama)
   * *Yöntem 2:* Pinhole + Standart Kalman (Sakin ama gecikmeli ve uzak mesafede sapmalı)
   * *Yöntem 3:* Pinhole + Derinliğe Duyarlı Adaptif Kalman
   * *Yöntem 4 (Önerilen):* Pinhole + Adaptif Kalman + 5 Girdili NRC (En düşük RMSE / MAPE)
2. **5 Girdi Ablasyon Tablosu:**
   * 5 girdinin ($v_{\text{raw}}, w_{\text{px}}, y_{\text{norm}}, AR, \text{conf}$) her biri modele eklendikçe hatanın adım adım nasıl düştüğünü gösteren tablo (Hakemin *"Neden 3 değil de 5 girdi?"* sorusunun cevabı).
3. **Mesafe ve Açı Matrisi:**
   * Kızağın kameraya **3 farklı uzaklıkta** (Yakın / Orta / Uzak) ve **3 farklı bakış açısında** ($0^\circ$ dik, $15^\circ$, $30^\circ$ çapraz) çekilmiş videolarında yöntemin bozulmadan çalıştığının gösterilmesi.

---

## 6. Kodlama ve Deney Aşamasına Geçildiğinde Dikkat Edilecek Teknik Notlar

İleride kodlama ve veri toplama aşamasına geçildiğinde mevcut taslak koddaki şu teknik noktalar düzeltilmelidir:
1. **ESP32 Telemetri Sıklığı:** `firmware/src/main.cpp` içindeki 2 saniyelik (`2000 ms`) durum logu, $8\text{–}15\text{ saniyelik}$ turlarda ivmelenme ve yön değişimini yakalamak için çok yavaştır; log periyodu **`25 ms – 50 ms` (20–40 Hz)** seviyesine indirilmeli ve `direction_change` olayları da hız enterpolasyonuna dahil edilmelidir.
2. **Yüksek Adım Hızlarında Seri Port Bloklaması:** `18.000 – 24.000 step/s` hızlarında `Serial.print` çağrısının `AccelStepper::run()` döngüsünü bloklayıp adım kaçırmasına (jitter) yol açmaması için baud hızı `230400` yapılmalı veya ESP32'de çift çekirdek / donanım darbe üretimi kullanılmalıdır.
3. **Sabitlerin Tek Merkezden Yönetimi:** `TRAVEL_DISTANCE_MM = 200` (20 cm) değeri hem `firmware/include/telemetry_protocol.h` hem `firmware/src/main.cpp` hem de Python `config.py` / `protocol.py` içinde birebir aynı olmalıdır.
4. **NRC Öznitelik Normalizasyonu:** 5 girdi (`v_raw`, `w_px`, `y_norm`, `AR`, `conf`) farklı sayısal ölçeklerde olduğu için ağa girmeden önce mutlaka Z-Score (`mean`, `std`) veya boyutsuz normalizasyondan geçirilmelidir.

---

## 7. Özet Karşılaştırma Tablosu (Eski Kurgu vs. Q2 Odaklı Yeni Vizyon)

| Kriter | Eski / Dağınık Kurgu (Ret Riski Yüksek) | Q2 Odaklı Yeni Vizyon (Kabul Şansı Çok Yüksek) |
| :--- | :--- | :--- |
| **Ana Hikâye** | "YOLO ile araba/top bulup hızını ölçtük" | "Monoküler 3B hız ölçümündeki $Z^2$ kuantizasyon hatasını Fizik-Destekli Nöral Artık Kalibrasyon (NRC) ve mekatronik HIL düzeneğiyle çözdük" |
| **Perspektif Düzeltme** | Ezbere köşegen eşikleri (`0.8`, `1.7`) | 5 fiziksel öznitelikli (`v_raw, w_px, y_norm, AR, conf`) Residual MLP |
| **Doğrulama (Ground Truth)** | Göz kararı / kronometre / tanımsız trafik | $2.5\ \mu\text{m}$ adım çözünürlüklü ESP32 + T8 vidalı mil (Sabit Gidiş + Dinamik Artan Dönüş Rejimi) |
| **Lab $\leftrightarrow$ Gerçek Dünya** | Bağlantısız (Top ayrı, araba ayrı) | Boyutsuz optik benzerlik (Scale-invariant bağıl piksel değişimi) + Kızak üzerinde ölçekli plaka/hedef |
| **YOLO'nun Rolü** | Ana odak (mAP tabloları, mimari anlatımı) | Sadece gürültülü sınır kutusu üreten alt sensör |
