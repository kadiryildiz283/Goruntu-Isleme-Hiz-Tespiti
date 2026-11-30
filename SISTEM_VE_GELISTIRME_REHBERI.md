# 0'dan 100'e Monoküler 3D Hız Tespit Sistemi: Nasıl Geliştirdik, Nasıl Çalışıyor?

> **Bu rehber kimin için?**  
> Bu belge, projeyi **hiç teknik formül veya akademik terim bilmeyen birine bile tek seferde anlatacak şekilde**, sıfırdan başlayıp en son haline kadar tüm geliştirme hikayesini ve sistemin çalışma mantığını adım adım, günlük dille açıklar.

---

## 1. Bu Proje Ne İşe Yarar? (En Basit Anlatımla)

Yolda giden bir arabanın hızını ölçmek için normalde **polis radarı, lazer (LiDAR) veya asfaltın altına gömülen metal sensörler** gerekir. Bunlar pahalı ve kurulumu zordur.

Bizim sistemimiz ise **tek bir sıradan kamera** (bir aksiyon kamerası, bir güvenlik/CCTV kamerası ya da masaüstü webcam) kullanarak:
- Yoldan geçen bir arabanın hızını **km/h** cinsinden,
- Masaüstünde ilerleyen küçük bir cismin hızını **mm/s** cinsinden,
- **Ekran kartı (GPU) bile olmadan**, normal bir işlemcide (CPU) **gerçek zamanlı** olarak ölçer.

### Peki Bu Neden Zor? ("Tek Göz" Problemi)
Tek gözünü kapatıp karşıdaki bir nesneye baktığını düşün. O nesne:
- **10 metre ötedeki küçük bir oyuncak araba** da olabilir,
- **100 metre ötedeki dev bir kamyon** da olabilir.

İkisi de tek kamerada **aynı piksel büyüklüğünde** görünür! İşte tek kamerayla hız ölçmenin en büyük zorluğu budur: **Gerçek boyutu veya kamera lensinin genişliğini (görüş açısını — HFOV) bilmeden, ekrandaki piksel hareketini gerçek metreye çevirmek imkansızdır.**

Buna ek olarak gerçek hayatta şu 4 sorun daha vardır:
1. **Kamera kurulumu zordur:** Her yeni kamerada satranç tahtası tutup elle kalibrasyon yapmak pratik değildir.
2. **Kenardan giren/çıkan arabalar kesilir:** Arabanın yarısı ekrandayken kutu küçülür; basit sistemler "araba birden 100 metre uzağa ışınlandı!" sanıp saçmalar.
3. **Araba yandan geçerse genişliği değişir:** Önden baktığında `2 metre` olan araba, yandan baktığında `4.5–5.9 metre` görünür.
4. **Tek ölçeğe hapsolma:** Otoyol arabaları (`100 km/h`) için eğitilen klasik yapay zekalar, masaüstündeki yavaş (`5 mm/s`) bir cisme geldiğinde tamamen bozulur.

Bu projede **bu sorunların tamamını tek bir evrensel mimaride** çözdük.

---

## 2. 0'dan 100'e Nasıl Geliştirdik? (Aşama Aşama Hikayemiz)

Sistemi bir günde yazmadık; her aşamada gerçek verilerle test edip, hataları yakalayıp, gerçek fizik ve temiz mühendislikle katman katman büyüttük.

### Aşama 1 (0 → 15): Önce Kendi Laboratuvarımızı Kurduk (ESP32 Lineer Ray)
Doğrudan trafiğe çıkıp "acaba doğru ölçüyor muyuz?" diye tahmin yürütmek yerine, önce **hızını milimetresine kadar kesin bildiğimiz** bir masaüstü test düzeneği yaptık:
- 3D yazıcı parçaları + **T8 vidalı mil** + **ESP32 mikrodenetleyici** + **TMC2208 step motor sürücüsü** ile ray üzerinde `5 mm/s` ile `120 mm/s` arasında giden bir hedef (sarı-yeşil top) kurduk.
- **Satranç tahtası olmadan otomatik kalibrasyon:** Rayın iki metal kılavuz çubuğu arasındaki mesafe CAD çiziminden kesin olarak `70.0 mm` idi. Kamera bu çubuklara bakarak piksel/milimetre ölçeğini kendisi çıkardı.
- **İlk sonuç:** `20–70 mm/s` arasında **`%0.59` hata (`%99.41` doğruluk)**, çok yavaş `5–7.5 mm/s` geçişlerde **`%1.27` hata** yakaladık.
- **Sürpriz mühendislik keşfi:** ESP32'ye `80, 90, 100, 120 mm/s` hız komutu verdiğimizde kameramız hızın hep **`73.3 mm/s`** civarında tıkandığını gösterdi! İnceleyince ESP32'deki `AccelStepper` kütüphanesinin adım üretme hız sınırına takıldığını gördük. Yani kameramız, donanımın kendi gizli limitini tek başına yakaladı!

### Aşama 2 (15 → 35): Trafiğe Geçiş ve İlk Acı Gerçekler
Masaüstündeki düz bakıştan yol kenarındaki gerçek arabalara (**VS13** veri seti) geçince 3 büyük sorunla karşılaştık:
1. **Park halindeki arabalar:** YOLO yoldan geçen araba yerine yol kenarında duran arabaya kilitlenebiliyordu → **Statik Arka Plan Filtresi** yazdık (hareket etmeyen kutuları eliyor).
2. **Tekerlek yere nerede değiyor?** 2D tespit kutusunun alt-ortası, arabanın lastiklerinin asfalta bastığı gerçek temas noktası değildir → Kutunun içindeki piksel/renk/maske ipuçlarından gerçek temas noktasını ve belirsizliğini tahmin eden **`CPE` (Temas Noktası Kestiricisi)** ekledik.
3. **Kenarda kesilen araba ve yanlış kamera eğimi:** Kamera yere kaç derece açıyla bakıyor bilmiyorsak zemin hesabı tutmuyordu → Arabanın kendi gidiş izinden ufuk çizgisini ve kamera eğimini kendi kendine kilitleyen **`SGPE` (Otomatik Zemin/Ufuk Kalibrasyonu)** ve kutu genişliği ile zemin ışınını çarpıştıran **$\chi^2$ Çift-Derinlik Kapısı** geliştirdik.

### Aşama 3 (35 → 55): "Sıfır Ön Bilgi" İçin İki Fazlı Mimari + Yerel VLM
"Kullanıcı kamerayı kurduğunda hiçbir ayar girmese, sadece *'araba takip et'* dese olur mu?" sorusunu sorduk.
- Dev bir görsel dil modelini (**Qwen3.8:27B**, yerel sunucuda) her video karesinde çalıştırmak imkansızdı (tek kare ~38 saniye sürüyor!).
- **Çözüm — İki Fazlı Mimari:**
  - **Faz 1 ($t = 0$, Sadece Kurulumda 1 Kez):** Kameradan tek bir fotoğraf (veya kurulumda `5` fotoğrafın medyanı) Qwen3.8'e gönderilir. VLM *"Bu bir sokak kamerası, tahmini lens açısı ~70°, yerden yükseklik ~1.4 m, hedef araç ~2.05 m"* diye JSON verir. Eğer o an yol boşsa (ForeSpeed'deki 8 klipte olduğu gibi) boş-yol koruması devreye girip güvenli araç önselini korur.
  - **Faz 2 ($t > 0$, Her Karede Gerçek Zamanlı):** VLM tamamen devreden çıkar. Artık sadece derlenmiş **Saf Rust** motoru çalışır!

### Aşama 4 (55 → 70): Python'dan Saf Rust'a Geçiş (`70×` Hızlanma)
Python ile yazılan prototip iş görüyordu ama gerçek zamanlı gömülü kullanım için yavaştı ve ağır C++/CUDA kütüphanelerine bağımlıydı.
- Tüm Faz 2 motorunu **sıfır C++ bağımlılıklı Saf Rust** ile (`tract_onnx` + `Rayon` çok çekirdekli paralellik) sıfırdan yazdık.
- **Ölçülen hız:**
  - 3D Kalman filtremiz Python/NumPy sürümüne göre **`70.0×` hızlandı** (`20.86 µs → 0.30 µs`).
  - YOLO tespitinden sonraki **tüm 3D hız motorumuz** (Statik Filtre + CPE + SGPE + Çift Derinlik + Kalman + NRC) bir kareyi sadece **`0.27 milisaniyede` (`3,711 FPS`)** işler hale geldi!
  - 24 thread CPU ile (sıfır ekran kartı!) 1080p video işleme hızı **`3.31 FPS → 17.07 FPS`** (`5.16×` hızlanma) oldu.

### Aşama 5 (70 → 85): Evrensel Çarpımsal Sinir Ağı (`UniversalPhysicsNRC`)
Saf fizik formülleri harika bir temel veriyordu (VS13'te `2.14 km/h` hata), ama YOLO kutusunun yaklaştıkça hafif şişmesi ve perspektif bozulmaları yüzünden küçük sistematik hatalar kalıyordu.
- **Klasik hata:** Normal bir yapay zeka kurup `v_yeni = v_ham + Δv` (hıza sayı ekle) derseniz, `100 km/h` arabada `0.1 m/s` eklemek sorun olmaz ama masadaki `5 mm/s` topta `0.1 m/s` eklemek **`%2,000` hata** yapar!
- **Bizim buluşumuz — Çarpımsal Log-Hız Düzeltmesi:**
  $$v_{\text{son}} = v_{\text{ham}} \times e^{\hat{s}}$$
  - Hıza sabit bir sayı eklemek yerine, **24 adet boyutsız (ölçekten bağımsız) fizik ipucuna** bakıp hızı **yüzdesel** bir katsayıyla (örn. `× 0.97` veya `× 1.03`) düzeltir.
  - Sonuç: Hız `0` ise çıktı kesinlikle `0` kalır; `5 mm/s`'deki `%1` hata ile `105 km/h`'deki `%1` hata matematiksel olarak birebir aynı ağırlıkta öğrenilir!
  - Ayrıca hiç görmediği ara hızlarda (`140 mm/s` masaüstü topu gibi) sapıtmasın diye eğitime **`2,000` adet sentetik "temiz fizikte 0 düzeltme yap" önseli** ekledik.

### Aşama 6 (85 → 95): Bilimsel Dedektiflik ve Sıfır Sızıntı Temizliği
Makaleyi uluslararası Q2 dergisine (Springer JRTIP) hazırlarken **kendimizi kandırabilecek her gizli tuzağı** tek tek ayıkladık:
1. **Gizli zaman etiketi silindi:** VS13 dosyalarında arabanın kameradan tam geçtiği saniye (`pass_time_sec`) yazıyordu; bunu hem eğitimden hem testten tamamen çıkardık.
2. **Etiket bazlı kare eleme silindi:** Eskiden eğitimde "ham hızı gerçek hıza çok uzak kareleri at" kuralı vardı — gerçek hayatta hızı bilmediğimiz için bunu kaldırıp sadece **gözlemlenebilir fizik kurallarına** (YOLO güveni, Kalman belirsizliği, iz yaşı) geçtik.
3. **Veri seti tamamlandı:** VS13'teki eksik 4 araba indirilip **`400 / 400` video (13 araba)** tamamlandı. ForeSpeed'deki `372` tekrarlı/kopya video temizlenip **5 kameradan `110` tekil kayıt** çıkarıldı.
4. **Adli DVR tuzağı yakalandı:** İki Swann güvenlik kamerası kaydı dosya başlığında sahte **`90,000 FPS`** (MPEG-TS zaman tabanı) reklam ettiği için sistem arabaya `2,920 km/h` (ses hızının 2.4 katı!) diyordu. Rust video okuyucuyu `avg_frame_rate` (`15.01 FPS`) öncelikli hale getirip bu gerçek dünya tuzağını kalıcı çözdük.
5. **%100 Strict Out-of-Fold (Sıfır Ezber Testi):** Raporlanan **her tek doğruluk sayısı**, o videoyu (veya LOVO'da o araba markasını, ForeSpeed'de o fiziksel geçişi, ESP32'de ahşap masayı) eğitimde **hiç görmemiş** modellerle ölçüldü.

### Aşama 7 (95 → 100): Final Kalite Sıçraması (v4 — Evrensel Fizik + Ezber Kırma)
Son genel denetimde 3 önemli evrensel iyileştirme daha yaptık:
1. **Sabit-Yörünge Yan-Açı Görünür Genişliği (`dW/dt = 0`):** Güvenlik kameralarında araç yandan geçerken kutu genişliği aracın boyuna uzar. Bunu kare kare değiştirmek Kalman hız türevine yapay hata kattığı için, kırpılmamış karelerin **medyan en/boy oranından** her geçiş için **tek bir sabit etkin genişlik** hesapladık → ForeSpeed ham fizik hatası `19.45 → 17.07 km/h`, VS13 `2.16 → 2.14 km/h` düştü.
2. **Ezberi Kıran Düzenli NRC v4 (`273.4 KB`):** Ağı `d=128` (`460 KB`) yerine daha kompakt ve düzenli `d=96` (`273.4 KB`, **%41 daha hafif**), güçlü ağırlık cezası (`weight_decay = 5e-3`), eğitimde `%2` kutu boyutu gürültüsü (araba şeklini ezberlemesin diye!) ve hafif fizik çekimiyle eğittik → Hiç görmediği arabalarda (`LOVO`) hata `1.91 → 1.78 km/h`, ForeSpeed Pass-CV `1.65 → 1.31 km/h`, görülmemiş kamera (`LOCO`) `3.87 → 3.17 km/h`, sıfır-kalibrasyon VLM `6.05 → 5.66 km/h`, görülmemiş ahşap zemin **`%0.57` hata (`%99.43` doğruluk)** seviyesine ulaştı!
3. **Çoklu Kare VLM Kurulum Konsensüsü (`K=5`):** Kamera kurulumunda tek kare yerine 5 etiketsiz karenin medyanı alınınca VLM lens açısı dalgalanması `±4.53° → ±2.43°` düştü ve en kötü `%5` uç hatalar (`P95`) **`15.36 → 12.16 km/h` (`-%21`)** azaldı.

---

## 3. Sistem 0'dan 100'e Nasıl Çalışıyor? (Bir Video İçeride Neler Yaşar?)

Kameradan gelen bir videonun hız ölçümüne dönüşme yolculuğu **10 net duraktan** oluşur:

```text
[FAZ 1: KURULUMDA SADECE 1 KEZ (t = 0)]
  Örnek Kare(ler) + "car/truck/ball" ──► Yerel VLM (Qwen3.8) ──► İlk Sahne Tahmini (Genişlik, HFOV, Yükseklik, Eğim)
                                                                                  │
                                                                                  ▼
[FAZ 2: HER KAREDE GERÇEK ZAMANLI SAF RUST MOTORU (0.27 ms/kare ≈ 3,711 FPS)]
  (1) Video Kare Okuma (Sahte 90000 FPS Korumalı)
        │
        ▼
  (2) YOLO26s Nesne Tespiti  ──► (3) Statik Arka Plan Filtresi (Duran arabaları at!)
        │
        ▼
  (4) CPE Temas Noktası      ──► "Lastik asfalta tam hangi pikselde değiyor?"
        │
        ▼
  (5) Yörünge Yan-Açı Genişliği (dW/dt = 0) + SGPE Otomatik Ufuk/Eğim Kilidi
        │
        ▼
  (6) Çift-Derinlik χ² Kapısı (Kutu Derinliği ↔ Zemin Işını çarpıştır + kenar kesilme kurtarma)
        │
        ▼
  (7) Adaptif-R 3D Kalman Filtresi + ZUPT (Titreşimi süz, 3D konumu ve ham hızı çıkar)
        │
        ▼
  (8) UniversalPhysicsNRC (273.4 KB) ──► 24 boyutsız fizik ipucu → v_son = v_ham × exp(s)
        │
        ▼
  (9) Belirsizlik & Reddetme Kapısı  ──► Güven skoru + ±hata payı (kötüyse "EMİN DEĞİLİM" de!)
        │
        ▼
 (10) Sonuç: Medyan Hız (km/h veya mm/s) ± Belirsizlik + Kuş Bakışı Radar (IPM BEV)
```

Şimdi bu 10 durağı günlük dille tek tek açalım:

### Durak 1 — Video Okuma ve Sahte FPS Koruması (`yeni/src/video/mod.rs`)
- **Ne yapar?** Videoyu FFmpeg ile karelere böler ve iki kare arasındaki gerçek süreyi (`dt = 1 / FPS`) çıkarır.
- **Neden önemli?** Hız = Yol / Zaman. Zaman (`dt`) yanlışsa hız komple yanlış çıkar! Bazı ucuz DVR güvenlik kameraları (Swann gibi) dosya başlığına yanlışlıkla `90,000 FPS` yazar. Bizim okuyucumuz önce gerçek ortalama kare hızını (`avg_frame_rate`) kontrol eder ve `1–240 FPS` aralığında doğrular.

### Durak 2 (Faz 1, $t=0$) — Yerel VLM ile Sıfır-Ön-Bilgi Sahne Tahmini (`yeni/src/helper/ask_qwen.rs`)
- **Ne yapar?** Kamera ilk kurulduğunda 1 kare (veya 5 kurulum karesinin medyanı) yerel sunucudaki `Qwen3.8:27B` modeline gider. VLM sahneye bakıp şu 4 tahmini verir:
  1. Hedef genişliği (`W`, örn. araba için `~2.05 m`),
  2. Kameranın yatay görüş açısı (`HFOV`, örn. `~70°`),
  3. Kameranın yerden yüksekliği (`h_cam`, örn. tripod `1.4 m`, direk CCTV `3.0 m`),
  4. Kameranın aşağı eğimi (`pitch`, örn. `12°`).
- **Akıllı koruma:** Kurulum karesinde o an yoldan hiç araba geçmiyorsa VLM genişliği `0` verebilir; sistem bunu hemen yakalar ve standart araç önselini (`2.05 m`) devreye sokar.
- **Maliyeti:** Kurulumda tek sefer çalışır; gerçek zamanlı video akışına **0 ms** yük bindirir!

### Durak 3 — YOLO26s Nesne Tespiti + Statik Arka Plan Filtresi (`yeni/src/yolo/yolo.rs`, `yeni/src/pipeline/mod.rs`)
- **Ne yapar?** `YOLO26s` (Saf Rust `tract_onnx` ile, GPU'suz) her karede araba/kamyon/otobüs kutularını çizer.
- **Statik Filtre neden lazım?** Yolun kenarında park etmiş bir araba hep aynı pikselde durur. Sistem birkaç kare boyunca yerinden kımıldamayan kutuları "park etmiş obje" diye işaretleyip eler; böylece **sadece hareket eden gerçek hedefe** odaklanır.

### Durak 4 — Temas Noktası Kestiricisi (`CPE`, `yeni/src/cpe/`)
- **Ne yapar?** YOLO'nun çizdiği dikdörtgen kutunun içindeki görüntüden **12 adet hızlı görüntü özelliği** çıkarır (kutunun konumu/oranı, ön plan renk maskesinin ağırlık merkezi, elips eksenleri, asfalt/zemin rengi olasılığı, örtülme oranı, YOLO güveni) ve küçücük bir ONNX ağına verir.
- **Günlük benzetme:** Arabaya yandan baktığında dikdörtgenin alt-ortası tam lastiğin asfalta değdiği yer olmayabilir. `CPE`, *"Lastik asfalta tam şu `(u_c, v_c)` pikselinde değiyor ve bu tahminimde dikey `±σ_v` piksel kadar emin değilim"* der.

### Durak 5 — Yan-Açı Görünür Genişliği + Otomatik Ufuk Kilidi (`SGPE`, `yeni/src/tracker/dual_depth.rs`, `yeni/src/geometry/sgpe.rs`)
- **Yan-Açı Genişliği (`dW/dt = 0`):** Kırpılmamış tüm tespitlerin ortanca en/boy oranına (`bw / bh`) bakar:
  - Araç önden/arkadan geliyorsa (`bw/bh ≤ 1.45`): normal araç genişliği (`2.06 m`) kullanılır.
  - Araç yandan/çaprazdan geçiyorsa (`bw/bh > 1.45`): genişlik `2.35×` tavanına kadar orantılı büyütülür — ve **tüm yörünge boyunca sabit tutulur** (böylece Kalman hız türevine yapay gürültü eklenmez!).
- **SGPE Ufuk Kilidi:** Kamera eğimi (`pitch`) tam bilinmiyorsa, arabanın yaklaşırken/uzaklaşırken oluşturduğu temas noktalarının izine bakarak *"Bu kamera tam şu derece eğik duruyor"* diye zemin düzlemini kendi kendine kilitler.
  - **Kanıtlı etkisi:** VS13'te `SGPE` kapalıyken zemin tutarlılığı sadece `%18.2` iken, `SGPE` açılınca 400/400 videoda kilitlenip **`%76.2`'ye** (4.2 katına!) çıkar.

### Durak 6 — Çift-Derinlik $\chi^2$ Yalan Dedektörü (`yeni/src/tracker/dual_depth.rs`)
Her karede hedefin kameradan uzaklığını ($Z$) **birbirinden bağımsız iki farklı fizik yoluyla** hesaplarız:
1. **Kutu Boyutu Yolu (Pinhole):** *"2 metrelik araba ekranda 100 piksel görünüyorsa benden 30 metre uzaktadır."* (`Z_pin`). Uzaklaştıkça 1 piksellik hata karesiyle ($Z^2$) büyür!
2. **Zemin Işını Yolu (Ground Ray):** *"Kameram 1.4 metre yüksekteyse ve lastik ekranda şu satırda görünüyorsa, gözümden çıkan ışın asfalta 30.2 metrede çarpar."* (`Z_gnd`).

Sonra **$\chi^2$ (Ki-Kare) Yalan Dedektörü** devreye girer:
- **İkisi birbiriyle uyuşuyorsa:** İkisini belirsizliklerine göre ağırlıklı birleştirir (daha kesin olana daha çok güvenir → çok daha temiz uzaklık!).
- **Uyuşmuyorsa** (örneğin bir top havaya zıpladıysa veya kamera eğimi bozuksa): Zemin yolunu reddeder, sadece kutu yoluna güvenir.
- **Araba ekranın kenarından kesildiyse (`clipped`):** Kutu genişliği yarım kaldığı için kutu yolunu kapatır ve **otomatik olarak zemin ışınına geçer** — böylece kenar geçişlerinde hız patlamaz!

### Durak 7 — Akıllı 3D Kalman Filtresi + Durma Algılayıcı (`ZUPT`, `yeni/src/tracker/mod.rs`)
- **Ne yapar?** Her karede bulduğumuz 3D koordinatları `(X, Y, Z)` alır, titreşimleri ve piksel sıçramalarını fizik yasalarına göre (sabit hızlı hareket modeli) yumuşatır ve anlık 3D hızı (`v_raw`) hesaplar.
- **Neden "Adaptif-$R$"?** Araba uzaktayken 1 piksel oynaması metrelerce sapma demektir; yakındayken santimetre kadardır. Filtremiz ölçüm gürültüsünü ($R$) otomatik olarak $Z^2$ ile büyütür — yani uzaktaki titrek ölçüme az, yakındaki net ölçüme çok güvenir!
- **ZUPT (Sıfır Hız Güncellemesi):** Araba/top tamamen durduğunda 1 piksellik kamera titremesinden "0.5 km/h gidiyor" diye hayalet hız üretmesini önler, ama `5 mm/s` gibi çok yavaş gerçek hareketleri de ezmeden korur.

### Durak 8 — Evrensel Fizik Düzelticisi (`UniversalPhysicsNRC`, `yeni/src/tracker/nrc.rs`, `yeni/src/train/train_universal_nrc.py`)
- **Ne yapar?** Sadece **`273.4 KB`** boyutundaki (veya ultra-hafif `45.3 KB` `Micro-ResMLP`) minik bir yapay zeka ağı, her karede Rust takipçisinden çıkan 14 ham sayıdan kendi içinde **24 boyutsız fizik ipucu** üretir:
  - *Kinematik & Ölçek (6):* Yatay açı, derinlik-hız ilişkisi,
  - *Kalman Belirsizliği (5):* Filtre ne kadar emin, ölçüm tahminden ne kadar saptı?
  - *Optik Akış (4):* Piksel ne yöne ve ne kadar hızlı kayıyor?
  - *Kutu Geometrisi (5):* Kutu ekranın neresinde, en/boy oranı ne?
  - *İz Kalitesi (4):* YOLO güveni, yön değişimi, kaç karedir takip ediliyor?
- **Çıktısı:** İki sayı üretir:
  1. **Yüzdesel düzeltme katsayısı ($\hat{s}$):** $v_{\text{son}} = v_{\text{ham}} \times e^{\hat{s}}$ (örneğin kutu perspektifinden dolayı +%3 fazla ölçüyorsa `× 0.97` yapar).
  2. **Kare ağırlığı ($w$):** Temiz ve oturmuş karelere yüksek, titrek karelere düşük oy hakkı verir. Videonun nihai hızı bu ağırlıklı oyların **medyanı (ortancası)** ile belirlenir.
- **Hızı:** Kare başına sadece **`16.6 mikrosaniye`** (saniyede ~60,000 kare kapasite!).

### Durak 9 — Belirsizlik Hesabı ve "Emin Değilim, Reddet!" Kapısı (`batch_runner.rs`)
- **Ne yapar?** Hız ölçümünün kareler arasındaki tutarlılığından istatistiksel hata payını (`±σ_v`, MAD formülüyle) ve üç bileşenli bir **Güven Skoru (`0–1`)** hesaplar:
  - Yeterli kare sayısı (`%45` ağırlık) + Ortalama YOLO güveni (`%35`) + Zemin tutarlılık oranı (`%20`).
- **Ne işe yarar?** Eğer video çok bulanıksa, araç 2 kare görünüp kaybolduysa veya hız aşırı zıplıyorsa, sistem körü körüne yanlış hız basmak yerine **"Düşük Güven / Reddedildi"** uyarısı verir. Adli veya trafik uygulamalarında en belirsiz `%10–20` kaydı eleyerek geri kalanlarda çok daha yüksek kesinlik sağlanır.

### Durak 10 — Kuş Bakışı Radar Haritası (`IPM BEV`, `yeni/src/video/bev.rs`) ve Çıktı
- **Ne yapar?** İsteğe bağlı olarak yan yana video üretir: Sol tarafta orijinal video + kutu + temas noktası + anlık hız/belirsizlik paneli; sağ tarafta ise arabanın 3D yol üzerindeki konumunu **yukarıdan (kuş bakışı radar gibi)** çizen metrik harita!

---

## 4. Tek Bakışta Nihai Başarı ve Hata Oranlarımız (v4 — %100 Strict Out-of-Fold)

> Aşağıdaki **tüm** sayılar sıfır kopya / sıfır ezber protokolüyle (test edilen video veya araç modeli eğitimde hiç görülmeden) ölçülmüştür.  
> **MAE:** Ortalama sapma | **MAPE:** Ortalama yüzde hata | **Doğruluk:** `100% − MAPE`

| Test Senaryosu (Ne Ölçüyor?) | Ortalama Sapma (MAE) | Tipik Video Sapması | Hata Oranı (MAPE) | Doğruluk (`100 − MAPE`) | Rakip / Karşılaştırma |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **VS13 (`N=400`) — Sıfır Kalibrasyon (`zero-prior-vlm`)**<br>Kamera açısı ve araba markası tamamen gizli; tek kare VLM | `5.66 km/h` | `5.11 km/h` | **`%8.25`** | **`%91.75`** | Su et al. (2026) kalibrasyonsuz: **`%15.0` hata (`%85.0` doğruluk)** — hatayı **%45 azalttık** |
| **VS13 (`N=400`) — Genel Önsel (`class-prior`)**<br>Sabit `2.06 m`, `70°` varsayımı | `5.25 km/h` | `5.05 km/h` | **`%7.70`** | **`%92.30`** | Ham fiziği (`5.35`) anlamlı geçiyor ($p=0.0044$) |
| **VS13 (`N=400`) — Kamera Lens Açısı Belli (`calibrated-cam`)**<br>Gerçek kurulum: araba modeli/genişliği **tamamen gizli** | **`1.13 km/h`** | **`0.83 km/h`** | **`%1.83`** | **`%98.17`** | Cvijetić et al. (2023) derin öğrenme: **`2.76–5.79 km/h`** — **2.4× daha doğru** |
| **VS13 (`N=400`) — Hiç Görülmemiş Araba (`13-Araç LOVO`)**<br>Test edilen araba modeli eğitimde 1 kez bile yok | **`1.78 km/h`** | **`1.35 km/h`** | **`%2.76`** | **`%97.24`** | Hiç tanımadığı arabalarda bile Cvijetić et al.'dan çok daha iyi ($p=7.6\times 10^{-5}$) |
| **VS13 (`N=400`) — Teorik Üst Sınır (`oracle`)**<br>Hem kamera açısı hem fabrika genişliği tam verilirse | **`0.90 km/h`** | **`0.63 km/h`** | **`%1.47`** | **`%98.53`** | Araba genişliğini bilmesek bile tavana sadece **`0.23 km/h`** uzağız |
| **ESP32 Lineer Ray — 5-Fold CV (`5–70 mm/s`)**<br>Mikro hız laboratuvar testi | `0.51 mm/s` | **`0.26 mm/s`** | **`%2.24`** | **`%97.76`** | Klasik toplamsal ağ (`Additive NRC`) burada **`%7.89` hata** yapıyor (3.5× daha kötü) |
| **ESP32 Lineer Ray — Hiç Görmediği Ahşap Zemin**<br>Siyah zeminde eğitilip ahşap masada test edildi | **`0.27 mm/s`** | **`0.15 mm/s`** | **`%0.57`** | **`%99.43`** | `Additive NRC`: `%2.06` (3.6× daha kötü) |
| **ForeSpeed 5 Güvenlik Kamerası (`N=110` tekil akış)**<br>Eufy, Kasa, Lorex, Ring, Swann — Fiziksel geçiş CV | **`1.31 km/h`** | **`0.92 km/h`** | **`%2.70`** | **`%97.30`** | Hiç görmediği kamera markasında (`LOCO`): **`3.17 km/h`** (~`%93.4` doğruluk); tam küme OOF: `1.12 km/h` (`%97.69`) |
| **Gerçek Zamanlı Hız (AMD Ryzen AI 9 HX 370, GPU = 0)** | **3D Motor:** `0.27 ms/kare` | **`3,711 FPS`** | **1080p Toplam:** `17.07 FPS` | **Kalman:** `70.0×` hızlanma | Model boyutu: sadece **`273.4 KB`** (veya ultra-hafif **`45.3 KB`**) |

---

## 5. Proje Klasör Haritası (Neyin Nerede Olduğu)

```text
Goruntu-Isleme-Hiz-Tespiti/
├── yeni/                               # Ana Saf Rust gerçek zamanlı motoru + eğitim kodları
│   ├── src/
│   │   ├── main.rs                     # Tek video çalıştırıcı
│   │   ├── bin/batch_runner.rs         # 4-katmanlı bilimsel kıyaslama & ablasyon motoru
│   │   ├── helper/ask_qwen.rs          # Faz 1: Yerel Qwen3.8 VLM istemcisi + önbellek + boş-yol koruması
│   │   ├── yolo/yolo.rs                # Pure-Rust YOLO26s (tract_onnx) dedektörü
│   │   ├── cpe/                        # Temas noktası (CPE) 12 özellik çıkarıcı + ONNX modeli
│   │   ├── geometry/sgpe.rs            # SGPE v1+v2 otomatik ufuk & kamera eğimi kalibrasyonu
│   │   ├── tracker/
│   │   │   ├── dual_depth.rs           # Çift derinlik χ² kapısı + yan-açı görünür genişlik fiziği
│   │   │   ├── mod.rs                  # Adaptif-R 3D Kalman filtresi + ZUPT
│   │   │   └── nrc.rs                  # UniversalPhysicsNRC ONNX çıkarım motoru (16.6 µs)
│   │   ├── pipeline/mod.rs             # Tüm durakları birleştiren ana boru hattı + tespit önbelleği
│   │   ├── video/                      # FFmpeg okuyucu (sahte 90000 FPS korumalı) + BEV radar çizici
│   │   └── train/train_universal_nrc.py# Leak-free UniversalPhysicsNRC v4 eğitici & 66-modellik deney paketi
├── src/ & tests/                       # Python metroloji, kalibrasyon ve 85 birim testi (%95 kapsam)
├── Hiz_Tespiti_Final_Videolar/         # Kendi ESP32 lineer ray videolarımız ve ESP32 C yazılımları
├── paper/jrtip/                        # Springer Nature JRTIP yayın paketi
│   ├── main.pdf / main.tex             # 22 sayfalık nihai hakemli dergi makalesi
│   ├── cover_letter.pdf                # Editöre kapak mektubu
│   ├── references.bib                  # 20 doğrulanmış akademik kaynak
│   ├── figures/                        # 7 adet 600 DPI vektörel figür (PDF + PNG)
│   └── scripts/                        # Tek kaynaklı metrik konsolidasyonu, OOF değerlendirme & figür üretici
├── paper_experiments/jrtip_v1/         # Tüm deneylerin ham JSON/CSV kayıtları ve ONNX ağırlıkları
└── SISTEM_VE_GELISTIRME_REHBERI.md     # Şu an okuduğun 0'dan 100'e sade Türkçe rehber
```

---

## 6. Sık Sorulan 7 Basit Soru (SSS)

1. **Bu sistem ekran kartı (GPU) olmadan çalışır mı?**  
   **Evet.** Faz 2'nin tamamı saf Rust ile normal işlemcide (CPU) çalışır. 3D hız motorumuz sadece `0.27 ms/kare` (`3,711 FPS`) harcar. 1080p videoda 24 thread CPU ile `17.07 FPS` alınır — standart `10–15 FPS` güvenlik kameralarını GPU olmadan canlı işler. İstenirse sadece YOLO kısmı GPU/TensorRT'ye alınırsa sistem anında `100+ FPS`'e çıkar.

2. **Kamerayı hiç ayarlamazsam (sıfır kalibrasyon) ne kadar doğru ölçer?**  
   Tek karede yerel Qwen3.8 VLM ile **~%91.8 doğruluk** (`%8.25` hata) verir. Bu, literatürdeki en yeni kalibrasyonsuz yöntemin (`%15.0` hata / `%85` doğruluk) hatasını neredeyse yarıya indirmek demektir. Kurulumda 5 karenin medyanını alırsan (`K=5`) en kötü uç hatalar `%21` daha düşer.

3. **Sadece kameranın lens açısını (HFOV) girersem ne olur?**  
   Arabanın markasını, modelini veya genişliğini **hiç bilmeden** doğruluk bir anda **%98.2'ye** (`1.13 km/h` ortalama, `0.83 km/h` tipik sapma) fırlar! Yani `80 km/h` giden arabaya ortalama `79–81 km/h` der.

4. **Arabanın markasını bilmeden nasıl bu kadar doğru ölçüyor?**  
   Çünkü binek otomobillerin ayna dahil genişlikleri birbirine çok yakındır (`~1.96–2.12 m`, sapma sadece `%2`). Asıl büyük farkı kamera lens açısı (`HFOV`) yaratır — bunu makalede hem denklemle hem 400 videoyla ispatladık.

5. **Masadaki `5 mm/s` küçük topta da, otoyoldaki `105 km/h` arabada da aynı yapay zeka mı çalışıyor?**  
   **Evet!** Tek bir `273.4 KB`'lık `UniversalPhysicsNRC` modeli, hızı toplamak yerine **yüzdesel çarptığı** ($v_{\text{son}} = v_{\text{ham}} e^{\hat{s}}$) ve **boyutsız 24 fizik oranı** kullandığı için `5 mm/s`'den `105 km/h`'ye (4 mertebe fark!) tek modelle çalışır.

6. **Neden VS13'te `%100.0` değil de `%98.2` çıkıyor?**  
   Çünkü VS13'te araçların gerçek hız etiketleri araç içi hız sabitleyiciden (`±1 km/h` tam sayı yuvarlama) gelir. Arabanın gerçek fabrika genişliğini bile kopya çekmeden verdiğimiz teorik üst sınırda (`oracle`) bile hata `0.90 km/h` (`%98.53` doğruluk). Yani `%98.17` ile fiziksel sınıra neredeyse dayandık!

7. **VLM (Qwen3.8) masadaki küçük bir topun boyutunu da tek başına bilebilir mi?**  
   **Hayır — bunu makalede dürüstçe raporladık.** Arabaların herkesçe bilinen standart boyutları (`~2 m`) olduğu için VLM yolda çok başarılıdır. Ama üzerinde hiçbir ölçek ipucu olmayan boş bir masadaki `40 mm`'lik bir topu VLM `200 mm` (5 kat büyük) tahmin etti. Bu yüzden standart olmayan özel cisimlerde VLM yerine fiziksel bir referans (bizim ESP32 rayındaki `70 mm` çubuk mesafesi gibi) kullanılmalıdır.
