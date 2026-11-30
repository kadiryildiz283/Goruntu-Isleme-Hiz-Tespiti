# 0'dan 100'e Monoküler 3D Hız Tespit Sistemi: Nasıl Geliştirdik, Nasıl Çalışıyor?

> **Bu rehber kimin için?**  
> Bu belge, projeyi **hiç teknik formül veya akademik terim bilmeyen birine bile tek seferde anlatacak şekilde**, sıfırdan başlayıp en son haline kadar tüm geliştirme hikayesini ve sistemin çalışma mantığını adım adım, günlük dille açıklar.

---

## 1. Bu Proje Ne İşe Yarar? (En Basit Anlatımla)

Yolda giden bir arabanın hızını ölçmek için normalde **polis radarı, lazer (LiDAR) veya asfaltın altına gömülen metal sensörler** gerekir. Bunlar pahalı ve kurulumu zordur.

Bizim sistemimiz ise **tek bir sıradan kamera** (bir aksiyon kamerası, bir güvenlik/CCTV kamerası, bir trafik üst geçit kamerası ya da masaüstü webcam) kullanarak:
- Tek şeritli ya da **3 şeritli yoğun trafikteki** otomobil, kamyonet, otobüs, motosiklet, bisiklet ve yayaların hızını **km/h** cinsinden (aynı anda hepsini birden!),
- Masaüstünde veya zeminde ilerleyen küçük cisimlerin/robotların hızını **mm/s** cinsinden,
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

### Aşama 7 (95 → 98): Görsel-Çapalı VLM v2 + Olasılıksal `AutoScale` + Sabit Yan-Açı Fiziği
İlk genel denetimde 4 büyük evrensel iyileştirme yaptık:
1. **Sabit-Yörünge Yan-Açı Görünür Genişliği (`dW/dt = 0`):** Güvenlik kameralarında araç yandan geçerken kutu genişliği aracın boyuna uzar. Bunu kare kare değiştirmek Kalman hız türevine yapay hata kattığı için, kırpılmamış karelerin **medyan en/boy oranından** her geçiş için **tek bir sabit etkin genişlik** hesapladık → ForeSpeed ham fizik hatası `19.45 → 17.38 km/h`, VS13 `2.16 → 2.14 km/h` düştü.
2. **Ezberi Kıran Düzenli NRC (`273.4 KB`):** Ağı `d=128` (`460 KB`) yerine daha kompakt ve düzenli `d=96` (`273.4 KB`, **%41 daha hafif**), güçlü ağırlık cezası (`weight_decay = 5e-3`), eğitimde `%2` kutu boyutu gürültüsü (araba şeklini ezberlemesin diye!) ve hafif fizik çekimiyle eğittik.
3. **Çoklu Kare VLM Kurulum Konsensüsü (`K=5`):** Eski tek-kare VLM v1'de `5` etiketsiz karenin medyanı alınınca VLM lens açısı dalgalanması `±4.53° → ±2.43°` düştü ve en kötü `%5` uç hatalar (`P95`) **`15.36 → 12.16 km/h` (`-%21`)** azaldı.
4. **Görsel-Çapalı Çoklu Kare VLM v2 + Saf Rust Olasılıksal `AutoScale` (`yeni/src/geometry/autoscale.rs`):** Kör `t=1.5s` tek karesi yerine tüm klipten `10` aday taranıp hareket enerjisi + YOLO ile hareketli hedef karesi (`0..1000` koordinat cetvelli + `TARGET` kutulu), ikincil sahne karesi ve (küçük hedefte) yakın kırpım tek bir deterministik (`temperature=0`, `think=false`) `Qwen3.8:27B` çağrısıyla analiz edilir. VLM sahnedeki standart nesneleri (şerit, kaldırım, tekerlek, kapı, ayak, A4 vb.) piksel kutusuyla ve `cm` cinsinden işaretler; saf Rust `AutoScale` çözücüsü perspektif derinlik kontrolü + log-ölçek uzayında $\chi^2$ ters-varyans füzyonu ve optik distorsiyon/ufuk tutarlılık kontrolü uygular.

### Aşama 8 (98 → 100): Final Büyük Sıçrama (v5 — Saf Rust `GeoCalib` + `MotionVP` + Çoklu Nesne Takibi + 4. Seviye UTFPR Şehir İçi Trafik)
Sistemi sadece tek araçlı yollardan çıkarıp **zeminde ilerleyen her türlü nesne ve çok şeritli yoğun şehir içi trafik** seviyesine çıkardık:
1. **Saf Rust `GeoCalib` Perspektif Alanı + Kapalı-Form `MotionVP` (`yeni/src/geometry/geocalib.rs`, `yeni/src/tracker/multi.rs`):** Faz 1'e C++ bağımlılığı olmayan saf Rust (`tract_onnx`) **GeoCalib** (ECCV 2024) + 3-parametreli Huber Levenberg–Marquardt çözücüsü eklendi. Boş arka plan karelerinden kamera eğimi (`pitch/roll`) çıkarılır; çoklu paralel hareket izleri varsa **kapalı-form `MotionVP`** ufuk kesişimiyle doğrudan lens açısı (`HFOV`) ve kamera yüksekliği (`h_cam`) çözülür. Bu sayede zoomlu üst geçit kameralarında (`38.3°`) VLM'nin geniş CCTV sanma hatası çözüldü (temiz dikey ipuçlu `subset01_video01` kaydında sıfır kalibrasyonla **`38.8°` HFOV**, `26.4°` pitch ve **`3.74 km/h` ham MAE** — kalibreli kameranın `4.09 km/h` ham hatasını bile geçti!).
2. **Saf Rust Çoklu Nesne ve Çoklu Sınıf Takipçisi (`MultiObjectTracker`, `yeni/src/tracker/multi.rs`):** Tek hedef yerine aynı anda 3 şeritteki otomobil, kamyonet, otobüs, motosiklet (`600 mm`), bisiklet (`550 mm`), yaya (`500 mm`) ve VLM ile ölçeklenmiş özel nesneleri SORT tarzı IoU + merkez mesafesi eşleştirmesi ve `Rayon` paralel 3D çözücüsüyle (**iz başına sadece `0.13 ms`**!) takip eder. Uzun 1080p kayıtlar `48` karelik akış (streaming) paketleriyle sabit bellekte (`1.79 GB` tepe RAM) işlenir.
3. **Alt-Kenar Kırpılma ve Giriş Kalman Sıfırlama Fiziği (`dual_depth.rs`, `tracker/mod.rs`):** Üst geçit kameralarında nesne alt kenardan ekrana girerken temas noktası sensörün dışında kaldığı için sahte sabit `Z_ground` üretilmesi engellendi ve kırpılmadan sonraki ilk tam karede Kalman hız kovaryansı sıfırlandı → UTFPR 1. şerit ham hatası **`22.26 → 6.03 km/h` (`-%72.9`)**, P95 **`20.45 → 6.92 km/h`** düştü.
4. **4-Alanlı Evrensel `UniversalPhysicsNRC v5` (`273.4 KB`, %100 Strict OOF):** ESP32 Ray + VS13 + ForeSpeed + UTFPR + genişletilmiş kimlik önseli (`2,500` örnek, `0.10–45 m`, `3 mm/s–126 km/h`) ile tek bir `273.4 KB` ONNX modeli eğitildi:
   - **UTFPR/Luvizon (`57,460` kare, `884` indüktif döngü geçişi, `854` eşleşme = `%96.6` yakalama):** Kalibreli kamerada Strict 5-Oturum OOF **`1.47 km/h` MAE (`0.99 km/h` medyan, `%3.51` MAPE, `%96.49` doğruluk)**, LOVO **`1.35 km/h` (`%3.28` MAPE)**, bulutlu → sert güneşli günler arası **`1.57 km/h`**, güneşli → bulutlu **`1.47 km/h`**, otomobiller **`1.36 km/h`**, motosikletler `10.35 → 5.45 km/h` (`-%47.4`), sıfır kalibrasyonlu `MotionVP+GeoCalib` OOF **`4.02 km/h`**!
   - **Pozitif Çapraz-Ölçek Transferi:** UTFPR eklenince hiç görmediği ahşap masa hatası **`%0.57 → %0.53` (`0.25 mm/s`)**, VS13 görülmemiş araba (LOVO) **`1.78 → 1.74 km/h`** seviyesine daha da iyileşti!

---

## 3. Sistem 0'dan 100'e Nasıl Çalışıyor? (Bir Video İçeride Neler Yaşar?)

Kameradan gelen bir videonun hız ölçümüne dönüşme yolculuğu **10 net duraktan** oluşur:

```text
[FAZ 1: KURULUMDA SADECE 1 KEZ (t = 0)]
  Örnek Kare(ler) + Boş Arka Plan ──► Yerel VLM v2 (Qwen3.8) + AutoScale + GeoCalib (Pitch/Roll) + MotionVP (HFOV)
                                                                                  │
                                                                                  ▼
[FAZ 2: HER KAREDE GERÇEK ZAMANLI SAF RUST MOTORU (0.27 ms/kare ≈ 3,711 FPS | 0.13 ms/iz)]
  (1) Video Kare Okuma (Sahte 90000 FPS & Ham .h264 FPS Korumalı, 48-Kare Akış Modu)
        │
        ▼
  (2) YOLO26s Nesne Tespiti  ──► (3) SORT Çoklu-Nesne Takibi & Statik Arka Plan Filtresi (Duranları at!)
        │
        ▼
  (4) CPE Temas Noktası      ──► "Nesne zemine tam hangi pikselde değiyor?"
        │
        ▼
  (5) Yörünge Yan-Açı Genişliği (dW/dt = 0) + SGPE Otomatik Ufuk/Eğim Kilidi
        │
        ▼
  (6) Çift-Derinlik χ² Kapısı (Kutu Derinliği ↔ Zemin Işını + alt-kenar kesilme koruması)
        │
        ▼
  (7) Adaptif-R 3D Kalman Filtresi + Giriş Kovaryans Sıfırlama + ZUPT
        │
        ▼
  (8) UniversalPhysicsNRC v5 (273.4 KB) ──► 24 boyutsız fizik ipucu → v_son = v_ham × exp(s)
        │
        ▼
  (9) Belirsizlik & Reddetme Kapısı  ──► Güven skoru + ±hata payı (kötüyse "EMİN DEĞİLİM" de!)
        │
        ▼
 (10) Sonuç: Medyan Hız (km/h veya mm/s) ± Belirsizlik + Kuş Bakışı Radar (IPM BEV)
```

Şimdi bu 10 durağı günlük dille tek tek açalım:

### Durak 1 — Video Okuma, Sahte FPS Koruması ve Akış (Streaming) Modu (`yeni/src/video/mod.rs`, `yeni/src/bin/utfpr_eval.rs`)
- **Ne yapar?** Videoyu FFmpeg ile karelere böler ve iki kare arasındaki gerçek süreyi (`dt = 1 / FPS`) çıkarır. Uzun 1080p trafik kayıtlarını (örneğin 57,460 karelik UTFPR videolarını) tek seferde belleğe yığıp RAM'i patlatmak yerine **`48` karelik küçük paketler halinde akış (streaming)** olarak işler (`1.79 GB` sabit RAM!).
- **Neden önemli?** Hız = Yol / Zaman. Zaman (`dt`) yanlışsa hız komple yanlış çıkar! Bazı ucuz DVR güvenlik kameraları (Swann gibi) dosya başlığına yanlışlıkla `90,000 FPS` yazar; bazı ham `.h264` kayıtların ise zaman etiketi olmadığı için FFmpeg onları yanlışlıkla `25 FPS` sanır (`-%17` hata!). Okuyucumuz gerçek kare hızını (`avg_frame_rate` veya donanım sensör saati `30.15 FPS`) doğrulayarak bu tuzakları engeller.

### Durak 2 (Faz 1, $t=0$) — Görsel-Çapalı VLM v2 + `AutoScale` + Saf Rust `GeoCalib` & `MotionVP` (`ask_qwen.rs`, `autoscale.rs`, `geocalib.rs`, `multi.rs`)
Kamera ilk kurulduğunda **sadece 1 kez** çalışır ve 3 akıllı gözü birleştirir:
1. **Görsel-Çapalı VLM v2 + `AutoScale`:** Videodan 10 aday kare taranır; park halindeki cisimler elenip hareketli hedefin en net göründüğü kareye `0..1000` koordinat cetveli çizilir ve yerel `Qwen3.8:27B` modeline gönderilir (`~6.2 sn`). VLM sahnedeki bilinen nesneleri (şerit, kaldırım, tekerlek, kapı, ayak, A4 kağıt vb.) piksel kutusuyla ve `cm` cinsinden işaretler; saf Rust `AutoScale` çözücüsü bu çapa oranlarından hedef genişliğini (`W`) ve geniş/normal kamera lens açısını (`HFOV`) hesaplar.
2. **Saf Rust `GeoCalib` Perspektif Alanı (`geocalib.rs`):** Araba, motosiklet veya top ayırt etmeden **boş arka plan** karesindeki (zaman-medyanı ile araçsızlaştırılmış) binalara, direklere ve zemin çizgilerine bakıp kameranın yere kaç derece eğik (`pitch`) ve yana yatık (`roll`) durduğunu saf Rust'ta (`<5 ms` Huber-LM çözücüyle) çıkarır.
3. **Kapalı-Form `MotionVP` (`multi.rs`):** Eğer sahnede yan yana paralel hareket eden birden fazla nesne izi varsa (3 şeritli yol gibi), bu izlerin ufukta kesiştiği **kaçış noktasını** bulup `GeoCalib` eğimiyle birleştirerek kameranın zoom/görüş açısını (`HFOV`) ve yerden yüksekliğini (`h_cam`) tek formülle doğrudan çözer!
   - **Örnek kanıt:** Üst geçit kamerasında (`38.3°` zoomlu) tek başına VLM onu geniş CCTV (`95°`) sanırken, `MotionVP + GeoCalib` sıfır kalibrasyonla **`38.8°`** bulup **`3.74 km/h`** ham hata yakaladı!
- **Maliyeti:** Kurulumda tek sefer çalışır; canlı video akışına **0 ms** yük bindirir!

### Durak 3 — YOLO26s Nesne Tespiti + Saf Rust SORT Çoklu-Nesne Takipçisi (`yolo.rs`, `tracker/multi.rs`, `pipeline/mod.rs`)
- **Ne yapar?** `YOLO26s` (Saf Rust `tract_onnx` ile, GPU'suz) her karede ekrandaki tüm nesnelerin kutularını çizer.
- **Çoklu Nesne Takibi (SORT) & Park Filtresi:** Sadece tek bir arabayı değil, **aynı anda tüm şeritlerdeki** otomobil, kamyonet, otobüs, motosiklet, bisiklet, yaya veya özel cisimleri birbirine karıştırmadan ayrı kimliklerle (ID) takip eder. Her sınıf kendi gerçekçi genişlik önselini alır (örn. otomobil `2050 mm`, motosiklet `600 mm`, bisiklet `550 mm`, yaya `500 mm`, özel nesne VLM/`AutoScale` değeri). Birkaç kare yerinden kımıldamayan park halindeki cisimler otomatik elenir; geri kalan tüm izler `Rayon` ile çok çekirdekte paralel çözülür (**iz başına sadece `0.13 milisaniye`**!).

### Durak 4 — Temas Noktası Kestiricisi (`CPE`, `yeni/src/cpe/`)
- **Ne yapar?** YOLO'nun çizdiği dikdörtgen kutunun içindeki görüntüden **12 adet hızlı görüntü özelliği** çıkarır (kutunun konumu/oranı, ön plan renk maskesinin ağırlık merkezi, elips eksenleri, asfalt/zemin rengi olasılığı, örtülme oranı, YOLO güveni) ve küçücük bir ONNX ağına verir.
- **Günlük benzetme:** Nesneye yandan veya yukarıdan baktığında dikdörtgenin alt-ortası tam yere değdiği nokta olmayabilir. `CPE`, *"Bu nesne zemine tam şu `(u_c, v_c)` pikselinde basıyor ve bu tahminimde dikey `±σ_v` piksel kadar emin değilim"* der.

### Durak 5 — Yan-Açı Görünür Genişliği + Otomatik Ufuk Kilidi (`SGPE`, `yeni/src/tracker/dual_depth.rs`, `yeni/src/geometry/sgpe.rs`)
- **Yan-Açı Genişliği (`dW/dt = 0`):** Kırpılmamış tüm tespitlerin ortanca en/boy oranına (`bw / bh`) bakar:
  - Araç önden/arkadan geliyorsa (`bw/bh ≤ 1.45`): normal araç genişliği kullanılır.
  - Araç yandan/çaprazdan geçiyorsa (`bw/bh > 1.45`): genişlik `2.35×` tavanına kadar orantılı büyütülür — ve **tüm yörünge boyunca sabit tutulur** (böylece Kalman hız türevine yapay gürültü eklenmez!). Küçük küresel/özel nesnelere dokunulmaz.
- **SGPE Ufuk Kilidi:** Kamera eğimi (`pitch`) tam bilinmiyorsa, nesnenin yaklaşırken/uzaklaşırken oluşturduğu temas noktalarının izine bakarak *"Bu kamera tam şu derece eğik duruyor"* diye zemin düzlemini kendi kendine kilitler.
  - **Kanıtlı etkisi:** VS13'te `SGPE` kapalıyken zemin tutarlılığı sadece `%18.2` iken, `SGPE` açılınca 400/400 videoda kilitlenip **`%76.2`'ye** (4.2 katına!) çıkar.

### Durak 6 — Çift-Derinlik $\chi^2$ Yalan Dedektörü + Alt-Kenar Koruması (`yeni/src/tracker/dual_depth.rs`)
Her karede hedefin kameradan uzaklığını ($Z$) **birbirinden bağımsız iki farklı fizik yoluyla** hesaplarız:
1. **Kutu Boyutu Yolu (Pinhole):** *"2 metrelik araba ekranda 100 piksel görünüyorsa benden 30 metre uzaktadır."* (`Z_pin`). Uzaklaştıkça 1 piksellik hata karesiyle ($Z^2$) büyür!
2. **Zemin Işını Yolu (Ground Ray):** *"Kameram 1.4 metre yüksekteyse ve zemin temas noktası ekranda şu satırda görünüyorsa, gözümden çıkan ışın zemine 30.2 metrede çarpar."* (`Z_gnd`).

Sonra **$\chi^2$ (Ki-Kare) Yalan Dedektörü** devreye girer:
- **İkisi birbiriyle uyuşuyorsa:** İkisini belirsizliklerine göre ağırlıklı birleştirir (daha kesin olana daha çok güvenir → çok daha temiz uzaklık!).
- **Uyuşmuyorsa** (örneğin bir top havaya zıpladıysa veya kamera eğimi bozuksa): Zemin yolunu reddeder, sadece kutu yoluna güvenir.
- **Sol/Sağ veya Üst kenardan kesildiyse (`clipped`):** Kutu genişliği yarım kaldığı için kutu yolunu kapatır ve **otomatik olarak zemin ışınına geçer**.
- **Alt kenardan kesildiyse (yeni fizik koruması!):** Üst geçit kameralarında araç/nesne ekranın en alt kenarından girerken gerçek tekerlek/taban henüz kamera sensörünün altındadır (ekran dışındadır!). Bu durumda alt kenara yapışan kutudan sahte "sabit duran" zemin derinliği üretilmesini **reddeder** — bu tek koruma UTFPR 1. şerit hatasını **`-%73`** düşürdü!

### Durak 7 — Akıllı 3D Kalman Filtresi + Giriş Kovaryans Sıfırlama + `ZUPT` (`yeni/src/tracker/mod.rs`)
- **Ne yapar?** Her karede bulduğumuz 3D koordinatları `(X, Y, Z)` alır, titreşimleri ve piksel sıçramalarını fizik yasalarına göre (sabit hızlı hareket modeli) yumuşatır ve anlık 3D hızı (`v_raw`) hesaplar.
- **Neden "Adaptif-$R$"?** Nesne uzaktayken 1 piksel oynaması metrelerce sapma demektir; yakındayken santimetre kadardır. Filtremiz ölçüm gürültüsünü ($R$) otomatik olarak $Z^2$ ile büyütür — yani uzaktaki titrek ölçüme az, yakındaki net ölçüme çok güvenir!
- **Giriş Kovaryans Sıfırlama:** Nesne ekran kenarından yarım girip **ilk kez tam olarak kadraja oturduğu karede** Kalman filtresinin kilitlenmiş eski hız hafızasını tazeler; böylece hız saniyesinde doğru değere kilitlenir (gecikme yapmaz).
- **ZUPT (Sıfır Hız Güncellemesi):** Nesne tamamen durduğunda 1 piksellik kamera titremesinden "0.5 km/h gidiyor" diye hayalet hız üretmesini önler, ama `5 mm/s` gibi çok yavaş gerçek hareketleri de ezmeden korur.

### Durak 8 — 4-Alanlı Evrensel Fizik Düzelticisi (`UniversalPhysicsNRC v5`, `tracker/nrc.rs`, `train_universal_nrc.py`)
- **Ne yapar?** Sadece **`273.4 KB`** boyutundaki (veya ultra-hafif `45.3 KB` `Micro-ResMLP`) **tek bir** yapay zeka ağı (ESP32 ray + VS13 + ForeSpeed + UTFPR + `2,500` sentetik geniş aralık [`0.10–45 m`, `3 mm/s–126 km/h`] kimlik önseli ile birlikte eğitilmiş!), her karede Rust takipçisinden çıkan 14 ham sayıdan kendi içinde **24 boyutsız fizik ipucu** üretir:
  - *Kinematik & Ölçek (6):* Yatay açı, derinlik-hız ilişkisi,
  - *Kalman Belirsizliği (5):* Filtre ne kadar emin, ölçüm tahminden ne kadar saptı?
  - *Optik Akış (4):* Piksel ne yöne ve ne kadar hızlı kayıyor?
  - *Kutu Geometrisi (5):* Kutu ekranın neresinde, en/boy oranı ne?
  - *İz Kalitesi (4):* YOLO güveni, yön değişimi, kaç karedir takip ediliyor?
- **Çıktısı:** İki sayı üretir:
  1. **Yüzdesel düzeltme katsayısı ($\hat{s}$):** $v_{\text{son}} = v_{\text{ham}} \times e^{\hat{s}}$ (örneğin kutu perspektifinden dolayı +%3 fazla ölçüyorsa `× 0.97` yapar). Hız `0` ise çıktı da kesinlikle `0` kalır!
  2. **Kare ağırlığı ($w$):** Temiz ve oturmuş karelere yüksek, titrek karelere düşük oy hakkı verir. Videonun/izin nihai hızı bu ağırlıklı oyların **medyanı (ortancası)** ile belirlenir.
- **Hızı:** Kare başına sadece **`16.6 mikrosaniye`** (saniyede ~60,000 kare kapasite!).

### Durak 9 — Belirsizlik Hesabı ve "Emin Değilim, Reddet!" Kapısı (`batch_runner.rs`, `utfpr_eval.rs`)
- **Ne yapar?** Hız ölçümünün kareler arasındaki tutarlılığından istatistiksel hata payını (`±σ_v`, MAD formülüyle) ve üç bileşenli bir **Güven Skoru (`0–1`)** hesaplar:
  - Yeterli kare sayısı (`%45` ağırlık) + Ortalama YOLO güveni (`%35`) + Zemin tutarlılık oranı (`%20`).
- **Ne işe yarar?** Eğer video çok bulanıksa, nesne 2 kare görünüp kaybolduysa veya hız aşırı zıplıyorsa, sistem körü körüne yanlış hız basmak yerine **"Düşük Güven / Reddedildi"** uyarısı verir. Kalibrasyonsuz ve gürültülü CCTV senaryolarında en belirsiz kayıtları eleyerek geri kalanlarda çok daha yüksek kesinlik sağlanır.

### Durak 10 — Kuş Bakışı Radar Haritası (`IPM BEV`, `yeni/src/video/bev.rs`) ve Çıktı
- **Ne yapar?** İsteğe bağlı olarak yan yana video üretir: Sol tarafta orijinal video + kutu(lar) + temas noktası + anlık hız/belirsizlik paneli; sağ tarafta ise nesnelerin 3D zemin üzerindeki konumunu **yukarıdan (kuş bakışı radar gibi)** çizen metrik harita!

---

## 4. Tek Bakışta Nihai Başarı ve Hata Oranlarımız (v5 — 4 Seviye, %100 Strict Out-of-Fold)

> Aşağıdaki **tüm** sayılar tek bir birleşik `273.4 KB` `UniversalPhysicsNRC v5` mimarisiyle, sıfır kopya / sıfır ezber protokolüyle (test edilen video, oturum, gün veya araç modeli eğitimde hiç görülmeden) ölçülmüştür.  
> **MAE:** Ortalama sapma | **MAPE:** Ortalama yüzde hata | **Doğruluk:** `100% − MAPE`

| Test Senaryosu (Ne Ölçüyor?) | Ortalama Sapma (MAE) | Tipik Video Sapması | Hata Oranı (MAPE) | Doğruluk (`100 − MAPE`) | Rakip / Karşılaştırma |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Seviye 1 — ESP32 Lineer Ray 5-Fold CV (`5–70 mm/s`)**<br>Mikro hız laboratuvar testi | **`0.46 mm/s`** | **`0.24 mm/s`** | **`%2.26`** | **`%97.74`** | Toplamsal ağ (`Additive NRC`) burada **`%13.78`** hata yapıyor (**6.1×** kötü) |
| **Seviye 1 — ESP32 Hiç Görmediği Ahşap Zemin**<br>Siyah zeminde eğitilip doğal ahşapta test edildi | **`0.25 mm/s`** | **`0.15 mm/s`** | **`%0.53`** | **`%99.47`** | `Additive NRC`: `%6.53` (**12.3×** daha kötü) |
| **Seviye 2 — VS13 (`N=400`) Sıfır Kalibrasyon (`zero-prior-vlm` v1 — eski 1 kare)**<br>Kör `1.5s` tek kare VLM (taban) | `5.75 km/h` | `4.98 km/h` | `%8.28` | `%91.72` | Su et al. (2026) kalibrasyonsuz: `%15.0` hata |
| **Seviye 2 — VS13 (`N=400`) Sıfır Kalibrasyon (`zero-prior-vlm` v2 + `AutoScale`)**<br>Kamera açısı ve araba markası tamamen gizli (`6.2 sn` kurulum) | **`2.35 km/h`** | **`1.72 km/h`** | **`%3.54`** | **`%96.46`** | Su et al. (`%15.0`) hatasını **%76** düşürdük; Cvijetić et al. (`2.76–5.79`) kamerasız geçildi! |
| **Seviye 2 — VS13 (`N=400`) Genel Önsel (`class-prior`)**<br>Sabit `2.06 m`, `70°` varsayımı | `5.25 km/h` | `4.89 km/h` | `%7.62` | `%92.38` | VLM v2 + `AutoScale` sabit önseli **`2.23×`** geçti |
| **Seviye 2 — VS13 (`N=400`) Kamera Lens Açısı Belli (`calibrated-cam`)**<br>Gerçek kurulum: araba modeli/genişliği **tamamen gizli** | **`1.18 km/h`** | **`0.80 km/h`** | **`%1.92`** | **`%98.08`** | Cvijetić et al. (2023) derin öğrenme: **`2.76–5.79 km/h`** — **2.3× daha doğru** |
| **Seviye 2 — VS13 (`N=400`) Hiç Görülmemiş Araba (`13-Araç LOVO`)**<br>Test edilen araba modeli eğitimde 1 kez bile yok | **`1.74 km/h`** | **`1.39 km/h`** | **`%2.69`** | **`%97.31`** | Hiç tanımadığı arabalarda bile Cvijetić et al.'dan çok daha iyi ($p=6.2\times 10^{-6}$) |
| **Seviye 2 — VS13 (`N=400`) Teorik Üst Sınır (`oracle`)**<br>Hem kamera açısı hem fabrika genişliği tam verilirse | **`0.88 km/h`** | **`0.63 km/h`** | **`%1.43`** | **`%98.57`** | Araba genişliğini bilmesek bile tavana sadece **`0.30 km/h`** uzağız |
| **Seviye 3 — ForeSpeed 5 Güvenlik Kamerası (`N=110` tekil akış)**<br>Eufy, Kasa, Lorex, Ring, Swann — Pass-CV / Sıfır Kalibrasyon VLM v2 | **`1.34 / 1.42 km/h`** | **`0.95 / 1.11 km/h`** | **`%2.78 / %2.92`** | **`%97.22 / %97.08`** | Sıfır-kalibrasyon VLM v2 (`1.42`), eski v1'den (`2.80`) **`-%49.3`** daha doğru; `LOCO`: **`3.70 km/h`** |
| **Seviye 4 — UTFPR/Luvizon 3-Şeritli Şehir İçi (`N=854/884`, `%96.6` yakalama)**<br>57,460 kare, bulutlu+güneşli günler, araba+motosiklet (`calibrated-cam` Joint OOF / LOVO) | **`1.47 / 1.35 km/h`** | **`0.99 / 0.92 km/h`** | **`%3.51 / %3.28`** | **`%96.49 / %96.72`** | Otomobiller **`1.36`**, motosikletler `10.35 → 5.45`, bulutlu↔güneşli günler **`1.57 / 1.47 km/h`**! |
| **Seviye 4 — UTFPR Sıfır Kalibrasyon (`MotionVP + GeoCalib`)**<br>Sıfır kamera kalibrasyonu / sıfır şerit işaretlemesi | **`4.02 km/h`** | **`3.38 km/h`** | **`%8.70`** | **`%91.30`** | Temiz dikey ipuçlu `subset01/video01` kaydında **`3.74 km/h` ham MAE** (`HFOV 38.8°` vs `38.3°`) |
| **Gerçek Zamanlı Hız (AMD Ryzen AI 9 HX 370, GPU = 0)** | **3D Motor:** `0.27 ms/kare` | **Çoklu İz:** `0.13 ms/iz` | **1080p Toplam:** `17.07 FPS` | **Kalman:** `70.0×` hızlanma | Tek model: **`273.4 KB`** (veya ultra-hafif **`45.3 KB`**); akış RAM: `1.79 GB` |

---

## 5. Proje Klasör Haritası (Neyin Nerede Olduğu)

```text
Goruntu-Isleme-Hiz-Tespiti/
├── yeni/                               # Ana Saf Rust gerçek zamanlı motoru + eğitim kodları
│   ├── src/
│   │   ├── main.rs                     # Tek video çalıştırıcı
│   │   ├── bin/batch_runner.rs         # 4-katmanlı bilimsel kıyaslama & ablasyon motoru (VS13 + ForeSpeed)
│   │   ├── bin/utfpr_eval.rs           # Akışlı 3-şeritli çoklu-nesne değerlendirici (UTFPR/Luvizon)
│   │   ├── helper/ask_qwen.rs          # Faz 1: VLM v2 çoklu-kare hareket/YOLO seçici + 0..1000 cetvel + Qwen3.8 + medyan arka plan
│   │   ├── yolo/yolo.rs                # Pure-Rust YOLO26s (tract_onnx) dedektörü
│   │   ├── cpe/                        # Temas noktası (CPE) 12 özellik çıkarıcı + ONNX modeli
│   │   ├── geometry/autoscale.rs       # Faz 1: Olasılıksal log-ölçek AutoScale çapa füzyonu & optik HFOV tutarlılığı
│   │   ├── geometry/geocalib.rs        # Faz 1: Saf Rust GeoCalib (ECCV 2024) perspektif alanı + Huber-LM pitch/roll/HFOV çözücü
│   │   ├── geometry/sgpe.rs            # SGPE v1+v2 otomatik ufuk & kamera eğimi kalibrasyonu
│   │   ├── tracker/
│   │   │   ├── multi.rs                # Saf Rust SORT çoklu-nesne/çoklu-sınıf takipçisi + kapalı-form MotionVP
│   │   │   ├── dual_depth.rs           # Çift derinlik χ² kapısı + yan-açı genişlik + alt-kenar kesilme koruması
│   │   │   ├── mod.rs                  # Adaptif-R 3D Kalman filtresi + giriş kovaryans sıfırlama + ZUPT
│   │   │   └── nrc.rs                  # UniversalPhysicsNRC ONNX çıkarım motoru (16.6 µs)
│   │   ├── pipeline/mod.rs             # Tüm durakları birleştiren ana boru hattı + tespit önbelleği
│   │   ├── video/                      # FFmpeg okuyucu (sahte 90000 FPS korumalı) + BEV radar çizici
│   │   └── train/train_universal_nrc.py# Leak-free UniversalPhysicsNRC v5 eğitici & 4-alanlı deney paketi
├── src/ & tests/                       # Python metroloji, kalibrasyon ve 85 birim testi (%95 kapsam)
├── Hiz_Tespiti_Final_Videolar/         # Kendi ESP32 lineer ray videolarımız ve ESP32 C yazılımları
├── paper/jrtip/                        # Springer Nature JRTIP yayın paketi
│   ├── main.pdf / main.tex             # 26 sayfalık nihai hakemli dergi makalesi
│   ├── cover_letter.pdf                # 1 sayfalık editöre kapak mektubu
│   ├── references.bib                  # 21 doğrulanmış akademik kaynak
│   ├── figures/                        # 8 adet 600 DPI vektörel figür (PDF + PNG)
│   └── scripts/                        # Tek kaynaklı metrik konsolidasyonu, OOF değerlendirme & figür üretici
├── paper_experiments/jrtip_v1/         # Tüm deneylerin ham JSON/CSV kayıtları ve ONNX ağırlıkları
└── SISTEM_VE_GELISTIRME_REHBERI.md     # Şu an okuduğun 0'dan 100'e sade Türkçe rehber
```

---

## 6. Sık Sorulan 7 Basit Soru (SSS)

1. **Bu sistem ekran kartı (GPU) olmadan çalışır mı?**  
   **Evet.** Faz 2'nin tamamı saf Rust ile normal işlemcide (CPU) çalışır. 3D hız motorumuz sadece `0.27 ms/kare` (`3,711 FPS`) harcar; çok şeritli şehir içi trafikte her araç izini sadece **`0.13 ms`**'de çözer. 1080p videoda 24 thread CPU ile `17.07 FPS` alınır — standart `10–15 FPS` güvenlik kameralarını GPU olmadan canlı işler. İstenirse sadece YOLO kısmı GPU/TensorRT'ye alınırsa sistem anında `100+ FPS`'e çıkar.

2. **Kamerayı hiç ayarlamazsam (sıfır kalibrasyon) ne kadar doğru ölçer?**  
   **Görsel-Çapalı VLM v2 + `AutoScale` + `GeoCalib` + `MotionVP`** ile VS13'te **`%96.46` doğruluk** (`2.35 km/h` MAE / `%3.54` hata), 5 farklı güvenlik kamerasında (ForeSpeed) **`%97.08` doğruluk** (`1.42 km/h` MAE / `%2.92` hata), 3 şeritli üst geçit kamerasında (UTFPR) ise **`4.02 km/h` OOF MAE** (temiz dikey ipuçlu `subset01/video01` kaydında **`3.74 km/h` ham MAE**, `HFOV 38.8°` vs `38.3°`) verir. Bu, literatürdeki en yeni kalibrasyonsuz VS13 yönteminin (`%15.0` hata) hatasını **`%76`** düşürür!

3. **Sadece kameranın lens açısını (HFOV) girersem ne olur?**  
   Arabanın markasını, modelini veya genişliğini **hiç bilmeden** VS13'te doğruluk **`%98.08`'e** (`1.18 km/h` MAE, `0.80 km/h` medyan), 3 şeritli yoğun şehir içi UTFPR trafiğinde **`%96.49`'a** (`1.47 km/h` MAE, `0.99 km/h` medyan, `1.35 km/h` LOVO) çıkar!

4. **Arabanın markasını bilmeden nasıl bu kadar doğru ölçüyor?**  
   Çünkü binek otomobillerin ayna dahil genişlikleri birbirine çok yakındır (`~1.96–2.12 m`, sapma sadece `%2`). Asıl büyük farkı kamera lens açısı (`HFOV`) yaratır — bunu makalede hem denklemle hem 400 videoyla ispatladık.

5. **Masadaki `5 mm/s` küçük topta da, 3 şeritli trafikte motosiklet/arabalarda da aynı yapay zeka mı çalışıyor?**  
   **Evet!** Tek bir `273.4 KB`'lık `UniversalPhysicsNRC v5` modeli, hızı toplamak yerine **yüzdesel çarptığı** ($v_{\text{son}} = v_{\text{ham}} e^{\hat{s}}$) ve **boyutsız 24 fizik oranı** kullandığı için `5 mm/s`'den `105 km/h`'ye (4 mertebe fark!) tüm 4 alanda tek modelle çalışır.

6. **Neden VS13'te `%100.0` değil de `%98.1` çıkıyor?**  
   Çünkü VS13'te araçların gerçek hız etiketleri araç içi hız sabitleyiciden (`±1 km/h` tam sayı yuvarlama) gelir. Arabanın gerçek fabrika genişliğini bile kopya çekmeden verdiğimiz teorik üst sınırda (`oracle`) bile hata `0.88 km/h` (`%98.57` doğruluk). Yani `%98.08` ile fiziksel sınıra neredeyse dayandık!

7. **VLM (Qwen3.8) masadaki küçük bir topun boyutunu da tek başına bilebilir mi?**  
   **Hayır — bunu makalede dürüstçe raporladık.** Arabaların herkesçe bilinen standart boyutları (`~2 m`) olduğu için VLM yolda çok başarılıdır. Ama üzerinde hiçbir ölçek ipucu olmayan boş bir masadaki `40 mm`'lik bir topu VLM `200 mm` (5 kat büyük) tahmin etti. Bu yüzden standart olmayan özel cisimlerde VLM yerine fiziksel bir referans (bizim ESP32 rayındaki `70 mm` çubuk mesafesi gibi) veya aynı düzlemde bilinen bir çapa (A4 kağıt, cetvel vb.) kullanılmalıdır.
