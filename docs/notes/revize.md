> bu projeye bakar mısın amacımız aslında genel olarak şu diyelim bir fotoğraf var ve ben bu
  fotoda bir mnesneyi yolo ile tespit edebiliyorum ve bu nesnenin gerçekteki byotunu ve
  kameraya ne kadae uzak biliyorum, diğer başka bir nesneyi de yolo ile biliyorum ama gerçek
  boyutunu veya kameraya olan uzaklığını biliyorum(ikisinden birini kesin biliyorum) bu
  doğrultuda her iki cisminde gerçekçi hız tespitini yapabilmek amaç , ama ben şunuda
  yapabilmek istiyorum. bir nesnenin gerçek boyutunu ve kameraya olan uzaklığını biliyorsam
  diğer cismi yolo ile tespit etmem yetsin istiyorum gerçekb oyutunu ve kameray olan uzaklığı
  bilmek istmeiyorum. yani amaç kısaca şu


  1 => iki nesne belirle, (yolo ile tespit etmek için)
  2 => iki nesneden birinin kesinlikle kameraya olan uzaklığını ve gerçek boyutun bil.
  3 => bu iki nesneyi tespit et yolo ile
  4 => bu iki nesne hakkında çok kaliteli ön yorumlar yakala.
  5 => bu nesnenin her frame de bir hareketini incele ve ortalama hız için framede bir  kalman filtresi ile normalize et.
  5.2.=> ilk önce nrc eğitebilmek için bunları testlerle şu şekilde veri çıkartacağız,
  nesnenin x y z konumları + hareket açısı + hfov değeri + yolo ile tespit edilmiş kutununoklidi + nrcsiz hız tespiti => gerçel hızı
  6 => her framede bir gerçek hızı bul.

1	X_ground	Yatay dünya konumu
2	Z_ground	Derinlik
3	v_raw	Kalman hız tahmini
4	du_dt	Yatay piksel hareketi/s
5	dv_dt	Dikey piksel hareketi/s
6	sigma_position	Konum belirsizliği
7	bbox_width	Normalize kutu genişliği
8	bbox_height	Normalize kutu yüksekliği
9	bottom_y	Normalize zemin temas noktası Y
10	yolo_conf	YOLO güven skoru
11	kalman_innovation	Ölçüm ile Kalman tahmini farkı
12	heading_change	Pencere içindeki yön değişimi
13	track_age	Nesnenin kaç karedir takip edildiği
14	window_dt	Ölçüm penceresinin gerçek süresi


Hedef değişken
1 çıktı

v_real — Referans cihazla ölçülmüş gerçek hız (m/s)



Her bir yaklaşımı GPU gerektirmeyen saf matematiksel ve istatistiksel mikro-kestiricilere
  indirgeyebiliriz:

                         ┌──────────────────────────────────────────────┐
                         │           YOLO 2B Tespiti (B Nesnesi)        │
                         │       [x1, y1, x2, y2, class_id, conf]       │
                         └──────────────────────┬───────────────────────┘
                                                │
            ┌───────────────────────────────────┼───────────────────────────────────┐
            ▼                                   ▼                                   ▼
    ┌───────────────────────┐       ┌───────────────────────┐       ┌───────────────────────┐
    │ 1. Zemin Işın Kesişimi│       │ 2. Sınıf Önseli (CAD) │       │ 3. 2B'den 3B Geometri │
    │ (Ground Ray-Casting)  │       │ (Class Size Prior)    │       │ (Aspect Ratio & Yaw)  │
    │  Z_ground (~0.001 ms) │       │  Z_prior (~0.001 ms)  │       │  W_eff (~0.001 ms)    │
    └───────────┬───────────┘       └───────────┬───────────┘       └───────────┬───────────┘
                │                               │                               │
                └───────────────────────┬───────┴───────────────────────────────┘
                                        ▼
    ┌───────────────────────────────────────────────────────────────────────────────────────┐
    │ 4. NRC / Bayesyen Optimal Füzyon (Projenizdeki Ultra-Hafif MLP: < 0.05 ms)            │
    │                       Z_fused = f(Z_ground, Z_prior, AR, y_norm, conf)                │
    └───────────────────────────────────┬───────────────────────────────────────────────────┘
                                        ▼
    ┌───────────────────────────────────────────────────────────────────────────────────────┐
    │ 3B Kalman Filtresi (Mevcut Joseph Formu) -> [X, Y, Z, Vx, Vy, Vz]                     │
    └───────────────────────────────────────────────────────────────────────────────────────┘
  ──────
  ### 1. Mikro-Bileşenlerin Matematiksel Detayı

  #### İpucu 1: Zemin Düzlemi Işın Kesişimi (Z_{ground}) — Maliyet: ~0.001 ms

  A nesnesi sayesinde kameranın zemine olan optik yüksekliği (h_{cam}) ve zemin eğimi
  bellidir. B nesnesinin taban orta noktası (u, v_{bottom}) zeminle kesiştirilir:

               f  · h
                y    cam
    Z       = ────────────
     ground   v       - c
               bottom    y

  • Avantajı: B'nin boyutu hiç bilinmese dahi kusursuz bir derinlik tahmini sunar.

  #### İpucu 2: Sınıf Bazlı İstatistiksel Önsel (Zₚᵣᵢₒᵣ) — Maliyet: ~0.001 ms

  YOLO zaten nesnenin sınıfını (car, truck, bus, person) verir. Standart bir sözlükten
  (Lookup Table) beklenen ortalama genişlik (Wₘₑₐₙ) çekilir:

             fₓ · Wₘₑₐₙ
    Zₚᵣᵢₒᵣ = ──────────
                wₚₓ

  #### İpucu 3: 2B Kutu Oranından 3B Geometri Çıkarımı (W_{eff}) — Maliyet: ~0.001 ms

  Bir araç kameraya tam karşıdan bakarken genişliği W ≈ 1.8 m görünür. Ancak araç viraj alıp
  yana dönerse kutu genişliği aracın boyunu (L ≈ 4.5 m) yansıtmaya başlar.

  • Kutu en-boy oranı (AR = wₚₓ/hₚₓ) ve hareket yönü, aracın dönme açısını (yaw) ele verir.
  • Efektif genişlik: W_{eff} = W cos(θ) + L sin(θ) şeklinde düzeltilir.

  #### İpucu 4: Projenizdeki NRC (Neural Residual Calibrator) ile Optimal Füzyon — Maliyet: <
  0.05 ms

  Elinizde artık aynı nesne için 2 farklı derinlik adayı (Z_{ground} ve Zₚᵣᵢₒᵣ) ve bunlara
  ait geometrik ipuçları (AR, yₙₒᵣₘ, conf) var.

  Burada iki yöntemden birini seçebilirsiniz:
  ──────
  ### 2. İki Farklı Kompakt Birleştirme Yolu

  #### Seçenek A: Bayesyen / Varyans Ağırlıklı Birleşim (Saf Matematik, 1 Satır Kod)

  Her yöntemin güvenilir olduğu bir bölge vardır (örneğin ufuk çizgisine yakınken zemin
  kesişimi hassaslaşır, yakındayken sınıf boyutu daha kararlıdır). İki tahmin varyanslarına
  göre ağırlıklandırılır:

           Z
            ground   Zₚᵣᵢₒᵣ
           ─────── + ───────
            2        σₚᵣᵢₒᵣ²
           σ
            ground
    Zₒₚₜ = ─────────────────
              1         1
           ─────── + ───────
            2        σₚᵣᵢₒᵣ²
           σ
            ground

  • Kod maliyeti: 2 çarpma, 1 bölme. Sıfır kütüphane bağımlılığı.

  #### Seçenek B: Projenizdeki NRC'yi "NRC-Fusion" Modeline Genişletmek (Önerilen)

  Mevcut features.py dosyanızdaki NRCFeatures sözleşmesini 5 girdiden 7 girdiye
  genişletirsiniz:

                                                     T
    𝐱 = ⎡v   , wₚₓ, yₙₒᵣₘ, AR, conf, Z      , Zₚᵣᵢₒᵣ⎤
        ⎣ raw                         ground        ⎦

  Mevcut model.py içerisindeki 4 katmanlı mikro MLP (NumPy tabanlı), bu iki derinlik
  arasındaki sapmayı ve perspektif hatalarını öğrenerek tek bir matris çarpımıyla anında
  düzeltilmiş derinlik/hız artık değerini (Δv) verir:

  • Çalışma süresi: CPU üzerinde 0.03 - 0.05 milisaniye.
  ──────
  ### 3. Zaman Boyutunda Filtreleme: 3B Kalman Filtresi

  Tek bir karedeki anlık dalgalanmaları yok etmek için projenizdeki kalman.py (6 durumlu
  sabit hızlı Kalman filtresi) devreye girer:

  • Füzyondan çıkan (X, Y, Z) konumu Kalman filtresine ölçüm olarak verilir.
  • Kalman filtresi konumdaki titremeleri sönümler ve türetilmiş ivme/hız bileşenlerini (Vₓ,
  V_y, V_z) pürüzsüzleştirir.
  ──────
  ### Özet ve Kazanım

   Yöntem                  │ Doğruluk      │ CPU İşlem Süresi     │ Ek Donanım / GPU İhtiya…
  ─────────────────────────┼───────────────┼──────────────────────┼──────────────────────────
   Ağır Derinlik Modelleri │ Çok Yüksek    │ 80 - 200 ms          │ Güçlü GPU Şart
   (Depth Anything + 3D    │               │                      │
   BBox)                   │               │                      │
   Önerilen Hafif          │ Çok Yüksek    │ < 0.1 ms (10.000+    │ Sıfır (Saf CPU /
   Geometrik Füzyon (Zemin │ (~%95-98)     │ FPS kapasitesi)      │ Raspberry Pi bile
   + Önsel + NRC + Kalman) │               │                      │ yeterli)

  Bu mimari sayesinde B cisminin boyutunu ve mesafesini önceden bilmeden, A referansından
  kalibre edilen zemin ve optik parametrelerle gerçek zamanlı ve son derece hassas hız
  tespiti yapabilirsiniz.

  Bu senaryo için artık çok daha net bir mimari önerebilirim. Sabit kamera + aynı düz zeminde hareket eden nesneler, senin istediğin NRC sistemini geliştirmek için oldukça elverişli bir ortam.

Ben olsam sistemi GeoSpeed-NRC olarak tasarlardım: Önce saf matematikle nesnelerin metre cinsinden konumunu ve hızını hesaplayan bir çekirdek, ardından gerçek ölçümlerle eğitilerek bu tahminin hatalarını azaltan küçük bir yapay zekâ modeli.

En önemli kararım şu olurdu:

NRC'ye nesnelerin gerçek boyutunu tahmin ettirmeye çalışmazdım. Doğrudan konum ve hız hesaplamasındaki hatayı öğretirdim.

## 1. Önerdiğim nihai mimari

Sabit Kamera — 30/60 FPS

Kalibrasyon ve zaman damgaları

YOLO + ByteTrack / BoT-SORT

Her nesneye kalıcı track_id atanır

Ground-Plane Homography

Piksel (u, v) → Gerçek konum (X, Z), metre

2B Kalman Filtresi

[X, Z, Vx, Vz] — her karede güncelleme

NRC — Neural Residual Calibrator

Son 10 karenin hareket özelliklerinden hız hatasını düzeltir

Düzeltilmiş Hız

km/sa + belirsizlik + kalite durumu

Bu mimarinin avantajı, NRC'yi kapattığında bile sistemin çalışmaya devam etmesi. NRC yalnızca doğruluğu artırabiliyorsa devreye girer.

## 2. Temel matematik: İkinci nesnenin boyutunu bilmemize gerek yok

Burada Homography kullanmamızı öneriyorum.

Kamera sabit olduğu için görüntü ile zemin arasında tek bir dönüşüm matrisi oluşturabiliriz:

\\[ \begin{bmatrix} X'\\\Z'\\\w'\end{bmatrix} = H\begin{bmatrix}u\\\v\\\1\end{bmatrix} \\]

Ardından:

\\[ X=\frac{X'}{w'},\qquad Z=\frac{Z'}{w'} \\]

Burada:

- `u, v`: YOLO ile bulunan nesnenin zemine temas noktası
- `X, Z`: Nesnenin zemindeki gerçek konumu (metre)
- `H`: Kameraya özel 3×3 dönüşüm matrisi

Bu yaklaşımın sabit kameralı araç hız ölçümünde kullanıldığı akademik çalışmalar da bulunuyor.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://isprs-annals.copernicus.org\&sz=32)

isprs-annals.copernicus.org+1

 Yöntem               | Gereken bilgi                                              | Tercihim       |
| -------------------- | ---------------------------------------------------------- | -------------- |
| Zemin homography     | Zeminde gerçek koordinatları bilinen en az 4 uygun nokta   | Birinci tercih |

- A için boyut bilgisi kullanılabilir.
- B için boyut bilgisi gerekmez.
- C, D ve diğer nesneler için de boyut bilgisi gerekmez.

Yeter ki nesneler kalibre ettiğimiz aynı düz zeminde olsun, zemine temas noktaları doğru tespit edilsin ve kameranın konumu değişmesin.

## 3. NRC için hangi 6 girdiyi seçerdim?

Senin ilk önerin şuydu:

```
NRC(    x, y, z,    hfov,    kalman_hizi,    yolo_oklid_mesafesi) -> gercek_hiz
```

Ben bunu değiştirirdim. Çünkü nesneler aynı düz zeminde olduğundan dünya koordinatlarındaki yükseklik (`Y=0`) sabit. Sabit kamerada HFOV da değişmiyor. Dolayısıyla bu iki özellik bir kameraya özel modelde öğrenmeye pek katkı sağlamaz.

### İlk deney: 6 giriş, 1 çıkış

| # | Özellik          | Açıklama                                   |
| - | ---------------- | ------------------------------------------ |
| 1 | `X_ground`       | Nesnenin yatay konumu (m)                  |
| 2 | `Z_ground`       | Nesnenin uzaklığı (m)                      |
| 3 | `v_raw`          | Kalman ile bulunan hız (m/s)               |
| 4 | `du_dt`          | Yatay piksel hızı (px/s)                   |
| 5 | `dv_dt`          | Dikey piksel hızı (px/s)                   |
| 6 | `sigma_position` | Geometrik konumun tahmini belirsizliği (m) |

Çıktı:

\\[ NRC(\mathbf{x})=\Delta v \\]

\\[ v\_{final}=\max(0,v\_{raw}+\Delta v) \\]

Burada `sigma_position` için tek sayı kullanmak başlangıç açısından yeterli olabilir. Daha gelişmiş modelde yatay ve derinlik belirsizliklerini ayrı tutarız.

YOLO Öklid mesafesini neden iki bileşene ayırdım?

Çünkü 10 piksel sağa hareket ile 10 piksel aşağı hareket matematiksel olarak aynı Öklid mesafesine sahip olsa bile perspektif dönüşümünden sonra metre cinsinden farklı hareketler oluşturabilir.

## 4. Benim üretim için tercih edeceğim NRC: 14 giriş

6 girdili modeli mutlaka deneyelim. Ama bundan daha kaliteli bir model kuracaksam aşağıdaki 14 özelliği kullanırım.

NRC v2 — Feature Set

14 → 1

| 1  | `X_ground`          | Yatay dünya konumu                  |
| -- | ------------------- | ----------------------------------- |
| 2  | `Z_ground`          | Derinlik                            |
| 3  | `v_raw`             | Kalman hız tahmini                  |
| 4  | `du_dt`             | Yatay piksel hareketi/s             |
| 5  | `dv_dt`             | Dikey piksel hareketi/s             |
| 6  | `sigma_position`    | Konum belirsizliği                  |
| 7  | `bbox_width`        | Normalize kutu genişliği            |
| 8  | `bbox_height`       | Normalize kutu yüksekliği           |
| 9  | `bottom_y`          | Normalize zemin temas noktası Y     |
| 10 | `yolo_conf`         | YOLO güven skoru                    |
| 11 | `kalman_innovation` | Ölçüm ile Kalman tahmini farkı      |
| 12 | `heading_change`    | Pencere içindeki yön değişimi       |
| 13 | `track_age`         | Nesnenin kaç karedir takip edildiği |
| 14 | `window_dt`         | Ölçüm penceresinin gerçek süresi    |

Tüm özellikler aynı 10 karelik ölçüm penceresinin bitiş anında hesaplanır. Gerektiğinde ortalama ve oynaklık istatistikleri kullanılır.

Bu özelliklerden hangilerinin gerçekten fayda sağladığını eğitimden sonra özellik çıkarma (ablation) deneyleriyle ölçeriz. Daha fazla girdi otomatik olarak daha iyi sonuç demek değil.

### Neden özellikle Kalman innovation?

Bence NRC için en değerli ek bilgilerden biri.

Kalman bir nesnenin yeni konumunu tahmin ediyor. YOLO'dan gelen gerçek ölçüm bu tahminden çok farklıysa:

- Nesne aniden yön değiştirmiş olabilir.
- YOLO kutusu kaymış olabilir.
- Nesne kısmen kapanmış olabilir.
- Tracking yanlış nesneye geçmiş olabilir.

NRC, bu değişimin hız tahminine ne kadar güvenebileceğimizi öğrenmek için yararlı bir sinyal elde eder. Ancak çok büyük sapmalarda tahmin yapmaya zorlamak yerine ölçümü güvenilmez olarak işaretlemeliyiz.

### A. Frame-level veriler

Her nesne, her karede ayrı bir kayıt oluşturur.

| Alan           | Örnek                |
| -------------- | -------------------- |
| `camera_id`    | CAM_01               |
| `session_id`   | TEST_001             |
| `track_id`     | OBJ_42               |
| `frame_id`     | 120                  |
| `timestamp_ms` | 4000                 |
| `bbox`         | [420, 180, 510, 260] |
| `footpoint_u`  | 465                  |
| `footpoint_v`  | 260                  |
| `X_ground`     | 3.21 m               |
| `Z_ground`     | 18.45 m              |
| `kalman_vx`    | 2.40 m/s             |
| `kalman_vz`    | 8.15 m/s             |
| `yolo_conf`    | 0.96                 |

Buradaki sayılar örnektir.

### B. NRC training-level veriler
Örnek:

```
X_ground,Z_ground,v_raw,du_dt,dv_dt,sigma_position,bbox_width,bbox_height,bottom_y,yolo_conf,kalman_innovation,heading_change,track_age,window_dt,delta_v
3.21,18.45,8.50,44.2,125.4,0.13,0.0469,0.0741,0.2407,0.96,0.18,0.012,120,0.333,0.40

## Nihai mühendislik kararım

Önerdiğim çekirdek

Homography + 2B Kalman

Öğrenme yöntemi

NRC Residual

14 giriş / 1 çıkış

Filtreleme

Her kare

Hız çıktısı

Her 10 kare
