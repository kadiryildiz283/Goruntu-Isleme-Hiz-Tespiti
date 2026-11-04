1. Kullanıcı yalnızca nesneyi seçer
YOLO class = ball

2. VLM + Segmentasyon
Halı, zemin, duvar, kapı, nesneler ve referans adayları bulunur(a4 kağıdı, standart ölçüsü olan herhangi bir nesne)

3. Automatic Metric Scale Inference
Nesne boyut önselleri


Metric Depth


Zemin geometrisi


Akıllı nokta seçimi


4. Tahmini Metrik Homography
Zemin koordinatları + ölçek belirsizliği

5. YOLO + CPE + Adaptive Kalman
Nesnenin hareketi ve ham hız tahmini

6. NRC
Veriyle öğrenilmiş sistematik hız hatası düzeltmesi

7. Tahmini gerçek hız + belirsizlik
Güvenilirlik yetersizse hız çıktısı reddedilir


SGPE	14 nokta özelliği + nokta kümesi geometrisi	Kalibrasyon adayı ve belirsizlik
AutoScale	Sahne, geometrik ipuçları, boyut önselleri	Metrik ölçek tahmini ve belirsizlik
CPE	12 özellik + maske + kamera geometrisi	Temas noktası düzeltmesi + belirsizlik
NRC	14 hareket/hız özelliği	Hız artık hatası Δv


Benim mimari tercihim
SGPE v1
14 özellik → 3 çıktı

Aday zemin noktasının kalitesi ve konum belirsizliği

SGPE v2
7 küme özelliği

Ön kalibrasyon üzerinden akıllı nokta seçimi ve hız riski optimizasyonu

AutoScale
Olasılıksal ölçek

Gerçek metre ölçeği için referans veya tahmin

CPE
12 özellik + görüntü/geometri

Topun zemin temas noktası ve belirsizliği

NRC
14 özellik → 1 çıktı

Kalman hızının artık hata düzeltmesi





nrc=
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

cpe
1	bbox_cx	YOLO kutusunun yatay merkezi (0–1)
2	bbox_cy	YOLO kutusunun dikey merkezi (0–1)
3	bbox_width	Normalize nesne genişliği
4	bbox_height	Normalize nesne yüksekliği
5	mask_center_x	Segmentasyon maskesinin yatay merkezi
6	mask_center_y	Segmentasyon maskesinin dikey merkezi
7	ellipse_major	Nesnenin silüetinin büyük ekseni
8	ellipse_minor	Nesnenin silüetinin küçük ekseni
9	mask_quality	Segmentasyon kalitesi / güvenilirlik skoru
10	ground_prob	Nesnenin alt bölgesinin zemine ait olma olasılığı
11	occlusion_ratio	Nesnenin örtülme oranının tahmini
12	yolo_conf	YOLO tespit güveni
