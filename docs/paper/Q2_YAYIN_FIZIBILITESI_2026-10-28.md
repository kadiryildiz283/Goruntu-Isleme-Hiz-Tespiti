**Q2 yayın fizibilitesi — kaynak kod ve deney tasarımı değerlendirmesi**  
**Tarih:** 28 Ekim 2026

Bu projeden Q2 hedefli bir çalışma geliştirilebilir. Mevcut kanıtlar gönderime hazır bir araştırma göstermiyor. Güçlü taraf, modüler yazılım ve kontrol edilebilir hareket düzeneği; eksikler ise bağımsız referans ölçümü, zaman eşleştirmesi, deneysel sonuçlar ve literatüre göre gösterilmiş katkı. Kabul olasılığına güvenilir bir yüzde vermek mümkün değil.

Q2, derginin belirli yıl ve konu kategorisindeki sıralamasıdır. Dergi seçilirken kurumun istediği indeks ve JIF/SJR gibi sıralama ölçütü netleştirilmelidir; bu rapor hiçbir derginin güncel Q2 statüsünü doğrulanmış kabul etmez. [JCR tanımları](https://journalcitationreports.zendesk.com/hc/en-gb/articles/28351666061457-Glossary).

**İncelemenin dayanağı ve sınırları.** Aktif `src/`, `scripts/`, `firmware/`, testler, önceki değerlendirmeler, hız profili notları ve `docs/Proje.pptx` metni incelendi. GitNexus kayıtlarında bu depo bulunmadığı için kaynak kod doğrudan okundu. Gerçek donanım çalıştırılmadı; videolarda gerçek dedektör ile uçtan uca doğruluk deneyi yapılmadı. Arşivde videolar ve eski denemeler mevcut. Yerel taramada test fixture'ı dışında düzenlenmiş JSONL/CSV/NPZ deney verisi, NRC eğitim betiği veya tekrarlanabilir sonuç tablosu bulunmadı. Bu, başka yerde veri olmadığı anlamına gelmez.

Çalıştırılan kontroller:

| Kontrol | Sonuç | Neyi gösterir? |
|---|---|---|
| `.venv/bin/python -m pytest --cov --cov-report=term-missing` | 80 test geçti; kapsam %96,58 | Test edilen kod davranışlarını |
| `.venv/bin/ruff check .` | Başarılı | Lint kurallarına uyumu |
| `.venv/bin/mypy` | 36 kaynak dosyada hata yok | Statik tip tutarlılığını |
| `.venv/bin/python -m compileall -q src scripts tests` | Başarılı | Python sözdizimini |

Kapsam oranı `pyproject.toml` kapsam dışı bırakmalarına tabidir; CLI, GUI ve firmware'in tamamını içermez. Testlerin geçmesi fiziksel ölçüm doğruluğunu veya NRC'nin doğruluğu artırdığını kanıtlamaz. Özellikle sentetik geometri testinde veri üretimi ve kestirim aynı pinhole modeline dayanır. Bu yararlı bir tutarlılık kontrolüdür; lens, poz, zamanlama ve gerçek tespit hatalarını sınamaz.

**Yayın açısından güçlü taraflar.** Geometri, tespit, takip, Kalman filtresi, telemetri ve artık öğrenme ayrılmış. Bu, aynı kayıt üzerinde adil karşılaştırma kurmayı kolaylaştırır. Kontrollü kızak; durma, ivmelenme ve yön değiştirme gibi durumları tekrarlamaya elverişli. Modelin küçük olması işlem maliyeti/doğruluk karşılaştırmasını mümkün kılar. Bunlar araştırmayı yürütmek için değerli altyapıdır; tek başlarına özgünlük iddiası değildir.

**Öncelikli bulgular ve etkileri.**

| Öncelik | Kodda görülen durum | Araştırma açısından sonuç ve öneri |
|---|---|---|
| P0 | `firmware/src/main.cpp:127` konum için `stepper.currentPosition()` gönderiyor | Adım sayacı bağımsız fiziksel ölçüm değildir. Kızak hareketini uygun bir harici referansla doğrula; adım kaybı, geri boşluk, vida ilerlemesi ve zaman belirsizliğini ölç. |
| P0 | `firmware/src/main.cpp:122` telemetri aralığı 2000 ms | Yalnız 0,5 Hz durum kaydı var. İvmelenme ve dönüşler aralık ortalamasına karışıyor. Örneklemeyi hareket bant genişliğine göre seç; başlangıç için 50–100 Hz denenip motor darbe zamanlaması ve seri yükü ölçülebilir. |
| P0 | `scripts/collect_dataset.py:47` iki konumun mutlak farkını süreye bölüyor | Hesap, aralık içindeki net yer değiştirme büyüklüğünü verir. Arada yön değişimi varsa kat edilen yolu ve anlık sürati temsil etmez. Yön değişimi olayında zaman/konum da yok. |
| P0 | `scripts/collect_dataset.py:175` kare zamanı `frame_idx / fps`; sabit ofset var | Gerçek PTS/yakalama zamanı, saat kayması ve senkron doğrulaması yok. İlk karenin zaman başlangıcı da açıklanmalı. Kamera ve MCU için ortak olaylar veya tetik kullan; gerekiyorsa `t_video = a*t_mcu + b` dönüşümünü ölç. |
| P0 | `config.py:31` HFOV=85° açıkça ölçülmemiş varsayılan; veri toplama bunu kullanıyor | Gerçek kamera kalibrasyonu gerekli. `fx, fy, cx, cy`, distorsiyon, çözünürlük ve odak ayarlarını deney kimliğiyle sakla. Veri toplama betiğine kalibrasyon ve gerçek hedef boyutu girdisi ekle. |
| P0 | `nrc/model.py:38` bulunamayan ağırlık dosyası rastgele başlangıca düşüyor | Eksik dosyada açık hata ver; üretim çıkarımında eğitimli model zorunlu olsun. Başlangıç ağırlıklarıyla elde edilen sonuçlara kalibrasyon sonucu denmemeli. |
| P1 | `detector.py:69` kutu koordinatlarını tamsayıya dönüştürüyor | Alt piksel bilgisi kayboluyor. Geometri ve takipte float koordinatları koru; çizim sırasında tamsayıya çevir. Kazancı deneyle ölç. |
| P1 | `filters/kalman.py:30` ölçüm standart sapması 0,8 m ve `R` sabit/izotropik | 20 cm kızak ve uzaklığa bağlı görüntü gürültüsü için gerekçesi gösterilmemiş. Kalibrasyon verisiyle ayarla; optik hata yayılımından kovaryans üreten sürümü karşılaştır. |
| P1 | Firmware hareket mesafesi 200 mm; Python ve başlık dosyası 500 mm | Ortak konfigürasyon ve gerçek firmware kaynağına bakan sözleşme testi gerekli. Mevcut test yalnız başlık dosyasını Python protokolüyle karşılaştırıyor; `main.cpp` bu başlığı kullanmıyor. |
| P1 | NRC için eğitim, normalizasyon, veri bölme ve benchmark akışı yok | Eğitim/veri/model sürümlerini ve kullanılan ham hız filtresini kaydet. Normalizasyonu sadece eğitim bölmesinden öğren. |
| P1 | Veri kümesi her geçerli tespiti aynı kızak hızıyla eşliyor | Hedef sınıfı/ROI/track eşleştirmesi zorunlu olmalı. Sahnede başka hareketli nesne varsa yanlış etiket üretilir. |
| P1 | İlk takipte hız 0; sonlu farklar arada önceki hızı tutuyor | Başlangıç ve eski hız değerlerini geçerli anlık ölçümden ayır. Ham, Kalman ve referans hızın zaman penceresini/ölçülen büyüklüğünü eşleştir. |

AccelStepper belgeleri denetimin açık çevrim olduğunu ve motor durakladığında gerçek konumun bilinmediğini açıklar. 400 adım/mm, nominal 2,5 µm/adım demektir; aynı doğrulukta mekanik konum veya hız ölçüldüğünü göstermez. Referans belirsizliği ayrıca değerlendirilmelidir. [AccelStepper](https://www.airspayce.com/mikem/arduino/AccelStepper/classAccelStepper.html), [BIPM ölçüm belirsizliği rehberleri](https://www.bipm.org/en/web/guest/publications/guides).

**Hız profili notlarında hesap hatası var.** Mevcut firmware'de dönüş mesafesi 80.000 adım, ivme 2.500 adım/s². Durarak başlayıp durarak biten ideal simetrik profilde erişilebilen tepe hız:

`v_peak = min(v_set, sqrt(a * L)) = min(v_set, 14142,14) adım/s`

Bu, nominal dönüşümle **35,36 mm/s** eder. Daha yüksek hız ayarı fiziksel olarak o hıza ulaşıldığı anlamına gelmez. Hesap, sürekli zamanlı ideal profil içindir; gerçek motor performansı ayrıca ölçülmelidir.

| Dönüş hız ayarı (adım/s) | İdeal tepe hız (mm/s) | İdeal hareket süresi (s) |
|---:|---:|---:|
| 9.000 | 22,50 | 12,49 |
| 12.000 | 30,00 | 11,47 |
| 15.000 | 35,36 | 11,31 |
| 18.000 | 35,36 | 11,31 |
| 24.000 | 35,36 | 11,31 |

`HIZ_PROFILI_NOTLARI.md` içindeki bazı süreler ve yüksek hızların erişildiği izlenimi düzeltilmeli. Ayrı hız koşulları, ayarlanan maksimum değere göre değil bağımsız olarak ölçülen profile göre tanımlanmalı. Gidişin hep aynı, dönüşün giderek hızlı olması da yön/hız/zaman değişkenlerini birbirine bağlar; deney sırası dengelenmeli ve mümkün olduğunda rastgeleleştirilmeli.

**İki sayısal kontrol.** Bunlar gerçek kamera başarımı ölçümleri değil; mevcut kodun davranışı ve matematiksel duyarlılık kontrolleridir.

- NRC'ye olmayan bir ağırlık yolu ve `[0.015, 200, 0.5, 1.0, 0.9]` girdisi verildiğinde artık çıktı yaklaşık `-0.01696 m/s`, düzeltilmiş hız `0 m/s` oldu. Eğitim yapılmadan nominal `15 mm/s` giriş tamamen silinebiliyor.
- 1280 piksel, 85° HFOV, 18,5 cm hedef ve 2 m derinlik varsayımıyla genişlik yaklaşık 64,61 pikseldir. Genişliğe 1 piksel eklemek derinlikte yaklaşık 30,49 mm değişim yaratır. 30 FPS ve beş kare aralığında bu değişim yaklaşık 182,9 mm/s büyüklüğünde sahte eksenel hız üretebilir; firmware'deki 15 mm/s gidiş hızından büyüktür. Bu örnek her karede böyle hata oluştuğu iddiası değildir.

**Geometrinin geçerlilik alanı açık yazılmalı.** `Z=fW/w`, uygun hedef geometrisi ve görünür genişlik varsayımlarına dayanır. Eğik bir plakanın görünür genişliği, örtülmüş kutu veya aracın poz değişimi gerçek derinlik değişimiyle karışabilir. Küre için de yakın mesafede silüet çapı ve merkez izdüşümü, düzlemsel hedef yaklaşımından farklılaşır. Top deneyinden plakaya geçiş yalnız boyut sabitini değiştirerek doğrulanmış olmaz. Tek eksenli kızak, farklı kamera açılarında test edilse bile genel üç boyutlu hareket doğrulaması değildir.

**Literatür karşısındaki durum.** Hedefli tarama, genel mimarinin olgun bir alanda bulunduğunu gösteriyor; kapsamlı bir sistematik literatür taraması yapılmış sayılmamalı.

| Çalışma | Bu proje için anlamı |
|---|---|
| [Sochor ve ark., BrnoCompSpeed, 2018](https://arxiv.org/abs/1702.06441) | Özgün makale 18 video, altı konum ve 20.865 araç örneği bildiriyor; hız referansı LiDAR kullanan optik kapılardan, ek doğrulama GPS izlerinden geliyor. Bağımsız referans ve farklı sahneler beklenen kanıt düzeyini gösteriyor. |
| [Revaud ve Humenberger, ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Revaud_Robust_Automatic_Monocular_Vehicle_Speed_Estimation_for_Traffic_Surveillance_ICCV_2021_paper.html) | Hazır dedektör çıktılarıyla geometrik ve öğrenilmiş kalibrasyonu ele alıyor; birden fazla benchmark üzerinde değerlendiriyor. Geometri ile öğrenmeyi birleştirmek başlı başına yeni değil. |
| [Lian ve ark., Scientific Reports, 2025](https://www.nature.com/articles/s41598-025-87077-6) | Monoküler kalibrasyon/konumlandırmayı YOLOv7 ve DeepSORT ile birleştiriyor; güvene bağlı uyarlanabilir Kalman yaklaşımı da kullanıyor. Sadece YOLO veya filtre sürümünü değiştirmek zayıf bir katkı olur. |

NRC'nin beş girdili MLP olması veya artık hatayı öğrenmesi tek başına yenilik kanıtı değildir. Fizik modelinden gelen girdiler kullanılması da tek başına PINN tanımı için yeterli değildir. Mevcut çalışma, fizik tabanlı kestirim üzerine öğrenilmiş artık düzeltmesi olarak daha dar ve doğru tanımlanabilir. İncelenen eski raporlardaki “kesin kabul”, “makalelerin %80'i”, “mikron doğruluğunda mutlak referans” ve boyutsuzlaştırmayla otomatik trafik eşdeğerliği iddiaları için kanıt bulunmadı.

**Önerilen araştırma sorusu.** “Görüntüden türetilen ölçüm belirsizliğini kullanan hız kestirimi, farklı mesafe ve görüntü koşullarında sabit kovaryanslı filtreye göre hatayı azaltıyor mu; artık öğrenme bunun üzerine genellenebilir bir katkı sağlıyor mu?”

Bu sorunun güçlü yanı, başarısız çıkabilecek ve ölçülebilecek bir hipotez olmasıdır. Önerilen bileşenlerin kendileri bilinen tekniklerdir; özgünlük, belirli bir eksikliğe getirilen yöntem ve dış koşullarda gösterilen sonuçla savunulmalıdır.

Bağımsız küçük girdi belirsizlikleri varsayımıyla ilk yaklaşım:

`sigma_Z² ≈ (W/w)² sigma_f² + (f/w)² sigma_W² + (fW/w²)² sigma_w²`

Yalnız genişlik hatası baskınsa `sigma_Z ≈ Z² sigma_w / (fW)` elde edilir. `Z²` ilişkisi yeni bir buluş değildir. Araştırma fırsatı; gerçek tespit hatasını ölçmek, merkez/genişlik korelasyonlarını hesaba katmak ve konum kovaryansını `R_k = J_k Sigma_k J_k^T` ile filtreye taşımaktır. Kamera kalibrasyon hatası zaman içinde ortak sistematik bileşen olabilir; her karede bağımsız beyaz gürültü gibi ele alınmamalı. Tespit güven skoru da doğrudan geometrik varyans değildir; bu ilişki ayrıca kalibre edilmelidir.

Hızın büyüklüğü özellikle durma civarında pozitif yanlılık gösterebilir. Durağan deneyler, yön bilgisi ve mümkünse hız vektörü değerlendirmesi eklenmeli. Güvenilirliği düşük durumda ölçüm üretmeme davranışı seçilirse, hata azalmasının yanında ölçüm üretme oranı da raporlanmalı.

**Karşılaştırma planı.** Önce tüm yöntemlerde aynı kamera kalibrasyonu, tespitler, eğitim/test bölmesi ve zaman tanımını kullan. Bozuk temel sürümü düzeltmekle elde edilen kazancı yeni yöntem katkısına yazma.

| Karşılaştırma | Cevaplayacağı soru |
|---|---|
| Düzeltilmiş pinhole + sonlu fark | Temel fiziksel kestirim ne kadar iyi? |
| Hareketli pencere / yerel polinom türevi | Kazanç yalnız zaman yumuşatmasından mı geliyor? |
| Ayarlanmış sabit-R Kalman | Güçlü klasik filtreye karşı katkı var mı? |
| Geometriden türetilmiş değişken-R filtre | Belirsizlik modellemesi işe yarıyor mu? |
| Kalman + doğrusal/polinom artık düzeltme | Küçük bir regresyon yeterli mi? |
| Kalman + NRC | Sinir ağı daha basit düzeltmeden iyi mi? |
| Değişken-R filtre + NRC | Bileşenler birbirini tamamlıyor mu? |

Gerçek zamanlı iddiada gelecekteki kareleri kullanan çevrim dışı yumuşatıcıları aynı gecikmede karşılaştır veya ayrı raporla. Birincil ölçütleri önceden seç; diğerlerini ikincil tut. Özellik çıkarmalı ablasyonlar ve birden fazla eğitim tohumu kullan. Tüm kombinasyonları denemek zorunlu değil; hipotezi sınayan karşılaştırmalar önceliklidir.

**Deney tasarımı.** Başlangıç pilotu için 3 mesafe × 3 görüş açısı × 3 erişilebilir hareket profili × 5 bağımsız tekrar = 135 koşu düşünülebilir. Bu bir yayın şartı veya istatistiksel yeterlilik garantisi değildir; pilot varyansı, kaynaklar ve hedef etki büyüklüğüyle yeniden boyutlandırılmalı. Durağan, sabit hızlı, ivmelenen ve yön değiştiren bölümler ayrı değerlendirilmeli. Ardından farklı gün/kamera, ışık, pozlama, çözünürlük ve kısmi örtülme sınamaları eklenmeli.

Kareleri rastgele eğitim/test olarak bölme: aynı koşunun komşu kareleri güçlü bağımlılık taşır. Bölmeyi koşu, oturum ve kamera düzeyinde yap; görülmemiş mesafe/açı/hız için ayrıca test ayır. Aynı oturumun farklı kameralardaki aynı fiziksel hareketini de bölmeler arasında dağıtmamaya dikkat et. Eğitim ve doğrulama bitmeden son test kümesini kullanma. Kalman parametreleri, normalizasyon ve NRC seçimi aynı ayrımı izlemeli.

Her koşuya `run_id`, oturum, kamera/kalibrasyon kimliği, hedef boyutu, pozlama/FPS, gerçek zaman damgaları, referans kalibrasyonu, hareket profili, dedektör ve filtre sürümü ekle. Ham video, telemetri ve türetilmiş veriyi ilişkilendir; model/veri karmaları ve lisanslarıyla yeniden üretim paketi oluştur.

Önerilen raporlama: laboratuvarda mm/s; trafikte km/h cinsinden MAE, RMSE, işaretli yanlılık, mutlak hatanın yüzde 95 yüzdeliği, gecikme, ölçüm üretme oranı ve hesap maliyeti. Sıfıra yakın hızda MAPE'yi ana ölçüt yapma. Belirsizlik aralığı üretilirse kapsama oranı ve aralık genişliğini birlikte ölç. Güven aralıklarında bağımsız birim olarak kare yerine koşu/oturum kullan; eşleşmiş koşular üzerinde bootstrap ve etki büyüklüğü raporla. Referans belirsizliği, öne sürülen iyileştirmeyi ayırt edebilecek kadar küçük olmalı.

**İki yayın yolu.**

| Yol | Gereken ana kanıt | Mevcut projeye uyum |
|---|---|---|
| Kontrollü monoküler hareket ölçümü / kalibrasyon | Harici referansla doğrulanmış kızak, belirsizlik bütçesi, güçlü klasik karşılaştırmalar, farklı kamera/oturumlarda test | İlk tercih; mevcut donanımdan doğrudan yararlanır |
| Gerçek trafikte araç hızı kestirimi | Yukarıdakilere ek olarak gerçek araç, plaka pozu/ölçeği, saha değişimi ve bağımsız hız referansıyla benchmark | Daha geniş veri ve deney gerektirir |

Laboratuvar çalışması için geçici başlık: *Uncertainty-Aware Monocular Speed Estimation with a Validated Motion Testbed and Residual Calibration*. “Validated” ve belirsizlik iddiaları ancak ilgili deneyler tamamlandığında kullanılmalı. NRC yarar sağlamazsa sırf başlıkta bulunması için korunmamalı.

Trafik yolu seçilirse BrnoCompSpeed güçlü bir adaydır; veri erişimi için [yazarların değerlendirme deposunu](https://github.com/JakubSochor/BrnoCompSpeed/blob/master/README.md) esas al. Referansın araç geçişine ait hız etiketi ile kendi anlık hız çıktının karşılaştırma tanımını eşleştir. Veri setinde hedef plakanın görünürlüğünü ve kullanılabilir ölçek bilgisini pilotla doğrula; mevcut boru hattının değişmeden uygulanacağını varsayma. Aynı bölme ve kalibrasyon bilgisi olmadan farklı makalelerin hata sayılarını yan yana sıralama.

Boyutsuz özellikler aktarımı destekleyebilir; aynı hata dağılımını garanti etmez. Nesne şekli, görüntüdeki boyut, kare başına hareket, bulanıklık, pozlama ve örtülme de eşleşmelidir. Yalnız kızak verisiyle genel trafik veya serbest 3B hareket başarısı iddia edilmemeli.

**Uygulama sırası ve karar noktaları.**

1. Referansın neyi ölçtüğünü tanımla; mekanik kalibrasyonu ve zaman eşleştirmesini bağımsız doğrula. Başarı ölçütü, hedef hız hatasına göre hesaplanmış referans/zaman belirsizliği bütçesidir.
2. Float koordinatlar, gerçek kamera kalibrasyonu, ortak mekanik sabitler, eksik modelde hata ve ölçüm geçerlilik durumunu düzelt. Başarı ölçütü, gerçek kayıtta izlenebilir veri üretimidir.
3. Pilot deneyle farklı hız profillerinin gerçekten oluştuğunu ve gürültü kaynaklarını göster. Veriye bakıp kapsamı dondur; ardından son test koşullarını ayır.
4. Güçlü klasik yöntemleri kur ve kör testte ölç. NRC eğitimini normalizasyon, grup bölmesi ve sürüm kaydıyla ekle.
5. Katkı yalnız eğitim sahnesinde kalıyorsa genelleme iddiasını daralt. Yeni yöntem, basit düzeltmeye karşı tutarlı yarar göstermiyorsa yöntem iddiasını değiştir.
6. Trafik iddiası varsa dış veri/saha doğrulamasını tamamla. Sonuçlara uygun dergi kapsamını seç; kurumun istediği yıl, kategori ve indeks için Q durumunu doğrula.

İlk geliştirme yatırımı daha büyük dedektör, daha derin MLP veya kapsamlı arayüz olmamalı. Öncelik, doğru referans ve zamanlama üzerinde aynı kayıtların yeniden değerlendirilebildiği deney altyapısıdır. Yayın kararını belirleyecek çıktı; hata/belirsizlik grafikleri, güçlü karşılaştırmalar, görülmemiş koşullardaki sonuçlar ve açıkça sınırlandırılmış bilimsel iddiadır.

Bu inceleme uygulama veya firmware kodunu değiştirmedi. Önceden mevcut yerel değişiklikler korunmuştur; önceki değerlendirme raporu üzerine yazılmamıştır.
