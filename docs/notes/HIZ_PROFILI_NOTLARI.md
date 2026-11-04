# ESP32 Step Motor Hız Profili ve Tur Notları

**Tarih:** 28 Ekim 2026  
**İlgili Kaynak Kod:** [`firmware/src/main.cpp`](firmware/src/main.cpp) ve [`eski/esp32.c`](eski/esp32.c)  
**Kullanılan Donanım:** ESP32 DevKit V1 + Trinamic TMC2208 (Standalone) + Usongshine 17HS4401 (NEMA 17) + T8 Vidalı Mil (8mm Hatve)

---

## 1. Mekanik ve Donanım Parametreleri

* **Adım Çözünürlüğü:** `400 step/mm` (1/16 Mikroadım modunda, $200 \text{ adım} \times 16 / 8\text{mm} = 400$)
* **Çalışma Mesafesi:** `200 mm` ($20\text{ cm}$)
* **Toplam Hedef Adım:** $200\text{ mm} \times 400\text{ step/mm} = \mathbf{80.000\text{ adım}}$
* **Test Süresi:** 5 Dakika ($300.000\text{ ms}$)
* **Haberleşme:** 115200 Baud, 2 saniyede bir JSON durum telemetrisi

---

## 2. "1 Tur" (Döngü) Mantığı

Sistemde **1 tam tur (ping-pong döngüsü)**:
$$\text{1 Tur} = \mathbf{1\text{ Gidiş}} + \mathbf{1\text{ Dönüş}}$$

* **Gidiş Hareketi ($0 \rightarrow 80.000\text{ adım}$):** Her turda **sabit referans hızda** ($6.000\text{ step/s}$) gerçekleşir. Görüntü işleme algoritması için sabit hızlı referans zeminini oluşturur.
* **Dönüş Hareketi ($80.000 \rightarrow 0\text{ adım}$):** **Artarak geri döner**. Her yeni turda dönüş hızı $+3.000\text{ step/s}$ artırılarak daha yüksek dinamik ivmeyle geri gelir.

---

## 3. Tur Bazlı Hız, İvme ve Süre Tablosu

| Tur No | Hareket Fazı | Mesafe (Adım / mm) | Hız (step/s) | Doğrusal Hız (mm/s) | İvme (step/s²) | Yaklaşık Süre |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Tur** | **İlk Gidiş** | $0 \rightarrow 80.000$ ($20\text{ cm}$) | **$6.000$** | **$15.0\text{ mm/s}$** | $3.000$ | ~15.3 sn |
| | **1. Dönüş** | $80.000 \rightarrow 0$ ($20\text{ cm}$) | **$9.000$** | **$22.5\text{ mm/s}$** | $2.500$ | ~12.5 sn |
| **2. Tur** | **2. Gidiş** | $0 \rightarrow 80.000$ ($20\text{ cm}$) | **$6.000$** | **$15.0\text{ mm/s}$** | $3.000$ | ~15.3 sn |
| | **2. Dönüş (Tekrar Dönüş)**| $80.000 \rightarrow 0$ ($20\text{ cm}$) | **$12.000$** | **$30.0\text{ mm/s}$** | $2.500$ | ~10.2 sn |
| **3. Tur** | **3. Gidiş** | $0 \rightarrow 80.000$ ($20\text{ cm}$) | **$6.000$** | **$15.0\text{ mm/s}$** | $3.000$ | ~15.3 sn |
| | **3. Dönüş** | $80.000 \rightarrow 0$ ($20\text{ cm}$) | **$15.000$** | **$37.5\text{ mm/s}$** | $2.500$ | ~8.9 sn |
| **4. Tur** | **4. Gidiş** | $0 \rightarrow 80.000$ ($20\text{ cm}$) | **$6.000$** | **$15.0\text{ mm/s}$** | $3.000$ | ~15.3 sn |
| | **4. Dönüş** | $80.000 \rightarrow 0$ ($20\text{ cm}$) | **$18.000$** | **$45.0\text{ mm/s}$** | $2.500$ | ~8.0 sn |

> [!NOTE]
> *Tavan Hız Sınırı:* $24.000\text{ step/s}$ ($60.0\text{ mm/s}$). Tavan hıza ulaşıldığında motor bu hız sınırında kalmaya devam eder.

---

## 4. Seri Port Telemetri Çıktıları

ESP32 çalışma anında Python veri toplama aracına ([`scripts/collect_dataset.py`](scripts/collect_dataset.py)) şu JSON formatında veri üretir:

1. **Başlatma:**
   ```json
   {"event": "startup", "message": "5 dakikalik test basladi", "max_speed": 6000.0}
   ```
2. **Uç Nokta / Yön Değişimi:**
   ```json
   {"event": "direction_change", "new_target_steps": 0, "new_max_speed": 9000.0, "acceleration": 2500.0}
   ```
3. **Periyodik Durum (Her 2 sn):**
   ```json
   {"event": "status", "elapsed_time_ms": 1983, "current_position": 6035}
   ```
