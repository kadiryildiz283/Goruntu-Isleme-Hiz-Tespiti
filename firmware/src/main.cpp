/**
 * Amaç: ESP32 ile TMC2208 sürücüsü üzerinden T8 vidalı mili 5 dakika boyunca
 * git-gel (ping-pong) hareketi yaptırmak.
 * Gidiş: Sabit hızla (3000 step/s - 3 kat hız)
 * Dönüş: Artan hızla (her dönüşte hızlanarak artan profil)
 * Başlangıç: Tersi yönden başlama (setPinsInverted false)
 *
 * Örnek JSON Çıktıları:
 * // Başlangıç:
 * {"event": "startup", "message": "5 dakikalik test basladi", "max_speed": 3000.0}
 * // Yön ve Hız Değişimi:
 * {"event": "direction_change", "new_target_steps": 0, "new_max_speed": 4500.0, "acceleration":
 * 1500.0}
 * // Periyodik Durum Logu:
 * {"event": "status", "elapsed_time_ms": 15000, "current_position": 45320}
 * // Bitiş Logu:
 * {"event": "complete", "message": "300000ms doldu. Motor durduruldu."}
 */

#include <AccelStepper.h>
#include <Arduino.h>

// --- Pin Tanımlamaları (ESP32) ---
const int STEP_PIN = 26;  // Sürücü STEP pini
const int DIR_PIN = 27;   // Sürücü DIR pini
const int EN_PIN = 25;    // Sürücü ENABLE pini (TMC2208)

// --- Mekanik Kalibrasyon ---
const long STEPS_PER_MM = 400;        // 1 mm için gereken adım sayısı
const long TRAVEL_DISTANCE_MM = 200;  // Git-gel mesafesi kısaltıldı (20 cm / 200 mm)
const long TARGET_POSITION = TRAVEL_DISTANCE_MM * STEPS_PER_MM;

// --- Zaman ve Hız Değişkenleri ---
const unsigned long TEST_DURATION_MS = 300000;  // 5 Dakika
unsigned long startTime = 0;
unsigned long lastLogTime = 0;

const float FORWARD_SPEED =
    6000.0;                     // Sabit gidiş hızı (2 kat daha artırıldı: 6000 step/s = 15.0 mm/s)
float returnMaxSpeed = 6000.0;  // Geri dönüş başlangıç tavan hızı (her dönüşte artar)
float speedIncrement = 3000.0;  // Her geri dönüşte artırılacak hız miktarı
float maxSpeedLimit = 24000.0;  // ESP32 ve TMC2208 tavan hız sınırı

// Sürücü nesnesi (Step ve Dir pinleri ile)
AccelStepper stepper(AccelStepper::DRIVER, STEP_PIN, DIR_PIN);

void setup() {
  Serial.begin(115200);

  // Sürücüyü aktif et (TMC2208 için LOW aktiftir)
  pinMode(EN_PIN, OUTPUT);
  digitalWrite(EN_PIN, LOW);

  // Başlangıç parametreleri
  stepper.setMinPulseWidth(20);                 // TMC2208 darbe genişliği (mikrosaniye)
  stepper.setPinsInverted(true, false, false);  // Tersi yönden başlat (yön tekrar tersine çevrildi)
  stepper.setMaxSpeed(FORWARD_SPEED);
  stepper.setAcceleration(3000.0);  // Sabit gidiş hızına hızlı ve dinamik oturma
  stepper.moveTo(TARGET_POSITION);

  startTime = millis();

  // Başlangıç JSON Logu
  Serial.print(
      "{\"event\": \"startup\", \"message\": \"5 dakikalik test basladi\", \"max_speed\": ");
  Serial.print(FORWARD_SPEED);
  Serial.println("}");
}

void loop() {
  unsigned long currentTime = millis() - startTime;

  // 1. ZAMAN KONTROLÜ (5 Dakika Doldu mu?)
  if (currentTime >= TEST_DURATION_MS) {
    if (stepper.isRunning()) {
      stepper.stop();
      digitalWrite(EN_PIN, HIGH);  // Sürücüyü kapat, motorun ısınmasını engelle

      Serial.println(
          "{\"event\": \"complete\", \"message\": \"300000ms doldu. Motor durduruldu.\"}");
    }
    return;  // Programı sonlandır (loop döner ama içeriğe girmez)
  }

  // 2. GİT-GEL VE HIZLANMA MANTIĞI
  if (stepper.distanceToGo() == 0) {
    long newTarget;
    float currentSpeed;
    float currentAccel;

    if (stepper.currentPosition() == TARGET_POSITION) {
      // Gidiş tamamlandı -> Artarak geri dön (Dönüş fazı)
      if (returnMaxSpeed < maxSpeedLimit) {
        returnMaxSpeed += speedIncrement;
      }
      currentSpeed = returnMaxSpeed;
      currentAccel = 2500.0;  // Artan rampa ivmesi
      newTarget = 0;
    } else {
      // Dönüş tamamlandı -> Sabit hızla tekrar git (Gidiş fazı)
      currentSpeed = FORWARD_SPEED;
      currentAccel = 3000.0;
      newTarget = TARGET_POSITION;
    }

    stepper.setMaxSpeed(currentSpeed);
    stepper.setAcceleration(currentAccel);
    stepper.moveTo(newTarget);

    // Aksiyon JSON Logu
    Serial.print("{\"event\": \"direction_change\", \"new_target_steps\": ");
    Serial.print(newTarget);
    Serial.print(", \"new_max_speed\": ");
    Serial.print(currentSpeed);
    Serial.print(", \"acceleration\": ");
    Serial.print(currentAccel);
    Serial.println("}");
  }

  // Motoru yürüt
  stepper.run();

  // 3. PERİYODİK DURUM LOGU (Her 2 saniyede bir JSON çıktısı üret)
  if (millis() - lastLogTime > 2000) {
    lastLogTime = millis();
    Serial.print("{\"event\": \"status\", \"elapsed_time_ms\": ");
    Serial.print(currentTime);
    Serial.print(", \"current_position\": ");
    Serial.print(stepper.currentPosition());
    Serial.println("}");
  }
}
