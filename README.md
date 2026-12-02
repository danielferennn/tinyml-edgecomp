# Edge AI Modul 9 — TinyML pada ESP32

Firmware ESP32 mengklasifikasikan kondisi getaran kipas menjadi `mati`, `normal`, atau `tidak_seimbang`. Sensor LIS3DHTR menyediakan 128 sampel per sumbu pada 100 Hz. C++ menghitung delapan fitur dan menjalankan MLP (normalisasi, Dense, ReLU, dan Softmax) tanpa pustaka inferensi machine learning. Self-test fitur dan probabilitas harus lulus sebelum inferensi dimulai.

## Struktur

- `src/main.cpp`: sampling, self-test saat boot, waktu pemrosesan, dan MQTT.
- `src/tinyml.cpp` dan `include/tinyml.h`: ekstraksi fitur dan inferensi manual.
- `include/model_data.h`: parameter model dan vektor referensi self-test.
- `platformio.ini`: target ESP32 Dev Module dan dependensi build.

## Build dan konfigurasi

Pasang PlatformIO Core dan jalankan `pio run -e esp32dev` dari root repository. Ringkasan build menampilkan penggunaan flash dan estimasi RAM statis. Firmware melaporkan waktu fitur dan inferensi dari `micros()` melalui serial pada 115200 baud.

Build dapat dijalankan tanpa kredensial. Untuk menghubungkan papan ke jaringan, buat `include/config_local.h` dengan nilai yang sesuai. Berkas ini diabaikan Git; jangan paksa memasukkannya ke commit.

```cpp
#define WIFI_SSID "replace-me"
#define WIFI_PASSWORD "replace-me"
#define MQTT_HOST "broker.example.invalid"
#define MQTT_PORT 1883
```

## MQTT

Topik: `sensorstation/node-01/kondisi_lokal`. Ambang `CONF_MIN = 0.6` dan `K_STABIL = 2` jendela berturut-turut. Saat broker terhubung, firmware mengirim status stabil pertama, lalu hanya perubahan status stabil. Port bawaan 1883 tidak memakai TLS; gunakan broker di jaringan praktikum tepercaya, bukan broker yang terbuka ke internet.

## Status pengujian

Implementasi numerik diuji di Linux/Docker dan firmware berhasil dikompilasi dengan PlatformIO. Pengujian pada ESP32 fisik belum dilakukan.
