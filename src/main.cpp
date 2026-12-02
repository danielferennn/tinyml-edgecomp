#include "model_data.h"
#include <Arduino.h>
#include <WiFi.h>
#include <PubSubClient.h>
#include <Wire.h>
#include <LIS3DHTR.h>
#include <cmath>

#include "tinyml.h"

#if __has_include("config_local.h")
#include "config_local.h"
#endif

#ifndef WIFI_SSID
#define WIFI_SSID "replace-me"
#endif
#ifndef WIFI_PASSWORD
#define WIFI_PASSWORD "replace-me"
#endif
#ifndef MQTT_HOST
#define MQTT_HOST "broker.example.invalid"
#endif
#ifndef MQTT_PORT
#define MQTT_PORT 1883
#endif

LIS3DHTR<TwoWire> sensor;
WiFiClient network;
PubSubClient mqtt(network);
float window_samples[384];
uint32_t sequence_number = 0;
String candidate;
String stable;
int candidate_count = 0;
uint32_t last_wifi_attempt = 0;
uint32_t last_mqtt_attempt = 0;

void connect_wifi() {
  if (WiFi.status() == WL_CONNECTED || millis() - last_wifi_attempt < 10000) return;
  last_wifi_attempt = millis();
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
}

void connect_mqtt() {
  if (mqtt.connected() || WiFi.status() != WL_CONNECTED || millis() - last_mqtt_attempt < 3000) return;
  last_mqtt_attempt = millis();
  mqtt.connect("esp32-node-01");
}

void setup() {
  Serial.begin(115200);
  delay(100);
  float feature_error, probability_error;
  if (tinyml_selftest(&feature_error, &probability_error) != 0) {
    Serial.printf("SELFTEST FAIL features=%.9g probabilities=%.9g; inference disabled\n",
                  feature_error, probability_error);
    while (true) delay(1000);
  }
  Serial.printf("SELFTEST PASS features=%.9g probabilities=%.9g\n",
                feature_error, probability_error);

  Wire.begin();
  sensor.begin(Wire, 0x18);
  sensor.setFullScaleRange(LIS3DHTR_RANGE_2G);
  sensor.setOutputDataRate(LIS3DHTR_DATARATE_100HZ);
  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setBufferSize(768);
  connect_wifi();
}

void loop() {
  connect_wifi();
  connect_mqtt();
  mqtt.loop();

  uint32_t next_us = micros();
  for (int i = 0; i < 128; ++i) {
    while (static_cast<int32_t>(micros() - next_us) < 0) yield();
    float x, y, z;
    sensor.getAcceleration(&x, &y, &z);
    window_samples[i] = x * 1000.0f;
    window_samples[128 + i] = y * 1000.0f;
    window_samples[256 + i] = z * 1000.0f;
    next_us += 10000;
    while (static_cast<int32_t>(micros() - next_us) < 0) yield();
  }
  ++sequence_number;
  const uint32_t feature_start = micros();
  float features[8], probabilities[3];
  tinyml_features(window_samples, features);
  const uint32_t feature_us = micros() - feature_start;
  const uint32_t inference_start = micros();
  tinyml_infer(features, probabilities);
  int best = 0;
  for (int i = 1; i < 3; ++i) if (probabilities[i] > probabilities[best]) best = i;
  const uint32_t inference_us = micros() - inference_start;
  const String prediction = probabilities[best] >= 0.6f ? String(KELAS[best]) : String("tidak_yakin");
  if (prediction == candidate) ++candidate_count;
  else { candidate = prediction; candidate_count = 1; }
  bool changed = false;
  if (candidate != "tidak_yakin" && candidate_count >= 2 && stable != candidate) {
    stable = candidate;
    changed = true;
  }
  Serial.printf("seq=%lu raw=%s stable=%s confidence=%.6f feature_us=%lu inference_us=%lu\n",
                static_cast<unsigned long>(sequence_number), prediction.c_str(), stable.c_str(),
                probabilities[best], static_cast<unsigned long>(feature_us),
                static_cast<unsigned long>(inference_us));
  if (changed && mqtt.connected()) {
    char payload[160];
    snprintf(payload, sizeof(payload), "{\"node_id\":\"node-01\",\"seq\":%lu,\"ts_ms\":%lu,\"status\":\"%s\",\"confidence\":%.6f}",
             static_cast<unsigned long>(sequence_number), static_cast<unsigned long>(millis()),
             stable.c_str(), probabilities[best]);
    mqtt.publish("sensorstation/node-01/kondisi_lokal", payload, true);
  }
}
