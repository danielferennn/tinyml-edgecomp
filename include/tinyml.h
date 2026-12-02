#pragma once

#include <cstddef>

namespace tinyml {
inline constexpr std::size_t kWindow = 128;
inline constexpr std::size_t kFeatures = 8;
inline constexpr std::size_t kClasses = 3;

struct SelfTestResult {
  float feature_max_abs;
  float probability_max_abs;
};

void extract_features(const float* window, float* features);
void infer(const float* raw_features, float* probabilities);
SelfTestResult self_test(bool corrupt_window = false);
}

extern "C" {
void tinyml_features(const float* window, float* features);
void tinyml_infer(const float* raw_features, float* probabilities);
int tinyml_selftest(float* feature_error, float* probability_error);
}
