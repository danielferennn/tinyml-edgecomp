#include "tinyml.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "model_data.h"

namespace tinyml {
namespace {
constexpr float kPi = 3.14159265358979323846f;
float input_a[16];
float input_b[16];

void fft(float* real, float* imag) {
  for (int i = 1, j = 0; i < static_cast<int>(kWindow); ++i) {
    int bit = static_cast<int>(kWindow) >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      std::swap(real[i], real[j]);
      std::swap(imag[i], imag[j]);
    }
  }
  for (int width = 2; width <= static_cast<int>(kWindow); width <<= 1) {
    const float step = -2.0f * kPi / static_cast<float>(width);
    for (int start = 0; start < static_cast<int>(kWindow); start += width) {
      for (int j = 0; j < width / 2; ++j) {
        const float phase = step * j;
        const float wr = std::cos(phase), wi = std::sin(phase);
        const int even = start + j, odd = even + width / 2;
        const float tr = wr * real[odd] - wi * imag[odd];
        const float ti = wr * imag[odd] + wi * real[odd];
        real[odd] = real[even] - tr;
        imag[odd] = imag[even] - ti;
        real[even] += tr;
        imag[even] += ti;
      }
    }
  }
}

void dense(const float* input, float* output, const float* weights,
           const float* bias, int n_in, int n_out, bool relu) {
  for (int o = 0; o < n_out; ++o) {
    float sum = bias[o];
    const float* row = weights + o * n_in;
    for (int i = 0; i < n_in; ++i) sum += row[i] * input[i];
    output[o] = relu ? std::max(0.0f, sum) : sum;
  }
}
}

void extract_features(const float* window, float* features) {
  float centered[3][kWindow];
  float real[kWindow], imag[kWindow];
  float power[kWindow / 2 + 1] = {};
  for (int axis = 0; axis < 3; ++axis) {
    const float* values = window + axis * kWindow;
    float mean = 0.0f;
    for (int n = 0; n < static_cast<int>(kWindow); ++n) mean += values[n];
    mean /= static_cast<float>(kWindow);
    float squares = 0.0f;
    for (int n = 0; n < static_cast<int>(kWindow); ++n) {
      centered[axis][n] = values[n] - mean;
      squares += centered[axis][n] * centered[axis][n];
    }
    features[axis] = std::sqrt(squares / static_cast<float>(kWindow));
    std::copy(centered[axis], centered[axis] + kWindow, real);
    std::fill(imag, imag + kWindow, 0.0f);
    fft(real, imag);
    for (int k = 0; k <= static_cast<int>(kWindow / 2); ++k)
      power[k] += real[k] * real[k] + imag[k] * imag[k];
  }

  float low = 0.0f, middle = 0.0f, high = 0.0f, total = 0.0f;
  float dominant_power = -1.0f;
  int dominant_bin = 0;
  for (int k = 0; k <= static_cast<int>(kWindow / 2); ++k) {
    if (k == 0) power[k] = 0.0f;
    else {
      const float frequency = static_cast<float>(k) * 100.0f / static_cast<float>(kWindow);
      if (frequency >= 1.0f) total += power[k];
      if (frequency >= 1.0f && frequency < 10.0f) low += power[k];
      else if (frequency >= 10.0f && frequency < 30.0f) middle += power[k];
      else if (frequency >= 30.0f) high += power[k];
    }
    if (power[k] > dominant_power) {
      dominant_power = power[k];
      dominant_bin = k;
    }
  }

  float minimum_magnitude = 0.0f, maximum_magnitude = 0.0f;
  for (int n = 0; n < static_cast<int>(kWindow); ++n) {
    const float x = window[n], y = window[kWindow + n], z = window[2 * kWindow + n];
    const float magnitude = std::sqrt(x * x + y * y + z * z);
    if (n == 0 || magnitude < minimum_magnitude) minimum_magnitude = magnitude;
    if (n == 0 || magnitude > maximum_magnitude) maximum_magnitude = magnitude;
  }
  features[3] = maximum_magnitude - minimum_magnitude;
  features[4] = static_cast<float>(dominant_bin) * 100.0f / static_cast<float>(kWindow);
  const float denom = total + 1e-9f;
  features[5] = low / denom;
  features[6] = middle / denom;
  features[7] = high / denom;
}

void infer(const float* raw_features, float* probabilities) {
  for (int i = 0; i < N_FITUR; ++i)
    input_a[i] = (raw_features[i] - NORM_MEAN[i]) / NORM_STD[i];
  dense(input_a, input_b, L0_W, L0_B, L0_IN, L0_OUT, true);
  dense(input_b, input_a, L1_W, L1_B, L1_IN, L1_OUT, true);
  dense(input_a, probabilities, L2_W, L2_B, L2_IN, L2_OUT, false);
  float max_logit = probabilities[0];
  for (int i = 1; i < N_KELAS; ++i) max_logit = std::max(max_logit, probabilities[i]);
  float sum = 0.0f;
  for (int i = 0; i < N_KELAS; ++i) {
    probabilities[i] = std::exp(probabilities[i] - max_logit);
    sum += probabilities[i];
  }
  for (int i = 0; i < N_KELAS; ++i) probabilities[i] /= sum;
}

SelfTestResult self_test(bool corrupt_window) {
  float window[kWindow * 3];
  for (std::size_t i = 0; i < kWindow * 3; ++i) window[i] = UJI_W[i];
  if (corrupt_window) window[0] += 1000.0f;
  float measured[kFeatures];
  extract_features(window, measured);
  SelfTestResult result{0.0f, 0.0f};
  for (std::size_t i = 0; i < kFeatures; ++i)
    result.feature_max_abs = std::max(result.feature_max_abs, std::fabs(measured[i] - UJI_W_FITUR[i]));
  for (int sample = 0; sample < N_UJI; ++sample) {
    infer(UJI_X + sample * N_FITUR, measured);
    for (int cls = 0; cls < N_KELAS; ++cls)
      result.probability_max_abs = std::max(result.probability_max_abs,
          std::fabs(measured[cls] - UJI_P[sample * N_KELAS + cls]));
  }
  return result;
}
}

extern "C" void tinyml_features(const float* window, float* features) {
  tinyml::extract_features(window, features);
}
extern "C" void tinyml_infer(const float* raw_features, float* probabilities) {
  tinyml::infer(raw_features, probabilities);
}
extern "C" int tinyml_selftest(float* feature_error, float* probability_error) {
  const auto result = tinyml::self_test(false);
  if (feature_error) *feature_error = result.feature_max_abs;
  if (probability_error) *probability_error = result.probability_max_abs;
  return result.feature_max_abs < 0.001f && result.probability_max_abs < 0.001f ? 0 : 1;
}
