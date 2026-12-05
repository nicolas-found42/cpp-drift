#pragma once
#include <cmath>
#include <cstdio>

inline int g_failures = 0;
inline int g_checks = 0;

#define CHECK(cond)                                                          \
  do {                                                                       \
    ++g_checks;                                                              \
    if (!(cond)) {                                                           \
      ++g_failures;                                                          \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);            \
    }                                                                        \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                \
  do {                                                                       \
    ++g_checks;                                                              \
    double va_ = static_cast<double>(a), vb_ = static_cast<double>(b);       \
    if (!(std::abs(va_ - vb_) <= static_cast<double>(tol))) {                \
      ++g_failures;                                                          \
      std::printf("FAIL %s:%d  %s=%g vs %s=%g (tol %g)\n", __FILE__,         \
                  __LINE__, #a, va_, #b, vb_, static_cast<double>(tol));     \
    }                                                                        \
  } while (0)

inline int finish(const char* name) {
  std::printf("%s: %d checks, %d failures\n", name, g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
