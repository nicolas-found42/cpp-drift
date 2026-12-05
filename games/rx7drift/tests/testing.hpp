// testing.hpp — a zero-dependency test harness (registration, checks, suite filtering).
#pragma once

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace dt {

using TestFn = void (*)();

struct TestCase {
    const char* suite;
    const char* name;
    TestFn fn;
};

std::vector<TestCase>& registry();
void record_failure(const char* file, int line, const std::string& message);

struct Registrar {
    Registrar(const char* suite, const char* name, TestFn fn) {
        registry().push_back({suite, name, fn});
    }
};

/// Thrown by REQUIRE to abort the current test case.
struct AbortTest {};

inline std::string fmt_near(const char* a_expr, const char* b_expr, double a, double b,
                            double tol) {
    char buf[512];
    std::snprintf(buf, sizeof buf, "%s (=%.9g) vs %s (=%.9g), |diff|=%.3g > tol %.3g", a_expr, a,
                  b_expr, b, std::abs(a - b), tol);
    return buf;
}

}  // namespace dt

#define DT_CONCAT_INNER(a, b) a##b
#define DT_CONCAT(a, b) DT_CONCAT_INNER(a, b)

#define TEST_CASE(suite, name)                                                         \
    static void DT_CONCAT(dt_test_, DT_CONCAT(suite, DT_CONCAT(_, name)))();           \
    static const ::dt::Registrar DT_CONCAT(dt_reg_, DT_CONCAT(suite, DT_CONCAT(_, name))){ \
        #suite, #name, &DT_CONCAT(dt_test_, DT_CONCAT(suite, DT_CONCAT(_, name)))};    \
    static void DT_CONCAT(dt_test_, DT_CONCAT(suite, DT_CONCAT(_, name)))()

#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) ::dt::record_failure(__FILE__, __LINE__, "CHECK(" #cond ")"); \
    } while (0)

#define REQUIRE(cond)                                                     \
    do {                                                                  \
        if (!(cond)) {                                                    \
            ::dt::record_failure(__FILE__, __LINE__, "REQUIRE(" #cond ")"); \
            throw ::dt::AbortTest{};                                      \
        }                                                                 \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                          \
    do {                                                                               \
        const double dt_a_ = static_cast<double>(a);                                   \
        const double dt_b_ = static_cast<double>(b);                                   \
        const double dt_t_ = static_cast<double>(tol);                                 \
        if (!(std::abs(dt_a_ - dt_b_) <= dt_t_))                                       \
            ::dt::record_failure(__FILE__, __LINE__,                                   \
                                 ::dt::fmt_near(#a, #b, dt_a_, dt_b_, dt_t_));        \
    } while (0)

#define CHECK_MSG(cond, ...)                                                   \
    do {                                                                       \
        if (!(cond)) {                                                         \
            char dt_buf_[512];                                                 \
            std::snprintf(dt_buf_, sizeof dt_buf_, __VA_ARGS__);               \
            ::dt::record_failure(__FILE__, __LINE__,                           \
                                 std::string("CHECK(" #cond ") ") + dt_buf_);  \
        }                                                                      \
    } while (0)
