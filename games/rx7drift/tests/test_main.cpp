// Headless test runner. Usage: drift_tests [suite|all]
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>

#include "testing.hpp"

namespace dt {

namespace {
int g_case_failures = 0;
}

std::vector<TestCase>& registry() {
    static std::vector<TestCase> cases;
    return cases;
}

void record_failure(const char* file, int line, const std::string& message) {
    ++g_case_failures;
    std::fprintf(stderr, "    FAIL %s:%d: %s\n", file, line, message.c_str());
}

}  // namespace dt

int main(int argc, char** argv) {
    const char* filter = argc > 1 ? argv[1] : "all";
    const bool all = std::strcmp(filter, "all") == 0;
    int run = 0;
    int failed = 0;
    for (const dt::TestCase& tc : dt::registry()) {
        if (!all && std::strcmp(tc.suite, filter) != 0) continue;
        ++run;
        dt::g_case_failures = 0;
        std::printf("[ RUN  ] %s.%s\n", tc.suite, tc.name);
        try {
            tc.fn();
        } catch (const dt::AbortTest&) {
            // already recorded
        } catch (const std::exception& e) {
            dt::record_failure(__FILE__, __LINE__, std::string("uncaught exception: ") + e.what());
        }
        if (dt::g_case_failures == 0) {
            std::printf("[  OK  ] %s.%s\n", tc.suite, tc.name);
        } else {
            ++failed;
            std::printf("[FAILED] %s.%s (%d check(s))\n", tc.suite, tc.name, dt::g_case_failures);
        }
    }
    if (run == 0) {
        std::fprintf(stderr, "no tests matched suite '%s'\n", filter);
        return 2;
    }
    std::printf("%d test(s), %d failed\n", run, failed);
    return failed == 0 ? 0 : 1;
}
