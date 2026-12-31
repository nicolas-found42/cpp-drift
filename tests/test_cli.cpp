// (12) Command-line options.
#include <initializer_list>
#include <vector>

#include "cli.hpp"
#include "testing.hpp"

namespace {

app::Options parse(std::initializer_list<const char*> args) {
    std::vector<const char*> argv{"rx7drift"};
    argv.insert(argv.end(), args.begin(), args.end());
    return app::parse_options(static_cast<int>(argv.size()), argv.data());
}

}  // namespace

TEST_CASE(cli, no_arguments_runs_the_game) {
    const app::Options o = parse({});
    CHECK(!o.help);
    CHECK(!o.mute);
    CHECK(!o.ai);
    CHECK(o.capture_dir.empty());
    CHECK(o.smoke_dir.empty());
    CHECK(o.error.empty());
}

TEST_CASE(cli, options_combine_in_any_order) {
    app::Options o = parse({"--mute", "--capture", "out"});
    CHECK(o.mute);
    CHECK(o.capture_dir == "out");
    CHECK(o.error.empty());
    o = parse({"--capture", "out", "--mute"});
    CHECK(o.mute);
    CHECK(o.capture_dir == "out");
    o = parse({"--mute", "--ai"});
    CHECK(o.mute && o.ai && o.error.empty());
    o = parse({"--ai", "--mute"});
    CHECK(o.mute && o.ai && o.error.empty());
    o = parse({"-h"});
    CHECK(o.help);
    o = parse({"--mute", "--help"});
    CHECK(o.help && o.mute);
}

TEST_CASE(cli, finder_process_serial_number_is_ignored) {
    const app::Options o = parse({"-psn_0_1234567", "--mute"});
    CHECK(o.error.empty());
    CHECK(o.mute);
}

TEST_CASE(cli, windowed_smoke_requires_one_output_directory_and_no_capture) {
    const auto smoke = parse({"--mute", "--smoke-test", "window captures"});
    CHECK(smoke.error.empty());
    CHECK(smoke.smoke_dir == "window captures");
    CHECK(smoke.mute);
    CHECK(!parse({"--smoke-test"}).error.empty());
    CHECK(!parse({"--smoke-test", "a", "--smoke-test", "b"}).error.empty());
    CHECK(!parse({"--smoke-test", "a", "--capture", "b"}).error.empty());
    CHECK(!parse({"--capture", "a", "--smoke-test", "b"}).error.empty());
    CHECK(!parse({"--ai", "--capture", "a"}).error.empty());
    CHECK(!parse({"--ai", "--smoke-test", "a"}).error.empty());
}

TEST_CASE(cli, bad_command_lines_name_the_problem) {
    CHECK(parse({"--capture"}).error.find("output directory") != std::string::npos);
    CHECK(parse({"--capture", ""}).error.find("output directory") != std::string::npos);
    CHECK(parse({"--capture", "--mute"}).error.find("output directory") != std::string::npos);
    CHECK(parse({"--capture", "a", "--capture", "b"}).error.find("twice") != std::string::npos);
    CHECK(parse({"--frobnicate"}).error.find("'--frobnicate'") != std::string::npos);
    CHECK(parse({"-psn"}).error.find("'-psn'") != std::string::npos);
    const char* argv[] = {"rx7drift", nullptr};
    CHECK(!app::parse_options(2, argv).error.empty());
}

TEST_CASE(cli, help_lists_every_option_and_the_quit_key) {
    const std::string u = app::usage("rx7drift");
    for (const char* needle : {"--mute", "--ai", "--neural-ai", "--capture", "--smoke-test", "--help", "cmd+Q",
                               "X stability assist", "P/esc pause", "usage: rx7drift"}) {
        CHECK_MSG(u.find(needle) != std::string::npos, "help is missing '%s'", needle);
    }
    CHECK(app::usage(nullptr).find("usage: rx7drift") != std::string::npos);
    CHECK(app::usage_line("x") ==
          "usage: x [--mute] [--ai | --neural-ai] [--capture <output-dir> | --smoke-test <output-dir>] [--help]\n");
}

TEST_CASE(cli, descent_and_neural_drivers_are_distinct) {
    const auto route = parse({"--ai"});
    CHECK(route.ai && !route.neural_only);
    const auto neural = parse({"--mute", "--neural-ai"});
    CHECK(neural.ai && neural.neural_only && neural.mute && neural.error.empty());
    CHECK(!parse({"--ai", "--neural-ai"}).error.empty());
    CHECK(!parse({"--neural-ai", "--smoke-test", "out"}).error.empty());
}
