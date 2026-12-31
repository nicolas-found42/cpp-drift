#include "cli.hpp"

#include <string_view>

namespace app {

Options parse_options(int argc, const char* const* argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i] != nullptr ? argv[i] : "";
        if (arg == "--help" || arg == "-h") {
            o.help = true;
        } else if (arg == "--mute") {
            o.mute = true;
        } else if (arg == "--ai" || arg == "--neural-ai") {
            if (o.ai && o.neural_only != (arg == "--neural-ai")) {
                o.error = "choose --ai or --neural-ai";
                return o;
            }
            o.ai = true;
            o.neural_only = arg == "--neural-ai";
        } else if (arg == "--capture" || arg == "--smoke-test") {
            std::string& directory = arg == "--capture" ? o.capture_dir : o.smoke_dir;
            if (i + 1 >= argc || argv[i + 1] == nullptr || argv[i + 1][0] == '\0' ||
                argv[i + 1][0] == '-') {
                o.error = std::string(arg) + " needs an output directory";
                return o;
            }
            if (!directory.empty()) {
                o.error = std::string(arg) + " given twice";
                return o;
            }
            directory = argv[++i];
        } else if (arg.starts_with("-psn_")) {
            // Finder's process serial number: not ours to interpret.
        } else {
            o.error = "unknown option '" + std::string(arg) + "'";
            return o;
        }
    }
    if (!o.capture_dir.empty() && !o.smoke_dir.empty()) {
        o.error = "--capture and --smoke-test cannot be combined";
    } else if (o.ai && (!o.capture_dir.empty() || !o.smoke_dir.empty())) {
        o.error = "--ai cannot be combined with --capture or --smoke-test";
    }
    return o;
}

std::string usage_line(const char* program) {
    const std::string p = program != nullptr && program[0] != '\0' ? program : "rx7drift";
    return "usage: " + p + " [--mute] [--ai | --neural-ai] [--capture <output-dir> | --smoke-test <output-dir>] [--help]\n";
}

std::string usage(const char* program) {
    return "RX-7 FD3S - Tokyo Garage Drift (B2F)\n" + usage_line(program) +
           "\n"
           "  --mute                  start with audio muted (M toggles)\n"
           "  --ai                    plan and drive from the roof to B2 with the floor map\n"
           "  --neural-ai             drive with the camera-only neural policy\n"
           "  --capture <output-dir>  render the reference frames headlessly, then exit\n"
           "  --smoke-test <out-dir>  drive, resize and capture the live game window, then exit\n"
           "  -h, --help              show this help\n"
           "\n"
           "keys: W/up throttle  S/down brake  A D/left right steer  space handbrake\n"
           "      shift clutch kick  Q/E shift down/up  T auto/manual  V differential\n"
           "      B engine map  R reset  M mute  C camera  ,/. look  -/= zoom  0 reset zoom\n"
           "      L headlights  K paint  P/esc pause  F fullscreen  G telemetry\n"
           "      X stability assist  H help  N cycle courses  cmd+Q/ctrl+Q quit\n"
           "pad:  RT throttle  LT brake  left stick steer  right stick look & zoom\n"
           "      A handbrake  X clutch  LB/RB shift  B reset  Y camera  back mute\n"
           "      start pause  d-pad up level\n";
}

}  // namespace app
