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
        } else if (arg == "--capture") {
            if (i + 1 >= argc || argv[i + 1] == nullptr || argv[i + 1][0] == '\0' ||
                argv[i + 1][0] == '-') {
                o.error = "--capture needs an output directory";
                return o;
            }
            if (!o.capture_dir.empty()) {
                o.error = "--capture given twice";
                return o;
            }
            o.capture_dir = argv[++i];
        } else if (arg.starts_with("-psn_")) {
            // Finder's process serial number: not ours to interpret.
        } else {
            o.error = "unknown option '" + std::string(arg) + "'";
            return o;
        }
    }
    return o;
}

std::string usage_line(const char* program) {
    const std::string p = program != nullptr && program[0] != '\0' ? program : "rx7drift";
    return "usage: " + p + " [--mute] [--capture <output-dir>] [--help]\n";
}

std::string usage(const char* program) {
    return "RX-7 FD3S - Tokyo Garage Drift (B2F)\n" + usage_line(program) +
           "\n"
           "  --mute                  start with audio muted (M toggles)\n"
           "  --capture <output-dir>  render the reference frames headlessly, then exit\n"
           "  -h, --help              show this help\n"
           "\n"
           "keys: W/up throttle  S/down brake  A D/left right steer  space handbrake\n"
           "      shift clutch kick  Q/E shift down/up  T auto/manual  V differential\n"
           "      B engine map  R reset  M mute  C camera  L headlights  K paint\n"
           "      P/esc pause  F fullscreen  G telemetry  X stability assist  H help\n"
           "      N level (B2 garage / roof deck)  cmd+Q/ctrl+Q quit\n"
           "pad:  RT throttle  LT brake  left stick steer  A handbrake  X clutch\n"
           "      LB/RB shift  B reset  Y camera  back mute  start pause  d-pad up level\n";
}

}  // namespace app
