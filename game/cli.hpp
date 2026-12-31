// cli.hpp — command-line options, parsed without SDL so tests can check them.
#pragma once

#include <string>

namespace app {

struct Options {
    bool help{false};
    bool mute{false};          ///< start with audio muted
    bool ai{false};            ///< drive with the descent planner or the camera-only policy
    bool neural_only{false};
    std::string capture_dir;   ///< non-empty: headless capture into this directory, then exit
    std::string smoke_dir;     ///< non-empty: run scripted driving in a real window
    std::string error;         ///< non-empty: bad command line, print with usage and exit 2
};

/// Parses argv. macOS passes "-psn_<n>_<n>" when a bundle is launched from Finder; it is
/// ignored. The mutually exclusive capture and smoke options take an output directory.
Options parse_options(int argc, const char* const* argv);

/// One line: the options, for an error message.
std::string usage_line(const char* program);
/// The full --help text (controls included).
std::string usage(const char* program);

}  // namespace app
