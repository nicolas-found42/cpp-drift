// cli.hpp — command-line options, parsed without SDL so tests can check them.
#pragma once

#include <string>

namespace app {

struct Options {
    bool help{false};
    bool mute{false};          ///< start with audio muted
    std::string capture_dir;   ///< non-empty: headless capture into this directory, then exit
    std::string error;         ///< non-empty: bad command line, print with usage and exit 2
};

/// Parses argv. macOS passes "-psn_<n>_<n>" when a bundle is launched from Finder; it is
/// ignored. Options may come in any order; --capture takes the next argument.
Options parse_options(int argc, const char* const* argv);

/// One line: the options, for an error message.
std::string usage_line(const char* program);
/// The full --help text (controls included).
std::string usage(const char* program);

}  // namespace app
