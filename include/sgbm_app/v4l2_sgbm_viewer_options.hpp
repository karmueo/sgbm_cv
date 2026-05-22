#pragma once

#include "sgbm_app/processing.hpp"
#include "sgbm_app/v4l2_viewer_options.hpp"

#include <iosfwd>

namespace sgbm_app {

struct V4l2SgbmViewerOptions {
    V4l2ViewerOptions capture;
    SgbmParameters sgbm;
    bool show_help = false;
};

V4l2SgbmViewerOptions parseV4l2SgbmViewerArgs(int argc, char** argv);

void printV4l2SgbmViewerUsage(const char* program, std::ostream& os);

}  // namespace sgbm_app
