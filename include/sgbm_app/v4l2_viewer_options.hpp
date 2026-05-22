#pragma once

#include <iosfwd>
#include <string>

namespace sgbm_app {

struct V4l2ViewerOptions {
    std::string device = "/dev/video11";
    int width = 3840;
    int height = 1080;
    int fps = 60;
    std::string camchain_path;
    std::string window_name = "V4L2 MJPEG Viewer";
    bool show_help = false;
};

V4l2ViewerOptions parseV4l2ViewerArgs(int argc, char** argv);

std::string buildV4l2MjpegPipeline(const V4l2ViewerOptions& options);

void printV4l2ViewerUsage(const char* program, std::ostream& os);

}  // namespace sgbm_app
