/**
 * @file v4l2_viewer_options.cpp
 * @brief MJPEG V4L2 查看器的命令行解析实现。
 */

#include "sgbm_app/v4l2_common/v4l2_viewer_options.hpp"

#include <ostream>
#include <stdexcept>

namespace sgbm_app {
namespace {

/**
 * @brief 解析正整数选项值。
 * @param value 待解析文本。
 * @param option_name 用于错误信息的选项名。
 * @return 解析后的正整数。
 */
int parsePositiveInteger(const std::string& value, const std::string& option_name) {
    std::size_t consumed = 0;
    int parsed = 0;
    try {
        parsed = std::stoi(value, &consumed);
    } catch (const std::exception&) {
        throw std::runtime_error(option_name + " must be a positive integer");
    }

    if (consumed != value.size() || parsed <= 0) {
        throw std::runtime_error(option_name + " must be a positive integer");
    }

    return parsed;
}

/**
 * @brief 获取某个选项的下一个命令行参数值。
 * @param argc 参数个数。
 * @param argv 参数数组。
 * @param index 当前参数下标，会更新为已消费的值。
 * @param option_name 用于错误信息的选项名。
 * @return 下一个参数值。
 */
std::string requireValue(int argc, char** argv, int& index, const std::string& option_name) {
    if (index + 1 >= argc) {
        throw std::runtime_error("missing value for " + option_name);
    }
    ++index;
    return argv[index];
}

}  // namespace

V4l2ViewerOptions parseV4l2ViewerArgs(int argc, char** argv) {
    V4l2ViewerOptions options;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            options.show_help = true;
        } else if (arg == "--device") {
            options.device = requireValue(argc, argv, i, arg);
            if (options.device.empty()) {
                throw std::runtime_error("--device must not be empty");
            }
        } else if (arg == "--width") {
            options.width = parsePositiveInteger(requireValue(argc, argv, i, arg), arg);
        } else if (arg == "--height") {
            options.height = parsePositiveInteger(requireValue(argc, argv, i, arg), arg);
        } else if (arg == "--fps") {
            options.fps = parsePositiveInteger(requireValue(argc, argv, i, arg), arg);
        } else if (arg == "--camchain") {
            options.camchain_path = requireValue(argc, argv, i, arg);
            if (options.camchain_path.empty()) {
                throw std::runtime_error("--camchain must not be empty");
            }
        } else if (arg == "--window-name") {
            options.window_name = requireValue(argc, argv, i, arg);
            if (options.window_name.empty()) {
                throw std::runtime_error("--window-name must not be empty");
            }
        } else {
            throw std::runtime_error("unknown option: " + arg);
        }
    }

    return options;
}

std::string buildV4l2MjpegPipeline(const V4l2ViewerOptions& options) {
    return "v4l2src device=" + options.device +
           " ! image/jpeg,width=" + std::to_string(options.width) +
           ",height=" + std::to_string(options.height) +
           ",framerate=" + std::to_string(options.fps) +
           "/1 ! jpegdec ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true "
           "max-buffers=1 sync=false";
}

void printV4l2ViewerUsage(const char* program, std::ostream& os) {
    os << "Usage: " << program << " [options]\n\n"
       << "Open a V4L2 MJPEG camera stream and display it with OpenCV.\n\n"
       << "Options:\n"
       << "  --device PATH       V4L2 device path (default: /dev/video11)\n"
       << "  --width N           Capture width (default: 3840)\n"
       << "  --height N          Capture height (default: 1080)\n"
       << "  --fps N             Capture frame rate numerator, N/1 (default: 60)\n"
       << "  --camchain PATH     Optional Kalibr camchain YAML for stereo rectification\n"
       << "  --window-name NAME  Display window title\n"
       << "  -h, --help          Show this help text\n\n"
       << "Keys:\n"
       << "  q or Esc            Quit\n";
}

}  // namespace sgbm_app
