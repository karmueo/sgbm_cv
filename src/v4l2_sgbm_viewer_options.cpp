/**
 * @file v4l2_sgbm_viewer_options.cpp
 * @brief 实时 V4L2 StereoSGBM 查看器的命令行解析实现。
 */

#include "sgbm_app/v4l2_sgbm_viewer_options.hpp"

#include <ostream>
#include <stdexcept>

namespace sgbm_app {
namespace {

/**
 * @brief 解析整数选项值。
 * @param value 待解析文本。
 * @param option_name 用于错误信息的选项名。
 * @return 解析后的整数。
 */
int parseInteger(const std::string& value, const std::string& option_name) {
    std::size_t consumed = 0;
    int parsed = 0;
    try {
        parsed = std::stoi(value, &consumed);
    } catch (const std::exception&) {
        throw std::runtime_error("invalid integer for " + option_name);
    }

    if (consumed != value.size()) {
        throw std::runtime_error("invalid integer for " + option_name);
    }

    return parsed;
}

/**
 * @brief 解析正整数选项值。
 * @param value 待解析文本。
 * @param option_name 用于错误信息的选项名。
 * @return 解析后的正整数。
 */
int parsePositiveInteger(const std::string& value, const std::string& option_name) {
    const int parsed = parseInteger(value, option_name);
    if (parsed <= 0) {
        throw std::runtime_error(option_name + " must be a positive integer");
    }
    return parsed;
}

/**
 * @brief 解析浮点选项值。
 * @param value 待解析文本。
 * @param option_name 用于错误信息的选项名。
 * @return 解析后的浮点数。
 */
double parseFloatingPoint(const std::string& value, const std::string& option_name) {
    std::size_t consumed = 0;
    double parsed = 0.0;
    try {
        parsed = std::stod(value, &consumed);
    } catch (const std::exception&) {
        throw std::runtime_error("invalid floating-point value for " + option_name);
    }

    if (consumed != value.size()) {
        throw std::runtime_error("invalid floating-point value for " + option_name);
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

V4l2SgbmViewerOptions parseV4l2SgbmViewerArgs(int argc, char** argv) {
    V4l2SgbmViewerOptions options;
    options.capture.camchain_path = "stereo-camchain.yaml";
    options.capture.window_name = "V4L2 SGBM Viewer";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            options.show_help = true;
        } else if (arg == "--device") {
            options.capture.device = requireValue(argc, argv, i, arg);
            if (options.capture.device.empty()) {
                throw std::runtime_error("--device must not be empty");
            }
        } else if (arg == "--width") {
            options.capture.width = parsePositiveInteger(requireValue(argc, argv, i, arg), arg);
        } else if (arg == "--height") {
            options.capture.height = parsePositiveInteger(requireValue(argc, argv, i, arg), arg);
        } else if (arg == "--fps") {
            options.capture.fps = parsePositiveInteger(requireValue(argc, argv, i, arg), arg);
        } else if (arg == "--camchain") {
            options.capture.camchain_path = requireValue(argc, argv, i, arg);
            if (options.capture.camchain_path.empty()) {
                throw std::runtime_error("--camchain must not be empty");
            }
        } else if (arg == "--window-name") {
            options.capture.window_name = requireValue(argc, argv, i, arg);
            if (options.capture.window_name.empty()) {
                throw std::runtime_error("--window-name must not be empty");
            }
        } else if (arg == "--mode") {
            options.sgbm.mode = requireValue(argc, argv, i, arg);
        } else if (arg == "--min-disparity") {
            options.sgbm.min_disparity = parseInteger(requireValue(argc, argv, i, arg), arg);
        } else if (arg == "--num-disparities") {
            options.sgbm.num_disparities = parseInteger(requireValue(argc, argv, i, arg), arg);
        } else if (arg == "--block-size") {
            options.sgbm.block_size = parseInteger(requireValue(argc, argv, i, arg), arg);
        } else if (arg == "--p1") {
            options.sgbm.p1 = parseInteger(requireValue(argc, argv, i, arg), arg);
        } else if (arg == "--p2") {
            options.sgbm.p2 = parseInteger(requireValue(argc, argv, i, arg), arg);
        } else if (arg == "--uniqueness-ratio") {
            options.sgbm.uniqueness_ratio = parseInteger(requireValue(argc, argv, i, arg), arg);
        } else if (arg == "--speckle-window-size") {
            options.sgbm.speckle_window_size = parseInteger(requireValue(argc, argv, i, arg), arg);
        } else if (arg == "--speckle-range") {
            options.sgbm.speckle_range = parseInteger(requireValue(argc, argv, i, arg), arg);
        } else if (arg == "--disp12-max-diff") {
            options.sgbm.disp12_max_diff = parseInteger(requireValue(argc, argv, i, arg), arg);
        } else if (arg == "--pre-filter-cap") {
            options.sgbm.pre_filter_cap = parseInteger(requireValue(argc, argv, i, arg), arg);
        } else if (arg == "--median-blur") {
            options.sgbm.median_blur = parseInteger(requireValue(argc, argv, i, arg), arg);
        } else if (arg == "--scale") {
            options.sgbm.scale = parseFloatingPoint(requireValue(argc, argv, i, arg), arg);
        } else if (arg == "--save-dir") {
            options.save_dir = requireValue(argc, argv, i, arg);
            if (options.save_dir.empty()) {
                throw std::runtime_error("--save-dir must not be empty");
            }
        } else {
            throw std::runtime_error("unknown option: " + arg);
        }
    }

    if (options.show_help) {
        return options;
    }
    validateSgbmParameters(options.sgbm);
    return options;
}

void printV4l2SgbmViewerUsage(const char* program, std::ostream& os) {
    os << "Usage: " << program << " [options]\n\n"
       << "Open a V4L2 MJPEG stereo stream, rectify it, compute StereoSGBM, and display "
          "a realtime disparity view.\n\n"
       << "Capture options:\n"
       << "  --device PATH             V4L2 device path (default: /dev/video11)\n"
       << "  --width N                 Combined capture width (default: 3840)\n"
       << "  --height N                Capture height (default: 1080)\n"
       << "  --fps N                   Capture frame rate numerator, N/1 (default: 60)\n"
       << "  --camchain PATH           Kalibr camchain YAML for stereo rectification "
          "(default: stereo-camchain.yaml)\n"
       << "  --window-name NAME        Display window title\n\n"
       << "Output options:\n"
       << "  --save-dir PATH           Directory for frames saved with the s key\n\n"
       << "SGBM options:\n"
       << "  --mode NAME               sgbm, 3way, hh, or hh4 (default: 3way)\n"
       << "  --min-disparity N         Minimum possible disparity (default: 0)\n"
       << "  --num-disparities N       Disparity search range, multiple of 16 (default: 64)\n"
       << "  --block-size N            Matched block size, odd and >= 3 (default: 5)\n"
       << "  --p1 N                    Smoothness penalty P1 (default: 8 * blockSize^2)\n"
       << "  --p2 N                    Smoothness penalty P2 (default: 32 * blockSize^2)\n"
       << "  --uniqueness-ratio N      SGBM uniqueness ratio (default: 10)\n"
       << "  --speckle-window-size N   Speckle filter window size (default: 100)\n"
       << "  --speckle-range N         Speckle filter range (default: 2)\n"
       << "  --disp12-max-diff N       Left-right disparity check threshold (default: 1)\n"
       << "  --pre-filter-cap N        Prefilter cap (default: 31)\n"
       << "  --median-blur N           Optional median blur kernel, odd >= 3; 0 disables "
          "(default: 0)\n"
       << "  --scale FLOAT             Uniform processing scale, > 0 and <= 1.0 "
          "(default: 0.25)\n"
       << "  -h, --help                Show this help text\n\n"
       << "Keys:\n"
       << "  s                         Save current left, right, disparity, and depth images\n"
       << "  q or Esc                  Quit\n";
}

}  // namespace sgbm_app
