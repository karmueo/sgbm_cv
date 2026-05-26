/**
 * @file v4l2_sgbm_viewer_options.cpp
 * @brief 实时 V4L2 StereoSGBM 查看器的命令行和配置文件解析实现。
 */

#include "sgbm_app/v4l2_sgbm_viewer/v4l2_sgbm_viewer_options.hpp"

#include "sgbm_app/common/config_file.hpp"

#include <filesystem>
#include <ostream>
#include <stdexcept>

namespace sgbm_app {
namespace {

namespace fs = std::filesystem;

enum class CliParseMode {
    discover_config,
    apply_options,
};

struct ConfigDiscovery {
    bool show_help = false;
    bool has_config_path = false;
    std::string config_path;
};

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

void applyCaptureConfig(const cv::FileNode& section,
                        const fs::path& config_dir,
                        V4l2SgbmViewerOptions& options) {
    rejectUnknownFields(section, "capture",
                        {"device", "width", "height", "fps", "camchain", "window_name"});

    if (!section["device"].empty()) {
        options.capture.device = readConfigString(section, "capture", "device");
        if (options.capture.device.empty()) {
            throw std::runtime_error("config field capture.device must not be empty");
        }
    }
    if (!section["width"].empty()) {
        options.capture.width = readConfigInteger(section, "capture", "width");
        if (options.capture.width <= 0) {
            throw std::runtime_error("config field capture.width must be a positive integer");
        }
    }
    if (!section["height"].empty()) {
        options.capture.height = readConfigInteger(section, "capture", "height");
        if (options.capture.height <= 0) {
            throw std::runtime_error("config field capture.height must be a positive integer");
        }
    }
    if (!section["fps"].empty()) {
        options.capture.fps = readConfigInteger(section, "capture", "fps");
        if (options.capture.fps <= 0) {
            throw std::runtime_error("config field capture.fps must be a positive integer");
        }
    }
    if (!section["camchain"].empty()) {
        const std::string camchain = readConfigString(section, "capture", "camchain");
        if (camchain.empty()) {
            throw std::runtime_error("config field capture.camchain must not be empty");
        }
        options.capture.camchain_path = resolveConfigPath(config_dir, camchain);
    }
    if (!section["window_name"].empty()) {
        options.capture.window_name = readConfigString(section, "capture", "window_name");
        if (options.capture.window_name.empty()) {
            throw std::runtime_error("config field capture.window_name must not be empty");
        }
    }
}

void applyOutputConfig(const cv::FileNode& section,
                       const fs::path& config_dir,
                       V4l2SgbmViewerOptions& options) {
    rejectUnknownFields(section, "output", {"save_dir"});

    if (!section["save_dir"].empty()) {
        const std::string save_dir = readConfigString(section, "output", "save_dir");
        if (save_dir.empty()) {
            throw std::runtime_error("config field output.save_dir must not be empty");
        }
        options.save_dir = resolveConfigPath(config_dir, save_dir);
    }
}

void applySgbmConfig(const cv::FileNode& section, V4l2SgbmViewerOptions& options) {
    rejectUnknownFields(section, "sgbm",
                        {"mode", "min_disparity", "num_disparities", "block_size", "p1", "p2",
                         "uniqueness_ratio", "speckle_window_size", "speckle_range",
                         "disp12_max_diff", "pre_filter_cap", "median_blur", "scale",
                         "wls_filter"});

    if (!section["mode"].empty()) {
        options.sgbm.mode = readConfigString(section, "sgbm", "mode");
    }
    if (!section["min_disparity"].empty()) {
        options.sgbm.min_disparity = readConfigInteger(section, "sgbm", "min_disparity");
    }
    if (!section["num_disparities"].empty()) {
        options.sgbm.num_disparities = readConfigInteger(section, "sgbm", "num_disparities");
    }
    if (!section["block_size"].empty()) {
        options.sgbm.block_size = readConfigInteger(section, "sgbm", "block_size");
    }
    if (!section["p1"].empty()) {
        options.sgbm.p1 = readConfigInteger(section, "sgbm", "p1");
    }
    if (!section["p2"].empty()) {
        options.sgbm.p2 = readConfigInteger(section, "sgbm", "p2");
    }
    if (!section["uniqueness_ratio"].empty()) {
        options.sgbm.uniqueness_ratio = readConfigInteger(section, "sgbm", "uniqueness_ratio");
    }
    if (!section["speckle_window_size"].empty()) {
        options.sgbm.speckle_window_size =
            readConfigInteger(section, "sgbm", "speckle_window_size");
    }
    if (!section["speckle_range"].empty()) {
        options.sgbm.speckle_range = readConfigInteger(section, "sgbm", "speckle_range");
    }
    if (!section["disp12_max_diff"].empty()) {
        options.sgbm.disp12_max_diff = readConfigInteger(section, "sgbm", "disp12_max_diff");
    }
    if (!section["pre_filter_cap"].empty()) {
        options.sgbm.pre_filter_cap = readConfigInteger(section, "sgbm", "pre_filter_cap");
    }
    if (!section["median_blur"].empty()) {
        options.sgbm.median_blur = readConfigInteger(section, "sgbm", "median_blur");
    }
    if (!section["scale"].empty()) {
        options.sgbm.scale = readConfigDouble(section, "sgbm", "scale");
    }
    if (!section["wls_filter"].empty()) {
        const cv::FileNode wls_filter = section["wls_filter"];
        if (!wls_filter.isMap()) {
            options.sgbm.wls_filter = readConfigBool(section, "sgbm", "wls_filter");
        } else {
            rejectUnknownFields(wls_filter, "sgbm.wls_filter",
                                {"enabled", "lambda", "sigma_color"});
            if (!wls_filter["enabled"].empty()) {
                options.sgbm.wls_filter =
                    readConfigBool(wls_filter, "sgbm.wls_filter", "enabled");
            }
            if (!wls_filter["lambda"].empty()) {
                options.sgbm.wls_lambda =
                    readConfigDouble(wls_filter, "sgbm.wls_filter", "lambda");
            }
            if (!wls_filter["sigma_color"].empty()) {
                options.sgbm.wls_sigma_color =
                    readConfigDouble(wls_filter, "sgbm.wls_filter", "sigma_color");
            }
        }
    }
}

void applyConfigFile(const std::string& config_path, V4l2SgbmViewerOptions& options) {
    cv::FileStorage storage = openConfigStorage(config_path);
    const fs::path config_dir = fs::path(config_path).parent_path();
    const cv::FileNode root = storage.root();
    rejectUnknownFields(root, "root", {"capture", "output", "sgbm"});
    applyCaptureConfig(root["capture"], config_dir, options);
    applyOutputConfig(root["output"], config_dir, options);
    applySgbmConfig(root["sgbm"], options);
}

void parseCliOptions(int argc,
                     char** argv,
                     CliParseMode mode,
                     V4l2SgbmViewerOptions& options,
                     ConfigDiscovery& discovery) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            options.show_help = true;
            discovery.show_help = true;
        } else if (arg == "--config") {
            const std::string config_path = requireValue(argc, argv, i, arg);
            if (config_path.empty()) {
                throw std::runtime_error("--config must not be empty");
            }
            if (mode == CliParseMode::discover_config) {
                if (discovery.has_config_path) {
                    throw std::runtime_error("--config may only be specified once");
                }
                discovery.has_config_path = true;
                discovery.config_path = config_path;
            }
        } else if (arg == "--device") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.capture.device = value;
                if (options.capture.device.empty()) {
                    throw std::runtime_error("--device must not be empty");
                }
            }
        } else if (arg == "--width") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.capture.width = parsePositiveInteger(value, arg);
            }
        } else if (arg == "--height") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.capture.height = parsePositiveInteger(value, arg);
            }
        } else if (arg == "--fps") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.capture.fps = parsePositiveInteger(value, arg);
            }
        } else if (arg == "--camchain") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.capture.camchain_path = value;
                if (options.capture.camchain_path.empty()) {
                    throw std::runtime_error("--camchain must not be empty");
                }
            }
        } else if (arg == "--window-name") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.capture.window_name = value;
                if (options.capture.window_name.empty()) {
                    throw std::runtime_error("--window-name must not be empty");
                }
            }
        } else if (arg == "--mode") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.sgbm.mode = value;
            }
        } else if (arg == "--min-disparity") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.sgbm.min_disparity = parseInteger(value, arg);
            }
        } else if (arg == "--num-disparities") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.sgbm.num_disparities = parseInteger(value, arg);
            }
        } else if (arg == "--block-size") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.sgbm.block_size = parseInteger(value, arg);
            }
        } else if (arg == "--p1") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.sgbm.p1 = parseInteger(value, arg);
            }
        } else if (arg == "--p2") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.sgbm.p2 = parseInteger(value, arg);
            }
        } else if (arg == "--uniqueness-ratio") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.sgbm.uniqueness_ratio = parseInteger(value, arg);
            }
        } else if (arg == "--speckle-window-size") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.sgbm.speckle_window_size = parseInteger(value, arg);
            }
        } else if (arg == "--speckle-range") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.sgbm.speckle_range = parseInteger(value, arg);
            }
        } else if (arg == "--disp12-max-diff") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.sgbm.disp12_max_diff = parseInteger(value, arg);
            }
        } else if (arg == "--pre-filter-cap") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.sgbm.pre_filter_cap = parseInteger(value, arg);
            }
        } else if (arg == "--median-blur") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.sgbm.median_blur = parseInteger(value, arg);
            }
        } else if (arg == "--scale") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.sgbm.scale = parseFloatingPoint(value, arg);
            }
        } else if (arg == "--wls-filter") {
            if (mode == CliParseMode::apply_options) {
                options.sgbm.wls_filter = true;
            }
        } else if (arg == "--wls-lambda") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.sgbm.wls_lambda = parseFloatingPoint(value, arg);
            }
        } else if (arg == "--wls-sigma-color") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.sgbm.wls_sigma_color = parseFloatingPoint(value, arg);
            }
        } else if (arg == "--save-dir") {
            const std::string value = requireValue(argc, argv, i, arg);
            if (mode == CliParseMode::apply_options) {
                options.save_dir = value;
                if (options.save_dir.empty()) {
                    throw std::runtime_error("--save-dir must not be empty");
                }
            }
        } else {
            throw std::runtime_error("unknown option: " + arg);
        }
    }
}

}  // namespace

V4l2SgbmViewerOptions parseV4l2SgbmViewerArgs(int argc, char** argv) {
    V4l2SgbmViewerOptions options;
    options.capture.camchain_path = "stereo-camchain.yaml";
    options.capture.window_name = "V4L2 SGBM Viewer";

    ConfigDiscovery discovery;
    parseCliOptions(argc, argv, CliParseMode::discover_config, options, discovery);

    if (options.show_help) {
        return options;
    }
    if (discovery.has_config_path) {
        applyConfigFile(discovery.config_path, options);
    }

    parseCliOptions(argc, argv, CliParseMode::apply_options, options, discovery);

    validateSgbmParameters(options.sgbm);
    return options;
}

void printV4l2SgbmViewerUsage(const char* program, std::ostream& os) {
    os << "Usage: " << program << " [options]\n\n"
       << "Open a V4L2 MJPEG stereo stream, rectify it, compute StereoSGBM, and display "
          "a realtime disparity view.\n\n"
       << "General options:\n"
       << "  --config PATH             YAML config file; command line options override it\n"
       << "  -h, --help                Show this help text\n\n"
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
       << "  --wls-filter              Apply optional ximgproc WLS disparity filtering\n"
       << "  --wls-lambda FLOAT        WLS smoothness strength (default: 8000)\n"
       << "  --wls-sigma-color FLOAT   WLS color sigma (default: 1.5)\n"
       << "\n"
       << "Keys:\n"
       << "  s                         Save current left, right, disparity, and depth images\n"
       << "  q or Esc                  Quit\n";
}

}  // namespace sgbm_app
