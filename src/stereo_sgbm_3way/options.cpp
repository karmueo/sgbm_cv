/**
 * @file options.cpp
 * @brief 批处理 StereoSGBM 的命令行解析实现。
 */

#include "sgbm_app/stereo_sgbm_3way/options.hpp"

#include "sgbm_app/common/config_file.hpp"
#include "sgbm_app/common/processing.hpp"

#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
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

std::string requireValue(int argc, char** argv, int& index, const std::string& option_name) {
    if (index + 1 >= argc) {
        throw std::runtime_error("missing value for " + option_name);
    }
    ++index;
    return argv[index];
}

void parseCliOptions(int argc,
                     char** argv,
                     CliParseMode mode,
                     Options& options,
                     ConfigDiscovery& discovery);

}  // namespace

void printUsage(const char* program, std::ostream& output) {
    output
        << "Usage: " << program << " [options]\n\n"
        << "OpenCV StereoSGBM MODE_3WAY stereo disparity application.\n\n"
        << "Options:\n"
        << "  --config PATH            YAML config file; command line options override it\n"
        << "  --input PATH             Input stereo image directory (default: Examples/stereo)\n"
        << "  --output PATH            Output disparity image directory (default: disparities)\n"
        << "  --camchain PATH          Optional Kalibr stereo camchain YAML for input rectification\n"
        << "  --mode NAME              sgbm, 3way, hh, or hh4 (default: 3way)\n"
        << "  --min-disparity N        Minimum possible disparity (default: 0)\n"
        << "  --num-disparities N      Disparity search range, multiple of 16 (default: 64)\n"
        << "  --block-size N           Matched block size, odd and >= 3 (default: 5)\n"
        << "  --p1 N                   Smoothness penalty P1 (default: 8 * blockSize^2)\n"
        << "  --p2 N                   Smoothness penalty P2 (default: 32 * blockSize^2)\n"
        << "  --uniqueness-ratio N     SGBM uniqueness ratio (default: 10)\n"
        << "  --speckle-window-size N  Speckle filter window size (default: 100)\n"
        << "  --speckle-range N        Speckle filter range (default: 2)\n"
        << "  --disp12-max-diff N      Left-right disparity check threshold (default: 1)\n"
        << "  --pre-filter-cap N       Prefilter cap (default: 31)\n"
        << "  --median-blur N          Optional median blur kernel, odd >= 3; 0 disables (default: 0)\n"
        << "  --scale FLOAT            Uniform image scale, > 0 and <= 1.0 (default: 0.25)\n"
        << "  --save-rectified-pairs   Save left/right rectified pair images side by side\n"
        << "  --save-point-clouds      Save ASCII PLY point clouds using --camchain calibration\n"
        << "  --wls-filter             Apply optional ximgproc WLS disparity filtering\n"
        << "  --wls-lambda FLOAT       WLS smoothness strength (default: 8000)\n"
        << "  --wls-sigma-color FLOAT  WLS color sigma (default: 1.5)\n"
        << "  --point-cloud-min-depth FLOAT  Minimum point cloud depth in meters (default: 0.0)\n"
        << "  --point-cloud-max-depth FLOAT  Maximum point cloud depth in meters (default: 5.0)\n"
        << "  --point-cloud-edge-margin N  Pixel border to discard before PLY output (default: 2)\n"
        << "  --point-cloud-min-component-area N  Minimum valid region size; 0 disables (default: 64)\n"
        << "  --help                   Show this message\n";
}

bool parseInt(const std::string& text, int& value) {
    try {
        size_t parsed = 0;
        int result = std::stoi(text, &parsed);
        if (parsed != text.size()) {
            return false;
        }
        value = result;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool parseDouble(const std::string& text, double& value) {
    try {
        size_t parsed = 0;
        double result = std::stod(text, &parsed);
        if (parsed != text.size()) {
            return false;
        }
        value = result;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

SgbmParameters sgbmParametersFromOptions(const Options& options) {
    SgbmParameters parameters;
    parameters.mode = options.mode;
    parameters.min_disparity = options.min_disparity;
    parameters.num_disparities = options.num_disparities;
    parameters.block_size = options.block_size;
    parameters.p1 = options.p1;
    parameters.p2 = options.p2;
    parameters.uniqueness_ratio = options.uniqueness_ratio;
    parameters.speckle_window_size = options.speckle_window_size;
    parameters.speckle_range = options.speckle_range;
    parameters.disp12_max_diff = options.disp12_max_diff;
    parameters.pre_filter_cap = options.pre_filter_cap;
    parameters.median_blur = options.median_blur;
    parameters.scale = options.scale;
    parameters.wls_filter = options.wls_filter;
    parameters.wls_lambda = options.wls_lambda;
    parameters.wls_sigma_color = options.wls_sigma_color;
    return parameters;
}

cv::Ptr<cv::StereoSGBM> createMatcher(const Options& options) {
    return createMatcher(sgbmParametersFromOptions(options));
}

namespace {

void applyBatchConfig(const cv::FileNode& section,
                      const fs::path& config_dir,
                      Options& options) {
    rejectUnknownFields(section, "batch", {"input", "camchain"});

    if (!section["input"].empty()) {
        const std::string input = readConfigString(section, "batch", "input");
        if (input.empty()) {
            throw std::runtime_error("config field batch.input must not be empty");
        }
        options.input_dir = resolveConfigPath(config_dir, input);
    }
    if (!section["camchain"].empty()) {
        const std::string camchain = readConfigString(section, "batch", "camchain");
        if (camchain.empty()) {
            throw std::runtime_error("config field batch.camchain must not be empty");
        }
        options.camchain_path = resolveConfigPath(config_dir, camchain);
    }
}

void applyOutputConfig(const cv::FileNode& section,
                       const fs::path& config_dir,
                       Options& options) {
    rejectUnknownFields(section, "output",
                        {"dir", "save_rectified_pairs", "save_point_clouds",
                         "point_cloud_min_depth", "point_cloud_max_depth",
                         "point_cloud_edge_margin", "point_cloud_min_component_area"});

    if (!section["dir"].empty()) {
        const std::string output_dir = readConfigString(section, "output", "dir");
        if (output_dir.empty()) {
            throw std::runtime_error("config field output.dir must not be empty");
        }
        options.output_dir = resolveConfigPath(config_dir, output_dir);
    }
    if (!section["save_rectified_pairs"].empty()) {
        options.save_rectified_pairs =
            readConfigBool(section, "output", "save_rectified_pairs");
    }
    if (!section["save_point_clouds"].empty()) {
        options.save_point_clouds = readConfigBool(section, "output", "save_point_clouds");
    }
    if (!section["point_cloud_min_depth"].empty()) {
        options.point_cloud_min_depth =
            readConfigDouble(section, "output", "point_cloud_min_depth");
    }
    if (!section["point_cloud_max_depth"].empty()) {
        options.point_cloud_max_depth =
            readConfigDouble(section, "output", "point_cloud_max_depth");
    }
    if (!section["point_cloud_edge_margin"].empty()) {
        options.point_cloud_edge_margin =
            readConfigInteger(section, "output", "point_cloud_edge_margin");
    }
    if (!section["point_cloud_min_component_area"].empty()) {
        options.point_cloud_min_component_area =
            readConfigInteger(section, "output", "point_cloud_min_component_area");
    }
}

void applySgbmConfig(const cv::FileNode& section, Options& options) {
    rejectUnknownFields(section, "sgbm",
                        {"mode", "min_disparity", "num_disparities", "block_size", "p1", "p2",
                         "uniqueness_ratio", "speckle_window_size", "speckle_range",
                         "disp12_max_diff", "pre_filter_cap", "median_blur", "scale",
                         "wls_filter"});

    if (!section["mode"].empty()) {
        options.mode = readConfigString(section, "sgbm", "mode");
    }
    if (!section["min_disparity"].empty()) {
        options.min_disparity = readConfigInteger(section, "sgbm", "min_disparity");
    }
    if (!section["num_disparities"].empty()) {
        options.num_disparities = readConfigInteger(section, "sgbm", "num_disparities");
    }
    if (!section["block_size"].empty()) {
        options.block_size = readConfigInteger(section, "sgbm", "block_size");
    }
    if (!section["p1"].empty()) {
        options.p1 = readConfigInteger(section, "sgbm", "p1");
    }
    if (!section["p2"].empty()) {
        options.p2 = readConfigInteger(section, "sgbm", "p2");
    }
    if (!section["uniqueness_ratio"].empty()) {
        options.uniqueness_ratio = readConfigInteger(section, "sgbm", "uniqueness_ratio");
    }
    if (!section["speckle_window_size"].empty()) {
        options.speckle_window_size =
            readConfigInteger(section, "sgbm", "speckle_window_size");
    }
    if (!section["speckle_range"].empty()) {
        options.speckle_range = readConfigInteger(section, "sgbm", "speckle_range");
    }
    if (!section["disp12_max_diff"].empty()) {
        options.disp12_max_diff = readConfigInteger(section, "sgbm", "disp12_max_diff");
    }
    if (!section["pre_filter_cap"].empty()) {
        options.pre_filter_cap = readConfigInteger(section, "sgbm", "pre_filter_cap");
    }
    if (!section["median_blur"].empty()) {
        options.median_blur = readConfigInteger(section, "sgbm", "median_blur");
    }
    if (!section["scale"].empty()) {
        options.scale = readConfigDouble(section, "sgbm", "scale");
    }
    if (!section["wls_filter"].empty()) {
        const cv::FileNode wls_filter = section["wls_filter"];
        if (!wls_filter.isMap()) {
            options.wls_filter = readConfigBool(section, "sgbm", "wls_filter");
        } else {
            rejectUnknownFields(wls_filter, "sgbm.wls_filter",
                                {"enabled", "lambda", "sigma_color"});
            if (!wls_filter["enabled"].empty()) {
                options.wls_filter =
                    readConfigBool(wls_filter, "sgbm.wls_filter", "enabled");
            }
            if (!wls_filter["lambda"].empty()) {
                options.wls_lambda =
                    readConfigDouble(wls_filter, "sgbm.wls_filter", "lambda");
            }
            if (!wls_filter["sigma_color"].empty()) {
                options.wls_sigma_color =
                    readConfigDouble(wls_filter, "sgbm.wls_filter", "sigma_color");
            }
        }
    }
}

void applyConfigFile(const std::string& config_path, Options& options) {
    cv::FileStorage storage = openConfigStorage(config_path);
    const fs::path config_dir = fs::path(config_path).parent_path();
    const cv::FileNode root = storage.root();
    rejectUnknownFields(root, "root", {"batch", "output", "sgbm", "opencl"});
    applyBatchConfig(root["batch"], config_dir, options);
    applyOutputConfig(root["output"], config_dir, options);
    applySgbmConfig(root["sgbm"], options);
}

void parseCliOptions(int argc,
                     char** argv,
                     CliParseMode mode,
                     Options& options,
                     ConfigDiscovery& discovery) {
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help" || key == "-h") {
            discovery.show_help = true;
        } else if (key == "--config") {
            const std::string value = requireValue(argc, argv, i, key);
            if (value.empty()) {
                throw std::runtime_error("--config must not be empty");
            }
            if (mode == CliParseMode::discover_config) {
                if (discovery.has_config_path) {
                    throw std::runtime_error("--config may only be specified once");
                }
                discovery.has_config_path = true;
                discovery.config_path = value;
            }
        } else if (key == "--input") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options) {
                options.input_dir = value;
            }
        } else if (key == "--output") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options) {
                options.output_dir = value;
            }
        } else if (key == "--camchain") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options) {
                options.camchain_path = value;
            }
        } else if (key == "--mode") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options) {
                options.mode = value;
            }
        } else if (key == "--min-disparity") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options &&
                !parseInt(value, options.min_disparity)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else if (key == "--num-disparities") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options &&
                !parseInt(value, options.num_disparities)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else if (key == "--block-size") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options && !parseInt(value, options.block_size)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else if (key == "--p1") {
            const std::string text = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options) {
                int value = 0;
                if (!parseInt(text, value)) {
                    throw std::runtime_error("invalid integer for " + key);
                }
                options.p1 = value;
            }
        } else if (key == "--p2") {
            const std::string text = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options) {
                int value = 0;
                if (!parseInt(text, value)) {
                    throw std::runtime_error("invalid integer for " + key);
                }
                options.p2 = value;
            }
        } else if (key == "--uniqueness-ratio") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options &&
                !parseInt(value, options.uniqueness_ratio)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else if (key == "--speckle-window-size") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options &&
                !parseInt(value, options.speckle_window_size)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else if (key == "--speckle-range") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options &&
                !parseInt(value, options.speckle_range)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else if (key == "--disp12-max-diff") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options &&
                !parseInt(value, options.disp12_max_diff)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else if (key == "--pre-filter-cap") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options &&
                !parseInt(value, options.pre_filter_cap)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else if (key == "--median-blur") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options && !parseInt(value, options.median_blur)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else if (key == "--scale") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options && !parseDouble(value, options.scale)) {
                throw std::runtime_error("invalid floating-point value for " + key);
            }
        } else if (key == "--save-rectified-pairs") {
            if (mode == CliParseMode::apply_options) {
                options.save_rectified_pairs = true;
            }
        } else if (key == "--save-point-clouds") {
            if (mode == CliParseMode::apply_options) {
                options.save_point_clouds = true;
            }
        } else if (key == "--wls-filter") {
            if (mode == CliParseMode::apply_options) {
                options.wls_filter = true;
            }
        } else if (key == "--wls-lambda") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options && !parseDouble(value, options.wls_lambda)) {
                throw std::runtime_error("invalid floating-point value for " + key);
            }
        } else if (key == "--wls-sigma-color") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options &&
                !parseDouble(value, options.wls_sigma_color)) {
                throw std::runtime_error("invalid floating-point value for " + key);
            }
        } else if (key == "--point-cloud-min-depth") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options &&
                !parseDouble(value, options.point_cloud_min_depth)) {
                throw std::runtime_error("invalid floating-point value for " + key);
            }
        } else if (key == "--point-cloud-max-depth") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options &&
                !parseDouble(value, options.point_cloud_max_depth)) {
                throw std::runtime_error("invalid floating-point value for " + key);
            }
        } else if (key == "--point-cloud-edge-margin") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options &&
                !parseInt(value, options.point_cloud_edge_margin)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else if (key == "--point-cloud-min-component-area") {
            const std::string value = requireValue(argc, argv, i, key);
            if (mode == CliParseMode::apply_options &&
                !parseInt(value, options.point_cloud_min_component_area)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else {
            throw std::runtime_error("unknown option: " + key);
        }
    }
}

}  // namespace

Options parseArgs(int argc, char** argv) {
    Options options;
    ConfigDiscovery discovery;
    parseCliOptions(argc, argv, CliParseMode::discover_config, options, discovery);

    if (discovery.show_help) {
        printUsage(argv[0], std::cout);
        std::exit(0);
    }
    if (discovery.has_config_path) {
        applyConfigFile(discovery.config_path, options);
    }

    parseCliOptions(argc, argv, CliParseMode::apply_options, options, discovery);
    return options;
}

void validateOptions(const Options& options) {
    validateSgbmParameters(sgbmParametersFromOptions(options));
#ifndef SGBM_APP_HAS_XIMGPROC
    if (options.wls_filter) {
        throw std::runtime_error("--wls-filter requires OpenCV ximgproc support");
    }
#endif
    if (!std::isfinite(options.wls_lambda) || options.wls_lambda <= 0.0) {
        throw std::runtime_error("--wls-lambda must be > 0");
    }
    if (!std::isfinite(options.wls_sigma_color) || options.wls_sigma_color <= 0.0) {
        throw std::runtime_error("--wls-sigma-color must be > 0");
    }
    if (!std::isfinite(options.point_cloud_min_depth) ||
        options.point_cloud_min_depth < 0.0) {
        throw std::runtime_error("--point-cloud-min-depth must be >= 0");
    }
    if (!std::isfinite(options.point_cloud_max_depth) || options.point_cloud_max_depth <= 0.0) {
        throw std::runtime_error("--point-cloud-max-depth must be > 0");
    }
    if (options.point_cloud_min_depth > options.point_cloud_max_depth) {
        throw std::runtime_error("--point-cloud-min-depth must be <= --point-cloud-max-depth");
    }
    if (options.point_cloud_edge_margin < 0) {
        throw std::runtime_error("--point-cloud-edge-margin must be >= 0");
    }
    if (options.point_cloud_min_component_area < 0) {
        throw std::runtime_error("--point-cloud-min-component-area must be >= 0");
    }
}

}  // namespace sgbm_app
