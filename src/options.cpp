#include "sgbm_app/options.hpp"

#include <cmath>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>

#include <opencv2/calib3d.hpp>

namespace sgbm_app {

void printUsage(const char* program, std::ostream& output) {
    output
        << "Usage: " << program << " [options]\n\n"
        << "OpenCV StereoSGBM MODE_3WAY stereo disparity application.\n\n"
        << "Options:\n"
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

Options parseArgs(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help" || key == "-h") {
            printUsage(argv[0], std::cout);
            std::exit(0);
        }

        auto requireValue = [&](const std::string& option) -> const char* {
            if (i + 1 >= argc) {
                throw std::runtime_error("missing value for " + option);
            }
            return argv[++i];
        };

        if (key == "--input") {
            options.input_dir = requireValue(key);
        } else if (key == "--output") {
            options.output_dir = requireValue(key);
        } else if (key == "--camchain") {
            options.camchain_path = requireValue(key);
        } else if (key == "--mode") {
            options.mode = requireValue(key);
        } else if (key == "--min-disparity") {
            if (!parseInt(requireValue(key), options.min_disparity)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else if (key == "--num-disparities") {
            if (!parseInt(requireValue(key), options.num_disparities)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else if (key == "--block-size") {
            if (!parseInt(requireValue(key), options.block_size)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else if (key == "--p1") {
            int value = 0;
            if (!parseInt(requireValue(key), value)) {
                throw std::runtime_error("invalid integer for " + key);
            }
            options.p1 = value;
        } else if (key == "--p2") {
            int value = 0;
            if (!parseInt(requireValue(key), value)) {
                throw std::runtime_error("invalid integer for " + key);
            }
            options.p2 = value;
        } else if (key == "--uniqueness-ratio") {
            if (!parseInt(requireValue(key), options.uniqueness_ratio)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else if (key == "--speckle-window-size") {
            if (!parseInt(requireValue(key), options.speckle_window_size)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else if (key == "--speckle-range") {
            if (!parseInt(requireValue(key), options.speckle_range)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else if (key == "--disp12-max-diff") {
            if (!parseInt(requireValue(key), options.disp12_max_diff)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else if (key == "--pre-filter-cap") {
            if (!parseInt(requireValue(key), options.pre_filter_cap)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else if (key == "--median-blur") {
            if (!parseInt(requireValue(key), options.median_blur)) {
                throw std::runtime_error("invalid integer for " + key);
            }
        } else if (key == "--scale") {
            if (!parseDouble(requireValue(key), options.scale)) {
                throw std::runtime_error("invalid floating-point value for " + key);
            }
        } else if (key == "--save-rectified-pairs") {
            options.save_rectified_pairs = true;
        } else {
            throw std::runtime_error("unknown option: " + key);
        }
    }
    return options;
}

int modeValue(const std::string& mode) {
    if (mode == "sgbm") {
        return cv::StereoSGBM::MODE_SGBM;
    }
    if (mode == "3way") {
        return cv::StereoSGBM::MODE_SGBM_3WAY;
    }
    if (mode == "hh") {
        return cv::StereoSGBM::MODE_HH;
    }
    if (mode == "hh4") {
        return cv::StereoSGBM::MODE_HH4;
    }
    throw std::runtime_error("--mode must be one of: sgbm, 3way, hh, hh4");
}

void validateOptions(const Options& options) {
    modeValue(options.mode);
    if (options.num_disparities <= 0 || options.num_disparities % 16 != 0) {
        throw std::runtime_error("--num-disparities must be a positive multiple of 16");
    }
    if (options.block_size < 3 || options.block_size % 2 == 0) {
        throw std::runtime_error("--block-size must be odd and >= 3");
    }
    if (options.p1.has_value() && *options.p1 < 0) {
        throw std::runtime_error("--p1 must be >= 0");
    }
    if (options.p2.has_value() && *options.p2 < 0) {
        throw std::runtime_error("--p2 must be >= 0");
    }
    if (options.p1.has_value() && options.p2.has_value() && *options.p2 < *options.p1) {
        throw std::runtime_error("--p2 should be greater than or equal to --p1");
    }
    if (options.median_blur != 0 && (options.median_blur < 3 || options.median_blur % 2 == 0)) {
        throw std::runtime_error("--median-blur must be 0, or an odd value >= 3");
    }
    if (!std::isfinite(options.scale) || options.scale <= 0.0 || options.scale > 1.0) {
        throw std::runtime_error("--scale must be > 0 and <= 1.0");
    }
}

}  // namespace sgbm_app
