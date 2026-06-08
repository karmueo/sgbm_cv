/**
 * @file options.cpp
 * @brief OpenCL feasibility application option parsing.
 */

#include "sgbm_app/stereo_sgbm_opencl/options.hpp"

#include "sgbm_app/common/config_file.hpp"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace sgbm_app {

void validateOpenClBackend(const std::string& backend);

namespace {

namespace fs = std::filesystem;

std::string requireValue(int argc, char** argv, int& index, const std::string& option_name) {
    if (index + 1 >= argc) {
        throw std::runtime_error("missing value for " + option_name);
    }
    ++index;
    return argv[index];
}

bool isOpenClValueOption(const std::string& option) {
    return option == "--opencl-platform" || option == "--opencl-device" ||
           option == "--opencl-backend" || option == "--report" ||
           option == "--prime-subsample-rate" || option == "--prime-output-side" ||
           option == "--prime-postprocess" || option == "--prime-pp-radius";
}

bool isBatchValueOption(const std::string& option) {
    return option == "--config" || option == "--input" || option == "--output" ||
           option == "--camchain" || option == "--mode" || option == "--min-disparity" ||
           option == "--num-disparities" || option == "--block-size" || option == "--p1" ||
           option == "--p2" || option == "--uniqueness-ratio" ||
           option == "--speckle-window-size" || option == "--speckle-range" ||
           option == "--disp12-max-diff" || option == "--pre-filter-cap" ||
           option == "--median-blur" || option == "--scale" ||
           option == "--wls-lambda" || option == "--wls-sigma-color" ||
           option == "--point-cloud-min-depth" || option == "--point-cloud-max-depth" ||
           option == "--point-cloud-edge-margin" ||
           option == "--point-cloud-min-component-area";
}

void validatePrimeGifOptions(const PrimeGifOptions& options) {
    if (options.subsample_rate != 2 && options.subsample_rate != 4 &&
        options.subsample_rate != 8) {
        throw std::runtime_error("--prime-subsample-rate must be one of: 2, 4, 8");
    }
    if (options.output_side != "both" && options.output_side != "left_only") {
        throw std::runtime_error("--prime-output-side must be one of: both, left_only");
    }
    if (options.postprocess != "joint_wmf" && options.postprocess != "none") {
        throw std::runtime_error("--prime-postprocess must be one of: joint_wmf, none");
    }
    if (options.pp_radius < 0) {
        throw std::runtime_error("--prime-pp-radius must be >= 0");
    }
}

struct OpenClConfigDiscovery {
    bool has_config_path = false;
    std::string config_path;
};

OpenClConfigDiscovery discoverOpenClConfigPath(int argc, char** argv) {
    OpenClConfigDiscovery discovery;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--config") {
            const std::string value = requireValue(argc, argv, i, key);
            if (value.empty()) {
                throw std::runtime_error("--config must not be empty");
            }
            if (discovery.has_config_path) {
                throw std::runtime_error("--config may only be specified once");
            }
            discovery.has_config_path = true;
            discovery.config_path = value;
        } else if (isOpenClValueOption(key) || isBatchValueOption(key)) {
            ++i;
        }
    }
    return discovery;
}

void applyOpenClConfigFile(const std::string& config_path, OpenClOptions& options) {
    cv::FileStorage storage = openConfigStorage(config_path);
    const fs::path config_dir = fs::path(config_path).parent_path();
    const cv::FileNode opencl = storage.root()["opencl"];
    if (opencl.empty()) {
        return;
    }

    rejectUnknownFields(opencl, "opencl",
                        {"platform", "device", "backend", "allow_cpu",
                         "compare_opencv", "report", "prime"});
    if (!opencl["platform"].empty()) {
        options.opencl_platform = readConfigString(opencl, "opencl", "platform");
        if (options.opencl_platform.empty()) {
            throw std::runtime_error("config field opencl.platform must not be empty");
        }
    }
    if (!opencl["device"].empty()) {
        options.opencl_device = readConfigString(opencl, "opencl", "device");
        if (options.opencl_device.empty()) {
            throw std::runtime_error("config field opencl.device must not be empty");
        }
    }
    if (!opencl["backend"].empty()) {
        options.opencl_backend = readConfigString(opencl, "opencl", "backend");
        validateOpenClBackend(options.opencl_backend);
    }
    if (!opencl["allow_cpu"].empty()) {
        options.allow_cpu_opencl = readConfigBool(opencl, "opencl", "allow_cpu");
    }
    if (!opencl["compare_opencv"].empty()) {
        options.compare_opencv = readConfigBool(opencl, "opencl", "compare_opencv");
    }
    if (!opencl["report"].empty()) {
        const std::string report = readConfigString(opencl, "opencl", "report");
        if (report.empty()) {
            throw std::runtime_error("config field opencl.report must not be empty");
        }
        options.report_path = resolveConfigPath(config_dir, report);
    }
    const cv::FileNode prime = opencl["prime"];
    if (!prime.empty()) {
        rejectUnknownFields(prime, "opencl.prime",
                            {"subsample_rate", "output_side", "postprocess",
                             "pp_radius", "subpixel"});
        if (!prime["subsample_rate"].empty()) {
            options.prime.subsample_rate =
                readConfigInteger(prime, "opencl.prime", "subsample_rate");
        }
        if (!prime["output_side"].empty()) {
            options.prime.output_side =
                readConfigString(prime, "opencl.prime", "output_side");
        }
        if (!prime["postprocess"].empty()) {
            options.prime.postprocess =
                readConfigString(prime, "opencl.prime", "postprocess");
        }
        if (!prime["pp_radius"].empty()) {
            options.prime.pp_radius = readConfigInteger(prime, "opencl.prime", "pp_radius");
        }
        if (!prime["subpixel"].empty()) {
            options.prime.subpixel = readConfigBool(prime, "opencl.prime", "subpixel");
        }
        validatePrimeGifOptions(options.prime);
    }
}

}  // namespace

void validateOpenClBackend(const std::string& backend) {
    if (backend != "sad-parallel" && backend != "sad-naive" &&
        backend != "census-parallel" && backend != "sad-sgm2" &&
        backend != "sad-pyramid-roi" && backend != "sad-tile" &&
        backend != "sad-pyramid-roi-fallback" && backend != "prime-gif") {
        throw std::runtime_error(
            "--opencl-backend must be one of: sad-parallel, sad-naive, census-parallel, "
            "sad-sgm2, sad-pyramid-roi, sad-tile, sad-pyramid-roi-fallback, prime-gif");
    }
}

void printOpenClUsage(const char* program, std::ostream& output) {
    output
        << "Usage: " << program << " [options]\n\n"
        << "OpenCL SGBM-like stereo disparity feasibility application.\n\n"
        << "Batch, output, camchain, SGBM, and point-cloud options match stereo_sgbm_3way.\n"
        << "--wls-filter is supported only by --opencl-backend prime-gif.\n\n"
        << "OpenCL options:\n"
        << "  --opencl-platform NAME_OR_INDEX  Select OpenCL platform by index or substring\n"
        << "  --opencl-device NAME_OR_INDEX    Select OpenCL device by index or substring\n"
        << "  --opencl-backend NAME            sad-parallel, sad-naive, census-parallel,\n"
        << "                                   sad-sgm2, sad-pyramid-roi, sad-tile,\n"
        << "                                   sad-pyramid-roi-fallback, or prime-gif\n"
        << "                                   (default: sad-parallel)\n"
        << "  --allow-cpu-opencl               Permit CPU OpenCL fallback when no GPU is selected\n"
        << "  --compare-opencv                 Also run OpenCV StereoSGBM and report deltas\n"
        << "  --report PATH                    Write a plain-text feasibility report\n"
        << "  --prime-subsample-rate N         PRiME GIF FGF subsampling: 2, 4, or 8\n"
        << "  --prime-output-side SIDE         both or left_only; WLS forces both\n"
        << "  --prime-postprocess MODE         joint_wmf or none\n"
        << "  --prime-pp-radius N              JointWMF radius (default: 9)\n"
        << "  --prime-no-subpixel              Disable PRiME subpixel disparity output\n"
        << "  --help                           Show this message\n\n";
    printUsage(program, output);
}

OpenClOptions parseOpenClArgs(int argc, char** argv) {
    OpenClOptions options;
    options.batch.output_dir = "disparities-opencl";

    const OpenClConfigDiscovery discovery = discoverOpenClConfigPath(argc, argv);
    if (discovery.has_config_path) {
        applyOpenClConfigFile(discovery.config_path, options);
    }

    std::vector<std::string> batch_args;
    batch_args.emplace_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help" || key == "-h") {
            printOpenClUsage(argv[0], std::cout);
            std::exit(0);
        }
        if (key == "--allow-cpu-opencl") {
            options.allow_cpu_opencl = true;
            continue;
        }
        if (key == "--compare-opencv") {
            options.compare_opencv = true;
            continue;
        }
        if (isOpenClValueOption(key)) {
            const std::string value = requireValue(argc, argv, i, key);
            if (value.empty()) {
                throw std::runtime_error(key + " must not be empty");
            }
            if (key == "--opencl-platform") {
                options.opencl_platform = value;
            } else if (key == "--opencl-device") {
                options.opencl_device = value;
            } else if (key == "--opencl-backend") {
                validateOpenClBackend(value);
                options.opencl_backend = value;
            } else if (key == "--report") {
                options.report_path = value;
            } else if (key == "--prime-subsample-rate") {
                try {
                    options.prime.subsample_rate = std::stoi(value);
                } catch (const std::exception&) {
                    throw std::runtime_error("--prime-subsample-rate must be an integer");
                }
                validatePrimeGifOptions(options.prime);
            } else if (key == "--prime-output-side") {
                options.prime.output_side = value;
                validatePrimeGifOptions(options.prime);
            } else if (key == "--prime-postprocess") {
                options.prime.postprocess = value;
                validatePrimeGifOptions(options.prime);
            } else if (key == "--prime-pp-radius") {
                try {
                    options.prime.pp_radius = std::stoi(value);
                } catch (const std::exception&) {
                    throw std::runtime_error("--prime-pp-radius must be an integer");
                }
                validatePrimeGifOptions(options.prime);
            }
            continue;
        }
        if (key == "--prime-no-subpixel") {
            options.prime.subpixel = false;
            continue;
        }
        batch_args.push_back(key);
        if (key == "--wls-filter") {
            continue;
        }
        if (isBatchValueOption(key)) {
            batch_args.push_back(requireValue(argc, argv, i, key));
        }
    }

    std::vector<char*> batch_argv;
    batch_argv.reserve(batch_args.size());
    for (std::string& arg : batch_args) {
        batch_argv.push_back(arg.data());
    }
    options.batch = parseArgs(static_cast<int>(batch_argv.size()), batch_argv.data());
    if (options.batch.output_dir == "disparities") {
        options.batch.output_dir = "disparities-opencl";
    }
    if (options.batch.wls_filter) {
        options.prime.output_side = "both";
        if (options.opencl_backend != "prime-gif") {
            throw std::runtime_error(
                "--wls-filter is not supported by stereo_sgbm_opencl feasibility backend");
        }
    }
    validatePrimeGifOptions(options.prime);
    return options;
}

void validateOpenClOptions(const OpenClOptions& options) {
    if (options.batch.wls_filter && options.opencl_backend != "prime-gif") {
        throw std::runtime_error(
            "--wls-filter is not supported by stereo_sgbm_opencl feasibility backend");
    }
    validateOpenClBackend(options.opencl_backend);
    validatePrimeGifOptions(options.prime);
    validateOptions(options.batch);
}

}  // namespace sgbm_app
