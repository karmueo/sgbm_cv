/**
 * @file options.hpp
 * @brief OpenCL stereo batch feasibility application options.
 */

#pragma once

#include "sgbm_app/stereo_sgbm_opencl/opencl_disparity.hpp"
#include "sgbm_app/stereo_sgbm_3way/options.hpp"

#include <ostream>
#include <string>

namespace sgbm_app {

/**
 * @brief Command line options for the OpenCL feasibility application.
 */
struct OpenClOptions {
    /** @brief Existing batch/SGBM options reused from stereo_sgbm_3way. */
    Options batch;
    /** @brief OpenCL platform selector: index or substring. */
    std::string opencl_platform;
    /** @brief OpenCL device selector: index or substring. */
    std::string opencl_device;
    /** @brief OpenCL matching backend. */
    std::string opencl_backend = "sad-parallel";
    /** @brief Allow explicit CPU OpenCL fallback. */
    bool allow_cpu_opencl = false;
    /** @brief Also run OpenCV StereoSGBM and report quality/timing deltas. */
    bool compare_opencv = false;
    /** @brief Optional plain-text feasibility report path. */
    std::string report_path;
    /** @brief PRiME GIF backend-specific options. */
    PrimeGifOptions prime;
};

/**
 * @brief Print stereo_sgbm_opencl help.
 */
void printOpenClUsage(const char* program, std::ostream& output);

/**
 * @brief Parse OpenCL feasibility application command line options.
 */
OpenClOptions parseOpenClArgs(int argc, char** argv);

/**
 * @brief Validate OpenCL feasibility application options.
 */
void validateOpenClOptions(const OpenClOptions& options);

}  // namespace sgbm_app
