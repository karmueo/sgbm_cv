/**
 * @file opencl_disparity.hpp
 * @brief OpenCL SGBM-like disparity feasibility matcher.
 */

#pragma once

#include "sgbm_app/common/processing.hpp"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace sgbm_app {

/**
 * @brief Public OpenCL device metadata used for selection and reporting.
 */
struct OpenClDeviceInfo {
    std::string platform_name;
    std::string device_name;
    std::string device_type;
    int platform_index = -1;
    int device_index = -1;
};

/**
 * @brief PRiMEStereoMatch GIF OpenCL backend options.
 */
struct PrimeGifOptions {
    /** @brief Fast guided filter subsampling rate. */
    int subsample_rate = 8;
    /** @brief Whether to compute both disparity sides or only the left side. */
    std::string output_side = "both";
    /** @brief Optional post-processing mode. */
    std::string postprocess = "joint_wmf";
    /** @brief Joint weighted median filter radius. */
    int pp_radius = 9;
    /** @brief Enable local quadratic subpixel disparity refinement. */
    bool subpixel = true;
};

/**
 * @brief Device selection request for the OpenCL matcher.
 */
struct OpenClDeviceRequest {
    std::string platform_selector;
    std::string device_selector;
    /** @brief Matching backend name selected by --opencl-backend. */
    std::string backend = "sad-parallel";
    /** @brief PRiME GIF backend options. */
    PrimeGifOptions prime;
    bool allow_cpu = false;
};

/**
 * @brief Result of one OpenCL disparity computation.
 */
struct OpenClDisparityResult {
    cv::Mat disparity;
    cv::Mat right_disparity;
    double compute_milliseconds = 0.0;
    double cost_milliseconds = 0.0;
    double filter_milliseconds = 0.0;
    double select_milliseconds = 0.0;
    double postprocess_milliseconds = 0.0;
    std::string backend;
    OpenClDeviceInfo device;
};

/**
 * @brief Enumerate visible OpenCL devices.
 * @return OpenCL platform/device metadata. Empty when OpenCL is unavailable.
 */
std::vector<OpenClDeviceInfo> listOpenClDevices();

/**
 * @brief Select an OpenCL device from visible metadata.
 * @param devices Devices returned by listOpenClDevices or a test fixture.
 * @param request Selection request.
 * @return Selected device metadata.
 */
OpenClDeviceInfo selectOpenClDevice(const std::vector<OpenClDeviceInfo>& devices,
                                    const OpenClDeviceRequest& request);

/**
 * @brief Minimal SGBM-like OpenCL matcher for acceleration feasibility tests.
 */
class OpenClSgbmMatcher {
public:
    /**
     * @brief Create a matcher and compile its OpenCL kernel.
     * @param parameters SGBM-compatible parameter subset.
     * @param request OpenCL device selection request.
     */
    OpenClSgbmMatcher(const SgbmParameters& parameters, const OpenClDeviceRequest& request);
    ~OpenClSgbmMatcher();

    OpenClSgbmMatcher(const OpenClSgbmMatcher&) = delete;
    OpenClSgbmMatcher& operator=(const OpenClSgbmMatcher&) = delete;

    /**
     * @brief Compute a CV_16S disparity image from two rectified gray images.
     * @param left Left gray image, CV_8UC1.
     * @param right Right gray image, CV_8UC1.
     * @return OpenCL disparity result and kernel timing.
     */
    OpenClDisparityResult compute(const cv::Mat& left, const cv::Mat& right);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace sgbm_app
