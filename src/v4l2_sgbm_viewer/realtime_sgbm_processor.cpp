/**
 * @file realtime_sgbm_processor.cpp
 * @brief V4L2 拼接帧的实时 StereoSGBM 处理实现。
 */

#include "sgbm_app/v4l2_sgbm_viewer/realtime_sgbm_processor.hpp"

#include <chrono>
#include <stdexcept>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace sgbm_app {
namespace {

/**
 * @brief 将双目图像转换为 8 位灰度图。
 * @param image 输入图像。
 * @return 8 位灰度图。
 */
cv::Mat toGray8(const cv::Mat& image) {
    if (image.empty()) {
        throw std::runtime_error("stereo frame is empty");
    }

    cv::Mat gray;
    if (image.channels() == 1) {
        gray = image;
    } else if (image.channels() == 3) {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    } else if (image.channels() == 4) {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    } else {
        throw std::runtime_error("unsupported channel count in stereo frame");
    }

    if (gray.depth() == CV_8U) {
        return gray;
    }

    cv::Mat converted;
    cv::normalize(gray, converted, 0, 255, cv::NORM_MINMAX, CV_8U);
    return converted;
}

}  // namespace

RealtimeStereoSgbmProcessor::RealtimeStereoSgbmProcessor(V4l2StereoRectifier rectifier,
                                                         SgbmParameters parameters)
    : rectifier_(std::move(rectifier)),
      parameters_(std::move(parameters)) {
    validateSgbmParameters(parameters_);
    const cv::Size combined_size = rectifier_.expectedCombinedFrameSize();
    const cv::Size single_camera_size(combined_size.width / 2, combined_size.height);
    validateSgbmImageGeometry(parameters_,
                              scaledImageSize(single_camera_size, parameters_.scale),
                              "realtime stereo frame");
    matcher_ = createMatcher(parameters_);
#ifdef SGBM_APP_HAS_XIMGPROC
    if (parameters_.wls_filter) {
        right_matcher_ = cv::ximgproc::createRightMatcher(matcher_);
        wls_filter_ = cv::ximgproc::createDisparityWLSFilter(matcher_);
        wls_filter_->setLambda(parameters_.wls_lambda);
        wls_filter_->setSigmaColor(parameters_.wls_sigma_color);
    }
#endif
}

RealtimeSgbmResult RealtimeStereoSgbmProcessor::process(const cv::Mat& combined_frame) const {
    const cv::Size combined_size = rectifier_.expectedCombinedFrameSize();
    rectifier_.validateCombinedFrameSize(combined_frame.size());
    const int single_width = combined_size.width / 2;
    const int height = combined_size.height;
    const cv::Mat raw_left =
        combined_frame(cv::Rect(0, 0, single_width, height)).clone();
    const cv::Mat raw_right =
        combined_frame(cv::Rect(single_width, 0, single_width, height)).clone();

    const RectifiedStereoPair rectified = rectifier_.rectifyCombinedFrameToPair(combined_frame);
    const cv::Mat left_gray = resizeByScale(toGray8(rectified.left), parameters_.scale);
    const cv::Mat right_gray = resizeByScale(toGray8(rectified.right), parameters_.scale);

    cv::Mat disparity;
    const auto start = std::chrono::steady_clock::now();
    matcher_->compute(left_gray, right_gray, disparity);
#ifdef SGBM_APP_HAS_XIMGPROC
    if (parameters_.wls_filter) {
        cv::Mat right_disparity;
        right_matcher_->compute(right_gray, left_gray, right_disparity);
        cv::Mat filtered_disparity;
        wls_filter_->filter(disparity, left_gray, filtered_disparity, right_disparity);
        disparity = filtered_disparity;
    }
#endif
    const auto stop = std::chrono::steady_clock::now();

    const cv::Mat filtered = maybeMedianBlur(disparity, parameters_.median_blur);
    const cv::Mat visualization =
        makeDisparityVisualizationColor(filtered, parameters_.min_disparity);
    const RectifiedStereoGeometry geometry = rectifier_.rectifiedGeometry();
    const cv::Mat depth_millimeters =
        makeDepthMapMillimeters(filtered,
                                parameters_.min_disparity,
                                geometry.focal_length_pixels * parameters_.scale,
                                geometry.baseline_meters);
    const double elapsed =
        std::chrono::duration<double, std::milli>(stop - start).count();

    return {raw_left, raw_right, filtered, visualization, depth_millimeters, elapsed};
}

}  // namespace sgbm_app
