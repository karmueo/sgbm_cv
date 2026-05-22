/**
 * @file processing.cpp
 * @brief StereoSGBM 参数转换和图像处理例程。
 */

#include "sgbm_app/processing.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace sgbm_app {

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
    return parameters;
}

void validateSgbmParameters(const SgbmParameters& parameters) {
    modeValue(parameters.mode);
    if (parameters.num_disparities <= 0 || parameters.num_disparities % 16 != 0) {
        throw std::runtime_error("--num-disparities must be a positive multiple of 16");
    }
    if (parameters.block_size < 3 || parameters.block_size % 2 == 0) {
        throw std::runtime_error("--block-size must be odd and >= 3");
    }
    if (parameters.p1.has_value() && *parameters.p1 < 0) {
        throw std::runtime_error("--p1 must be >= 0");
    }
    if (parameters.p2.has_value() && *parameters.p2 < 0) {
        throw std::runtime_error("--p2 must be >= 0");
    }
    if (parameters.p1.has_value() && parameters.p2.has_value() && *parameters.p2 < *parameters.p1) {
        throw std::runtime_error("--p2 should be greater than or equal to --p1");
    }
    if (parameters.median_blur != 0 &&
        (parameters.median_blur < 3 || parameters.median_blur % 2 == 0)) {
        throw std::runtime_error("--median-blur must be 0, or an odd value >= 3");
    }
    if (!std::isfinite(parameters.scale) || parameters.scale <= 0.0 || parameters.scale > 1.0) {
        throw std::runtime_error("--scale must be > 0 and <= 1.0");
    }
}

cv::Size scaledImageSize(const cv::Size& image_size, double scale) {
    const int width = std::max(1, cvRound(static_cast<double>(image_size.width) * scale));
    const int height = std::max(1, cvRound(static_cast<double>(image_size.height) * scale));
    return cv::Size(width, height);
}

void validateSgbmImageGeometry(const SgbmParameters& parameters,
                               const cv::Size& image_size,
                               const std::string& image_label) {
    const int last_disparity = parameters.min_disparity + parameters.num_disparities;
    if (last_disparity >= image_size.width) {
        throw std::runtime_error(image_label + " image size " + sizeText(image_size) +
                                 " is too narrow for minDisparity=" +
                                 std::to_string(parameters.min_disparity) +
                                 " and numDisparities=" +
                                 std::to_string(parameters.num_disparities) +
                                 "; processing width must be at least " +
                                 std::to_string(last_disparity + 1) +
                                 ". Increase --scale or lower --num-disparities.");
    }
}

void rectifyStereoPair(const StereoCalibration& calibration,
                       const cv::Mat& left,
                       const cv::Mat& right,
                       cv::Mat& rectified_left,
                       cv::Mat& rectified_right) {
    validateInputSizeMatchesCamchain(left.size(), calibration);

    const cv::Mat camera_matrix_left = cameraMatrixFromIntrinsics(calibration.cam0.intrinsics);
    const cv::Mat camera_matrix_right = cameraMatrixFromIntrinsics(calibration.cam1.intrinsics);
    const cv::Mat dist_left = distortionFromCoeffs(calibration.cam0.distortion_coeffs);
    const cv::Mat dist_right = distortionFromCoeffs(calibration.cam1.distortion_coeffs);

    cv::Mat rect_left;
    cv::Mat rect_right;
    cv::Mat proj_left;
    cv::Mat proj_right;
    cv::Mat reprojection;
    cv::stereoRectify(camera_matrix_left, dist_left,
                      camera_matrix_right, dist_right,
                      calibration.cam0.resolution,
                      calibration.rotation_cam1_cam0,
                      calibration.translation_cam1_cam0,
                      rect_left, rect_right,
                      proj_left, proj_right,
                      reprojection,
                      cv::CALIB_ZERO_DISPARITY,
                      -1.0,
                      calibration.cam0.resolution);

    cv::Mat map_left_x;
    cv::Mat map_left_y;
    cv::Mat map_right_x;
    cv::Mat map_right_y;
    cv::initUndistortRectifyMap(camera_matrix_left, dist_left, rect_left, proj_left,
                                calibration.cam0.resolution, CV_16SC2, map_left_x, map_left_y);
    cv::initUndistortRectifyMap(camera_matrix_right, dist_right, rect_right, proj_right,
                                calibration.cam0.resolution, CV_16SC2, map_right_x, map_right_y);

    cv::remap(left, rectified_left, map_left_x, map_left_y, cv::INTER_LINEAR);
    cv::remap(right, rectified_right, map_right_x, map_right_y, cv::INTER_LINEAR);
}

cv::Mat resizeByScale(const cv::Mat& image, double scale) {
    if (scale == 1.0) {
        return image;
    }

    cv::Mat resized;
    cv::resize(image, resized, scaledImageSize(image.size(), scale), 0.0, 0.0, cv::INTER_AREA);
    return resized;
}

cv::Mat makeSideBySideStereoPair(const cv::Mat& left, const cv::Mat& right) {
    if (left.size() != right.size() || left.type() != right.type()) {
        throw std::runtime_error("left and right images must have the same size and type to save pair");
    }

    cv::Mat combined;
    cv::hconcat(left, right, combined);
    return combined;
}

cv::Ptr<cv::StereoSGBM> createMatcher(const SgbmParameters& parameters) {
    const int p1 = parameters.p1.value_or(8 * parameters.block_size * parameters.block_size);
    const int p2 = parameters.p2.value_or(32 * parameters.block_size * parameters.block_size);
    return cv::StereoSGBM::create(
        parameters.min_disparity,
        parameters.num_disparities,
        parameters.block_size,
        p1,
        p2,
        parameters.disp12_max_diff,
        parameters.pre_filter_cap,
        parameters.uniqueness_ratio,
        parameters.speckle_window_size,
        parameters.speckle_range,
        modeValue(parameters.mode));
}

cv::Ptr<cv::StereoSGBM> createMatcher(const Options& options) {
    return createMatcher(sgbmParametersFromOptions(options));
}

cv::Vec3b disparityColorForNormalizedValue(float value) {
    const float clamped = std::clamp(value, 0.0F, 1.0F);
    const float scaled = clamped * 4.0F;
    const int segment = std::min(3, static_cast<int>(std::floor(scaled)));
    const float weight = scaled - static_cast<float>(segment);

    const cv::Vec3f stops[] = {
        cv::Vec3f(255.0F, 0.0F, 0.0F),
        cv::Vec3f(255.0F, 255.0F, 0.0F),
        cv::Vec3f(0.0F, 255.0F, 0.0F),
        cv::Vec3f(0.0F, 255.0F, 255.0F),
        cv::Vec3f(0.0F, 0.0F, 255.0F),
    };
    const cv::Vec3f color = stops[segment] * (1.0F - weight) + stops[segment + 1] * weight;
    return cv::Vec3b(cv::saturate_cast<uchar>(color[0]),
                     cv::saturate_cast<uchar>(color[1]),
                     cv::saturate_cast<uchar>(color[2]));
}

cv::Mat makeDisparityVisualizationColor(const cv::Mat& disparity, int min_disparity) {
    cv::Mat disparity_float;
    disparity.convertTo(disparity_float, CV_32F, 1.0 / 16.0);

    const float invalid_threshold = static_cast<float>(min_disparity) - 1.0F;
    cv::Mat valid_mask = disparity_float > invalid_threshold;
    if (cv::countNonZero(valid_mask) == 0) {
        throw std::runtime_error("computed disparity contains no valid pixels");
    }

    double min_value = 0.0;
    double max_value = 0.0;
    cv::minMaxLoc(disparity_float, &min_value, &max_value, nullptr, nullptr, valid_mask);
    if (max_value <= min_value) {
        throw std::runtime_error("computed disparity has no usable dynamic range");
    }

    cv::Mat visualization(disparity.size(), CV_8UC3, cv::Scalar(0, 0, 0));
    const float scale = 1.0F / static_cast<float>(max_value - min_value);
    const float offset = -static_cast<float>(min_value) * scale;
    for (int row = 0; row < disparity_float.rows; ++row) {
        const float* disparity_row = disparity_float.ptr<float>(row);
        const uchar* valid_row = valid_mask.ptr<uchar>(row);
        cv::Vec3b* color_row = visualization.ptr<cv::Vec3b>(row);
        for (int col = 0; col < disparity_float.cols; ++col) {
            if (valid_row[col] == 0) {
                continue;
            }
            const float normalized = disparity_row[col] * scale + offset;
            color_row[col] = disparityColorForNormalizedValue(normalized);
        }
    }

    return visualization;
}

cv::Mat maybeMedianBlur(const cv::Mat& disparity, int median_blur) {
    if (median_blur == 0) {
        return disparity;
    }
    cv::Mat filtered;
    cv::medianBlur(disparity, filtered, median_blur);
    return filtered;
}

}  // namespace sgbm_app
