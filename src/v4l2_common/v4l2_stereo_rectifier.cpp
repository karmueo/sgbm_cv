/**
 * @file v4l2_stereo_rectifier.cpp
 * @brief V4L2 拼接双目帧的校正辅助实现。
 */

#include "sgbm_app/v4l2_common/v4l2_stereo_rectifier.hpp"

#include <cmath>
#include <stdexcept>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace sgbm_app {

V4l2StereoRectifier::V4l2StereoRectifier(const StereoCalibration& calibration)
    : single_camera_size_(calibration.cam0.resolution) {
    validateCameraCalibration(calibration.cam0, "cam0");
    validateCameraCalibration(calibration.cam1, "cam1");
    if (calibration.cam0.resolution != calibration.cam1.resolution) {
        throw std::runtime_error("camchain camera resolutions must match");
    }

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
                      single_camera_size_,
                      calibration.rotation_cam1_cam0,
                      calibration.translation_cam1_cam0,
                      rect_left, rect_right,
                      proj_left, proj_right,
                      reprojection,
                      cv::CALIB_ZERO_DISPARITY,
                      -1.0,
                      single_camera_size_);

    const double focal_length = proj_left.at<double>(0, 0);
    if (!std::isfinite(focal_length) || focal_length <= 0.0) {
        throw std::runtime_error("rectified focal length must be positive");
    }
    geometry_.focal_length_pixels = focal_length;
    geometry_.baseline_meters = std::abs(proj_right.at<double>(0, 3) / focal_length);
    if (!std::isfinite(geometry_.baseline_meters) || geometry_.baseline_meters <= 0.0) {
        throw std::runtime_error("rectified stereo baseline must be positive");
    }

    cv::initUndistortRectifyMap(camera_matrix_left, dist_left, rect_left, proj_left,
                                single_camera_size_, CV_16SC2, map_left_x_, map_left_y_);
    cv::initUndistortRectifyMap(camera_matrix_right, dist_right, rect_right, proj_right,
                                single_camera_size_, CV_16SC2, map_right_x_, map_right_y_);
}

cv::Size V4l2StereoRectifier::expectedCombinedFrameSize() const {
    return cv::Size(single_camera_size_.width * 2, single_camera_size_.height);
}

void V4l2StereoRectifier::validateCombinedFrameSize(const cv::Size& combined_size) const {
    const cv::Size expected = expectedCombinedFrameSize();
    if (combined_size != expected) {
        throw std::runtime_error("combined stereo frame size " + sizeText(combined_size) +
                                 " does not match expected " + sizeText(expected));
    }
}

RectifiedStereoPair V4l2StereoRectifier::rectifyCombinedFrameToPair(const cv::Mat& combined_frame) const {
    validateCombinedFrameSize(combined_frame.size());

    const int width = single_camera_size_.width;
    const int height = single_camera_size_.height;
    const cv::Mat left = combined_frame(cv::Rect(0, 0, width, height));
    const cv::Mat right = combined_frame(cv::Rect(width, 0, width, height));

    cv::Mat rectified_left;
    cv::Mat rectified_right;
    cv::remap(left, rectified_left, map_left_x_, map_left_y_, cv::INTER_LINEAR);
    cv::remap(right, rectified_right, map_right_x_, map_right_y_, cv::INTER_LINEAR);

    return {rectified_left, rectified_right};
}

cv::Mat V4l2StereoRectifier::rectifyCombinedFrame(const cv::Mat& combined_frame) const {
    const RectifiedStereoPair pair = rectifyCombinedFrameToPair(combined_frame);
    cv::Mat combined_rectified;
    cv::hconcat(pair.left, pair.right, combined_rectified);
    return combined_rectified;
}

RectifiedStereoGeometry V4l2StereoRectifier::rectifiedGeometry() const {
    return geometry_;
}

}  // namespace sgbm_app
