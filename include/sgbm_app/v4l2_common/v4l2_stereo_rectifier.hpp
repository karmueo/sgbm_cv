/**
 * @file v4l2_stereo_rectifier.hpp
 * @brief V4L2 拼接双目帧的校正辅助工具。
 */

#pragma once

#include "sgbm_app/common/camchain.hpp"

#include <opencv2/core.hpp>

namespace sgbm_app {

/**
 * @brief 校正后的左右图像。
 */
struct RectifiedStereoPair {
    /** @brief 校正后的左图。 */
    cv::Mat left;
    /** @brief 校正后的右图。 */
    cv::Mat right;
};

/**
 * @brief 校正后双目几何参数。
 */
struct RectifiedStereoGeometry {
    /** @brief 校正后左相机焦距，单位像素。 */
    double focal_length_pixels = 0.0;
    /** @brief 双目基线，单位米。 */
    double baseline_meters = 0.0;
};

/**
 * @brief 对 V4L2 采集到的左右拼接双目帧进行校正。
 */
class V4l2StereoRectifier {
public:
    /**
     * @brief 使用双目标定数据构造校正器。
     * @param calibration 双目标定数据。
     */
    explicit V4l2StereoRectifier(const StereoCalibration& calibration);

    /**
     * @brief 返回拼接双目帧的期望尺寸。
     * @return 拼接帧尺寸。
     */
    cv::Size expectedCombinedFrameSize() const;
    /**
     * @brief 校验拼接双目帧的尺寸。
     * @param combined_size 拼接帧尺寸。
     */
    void validateCombinedFrameSize(const cv::Size& combined_size) const;
    /**
     * @brief 校正拼接帧并返回分离的左右图像。
     * @param combined_frame 左右拼接的双目帧。
     * @return 校正后的双目图像对。
     */
    RectifiedStereoPair rectifyCombinedFrameToPair(const cv::Mat& combined_frame) const;
    /**
     * @brief 校正拼接帧并返回左右拼接图。
     * @param combined_frame 左右拼接的双目帧。
     * @return 校正后的拼接图。
     */
    cv::Mat rectifyCombinedFrame(const cv::Mat& combined_frame) const;
    /**
     * @brief 返回校正后双目几何参数。
     * @return 校正几何参数。
     */
    RectifiedStereoGeometry rectifiedGeometry() const;

private:
    /** @brief 单个相机的图像尺寸。 */
    cv::Size single_camera_size_;
    /** @brief 左相机映射的 X 坐标。 */
    cv::Mat map_left_x_;
    /** @brief 左相机映射的 Y 坐标。 */
    cv::Mat map_left_y_;
    /** @brief 右相机映射的 X 坐标。 */
    cv::Mat map_right_x_;
    /** @brief 右相机映射的 Y 坐标。 */
    cv::Mat map_right_y_;
    /** @brief 校正后双目几何参数。 */
    RectifiedStereoGeometry geometry_;
};

}  // namespace sgbm_app
