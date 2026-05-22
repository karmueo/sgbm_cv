#pragma once

#include "sgbm_app/camchain.hpp"

#include <opencv2/core.hpp>

namespace sgbm_app {

struct RectifiedStereoPair {
    cv::Mat left;
    cv::Mat right;
};

class V4l2StereoRectifier {
public:
    explicit V4l2StereoRectifier(const StereoCalibration& calibration);

    cv::Size expectedCombinedFrameSize() const;
    void validateCombinedFrameSize(const cv::Size& combined_size) const;
    RectifiedStereoPair rectifyCombinedFrameToPair(const cv::Mat& combined_frame) const;
    cv::Mat rectifyCombinedFrame(const cv::Mat& combined_frame) const;

private:
    cv::Size single_camera_size_;
    cv::Mat map_left_x_;
    cv::Mat map_left_y_;
    cv::Mat map_right_x_;
    cv::Mat map_right_y_;
};

}  // namespace sgbm_app
