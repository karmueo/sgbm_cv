#pragma once

#include "sgbm_app/processing.hpp"
#include "sgbm_app/v4l2_stereo_rectifier.hpp"

#include <opencv2/core.hpp>

namespace sgbm_app {

struct RealtimeSgbmResult {
    cv::Mat visualization;
    double compute_milliseconds = 0.0;
};

class RealtimeStereoSgbmProcessor {
public:
    RealtimeStereoSgbmProcessor(V4l2StereoRectifier rectifier, SgbmParameters parameters);

    RealtimeSgbmResult process(const cv::Mat& combined_frame) const;

private:
    V4l2StereoRectifier rectifier_;
    SgbmParameters parameters_;
    cv::Ptr<cv::StereoSGBM> matcher_;
};

}  // namespace sgbm_app
