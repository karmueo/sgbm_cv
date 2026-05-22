#pragma once

#include "sgbm_app/camchain.hpp"
#include "sgbm_app/options.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

namespace sgbm_app {

void rectifyStereoPair(const StereoCalibration& calibration,
                       const cv::Mat& left,
                       const cv::Mat& right,
                       cv::Mat& rectified_left,
                       cv::Mat& rectified_right);
cv::Mat resizeByScale(const cv::Mat& image, double scale);
cv::Mat makeSideBySideStereoPair(const cv::Mat& left, const cv::Mat& right);
cv::Ptr<cv::StereoSGBM> createMatcher(const Options& options);
cv::Vec3b disparityColorForNormalizedValue(float value);
cv::Mat makeDisparityVisualizationColor(const cv::Mat& disparity, int min_disparity);
cv::Mat maybeMedianBlur(const cv::Mat& disparity, int median_blur);

}  // namespace sgbm_app
