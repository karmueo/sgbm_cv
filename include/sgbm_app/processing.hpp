#pragma once

#include "sgbm_app/camchain.hpp"
#include "sgbm_app/options.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

namespace sgbm_app {

struct SgbmParameters {
    std::string mode = "3way";
    int min_disparity = 0;
    int num_disparities = 64;
    int block_size = 5;
    std::optional<int> p1;
    std::optional<int> p2;
    int uniqueness_ratio = 10;
    int speckle_window_size = 100;
    int speckle_range = 2;
    int disp12_max_diff = 1;
    int pre_filter_cap = 31;
    int median_blur = 0;
    double scale = 0.25;
};

SgbmParameters sgbmParametersFromOptions(const Options& options);
void validateSgbmParameters(const SgbmParameters& parameters);
void rectifyStereoPair(const StereoCalibration& calibration,
                       const cv::Mat& left,
                       const cv::Mat& right,
                       cv::Mat& rectified_left,
                       cv::Mat& rectified_right);
cv::Mat resizeByScale(const cv::Mat& image, double scale);
cv::Mat makeSideBySideStereoPair(const cv::Mat& left, const cv::Mat& right);
cv::Ptr<cv::StereoSGBM> createMatcher(const SgbmParameters& parameters);
cv::Ptr<cv::StereoSGBM> createMatcher(const Options& options);
cv::Vec3b disparityColorForNormalizedValue(float value);
cv::Mat makeDisparityVisualizationColor(const cv::Mat& disparity, int min_disparity);
cv::Mat maybeMedianBlur(const cv::Mat& disparity, int median_blur);

}  // namespace sgbm_app
