/**
 * @file realtime_sgbm_processor.hpp
 * @brief 用于 V4L2 拼接双目帧的实时 StereoSGBM 处理。
 */

#pragma once

#include "sgbm_app/common/processing.hpp"
#include "sgbm_app/v4l2_common/v4l2_stereo_rectifier.hpp"

#include <opencv2/core.hpp>

#ifdef SGBM_APP_HAS_XIMGPROC
#include <opencv2/ximgproc/disparity_filter.hpp>
#endif

namespace sgbm_app {

/**
 * @brief 实时 StereoSGBM 处理结果。
 */
struct RealtimeSgbmResult {
    /** @brief 当前拼接帧直接切分出的左原图。 */
    cv::Mat raw_left;
    /** @brief 当前拼接帧直接切分出的右原图。 */
    cv::Mat raw_right;
    /** @brief 最终过滤后的原始 SGBM 视差图。 */
    cv::Mat disparity;
    /** @brief 视差可视化结果。 */
    cv::Mat visualization;
    /** @brief 16 位毫米深度图。 */
    cv::Mat depth_millimeters;
    /** @brief 计算耗时，单位毫秒。 */
    double compute_milliseconds = 0.0;
};

/**
 * @brief 将校正后的拼接帧处理为视差可视化结果。
 */
class RealtimeStereoSgbmProcessor {
public:
    /**
     * @brief 构造实时处理器。
     * @param rectifier 与采集尺寸匹配的校正器。
     * @param parameters 要使用的 StereoSGBM 参数。
     */
    RealtimeStereoSgbmProcessor(V4l2StereoRectifier rectifier, SgbmParameters parameters);

    /**
     * @brief 处理一帧拼接双目图像。
     * @param combined_frame 左右拼接的双目图像。
     * @return 彩色可视化结果和计算耗时。
     */
    RealtimeSgbmResult process(const cv::Mat& combined_frame) const;

private:
    /** @brief 双目校正器。 */
    V4l2StereoRectifier rectifier_;
    /** @brief StereoSGBM 参数。 */
    SgbmParameters parameters_;
    /** @brief StereoSGBM 匹配器。 */
    cv::Ptr<cv::StereoSGBM> matcher_;
#ifdef SGBM_APP_HAS_XIMGPROC
    /** @brief WLS 滤波需要的右目匹配器。 */
    cv::Ptr<cv::StereoMatcher> right_matcher_;
    /** @brief 可选 WLS 视差滤波器。 */
    cv::Ptr<cv::ximgproc::DisparityWLSFilter> wls_filter_;
#endif
};

}  // namespace sgbm_app
