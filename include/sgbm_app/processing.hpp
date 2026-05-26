/**
 * @file processing.hpp
 * @brief StereoSGBM 参数处理和图像处理辅助工具。
 */

#pragma once

#include "sgbm_app/camchain.hpp"
#include "sgbm_app/options.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <string>

namespace sgbm_app {

/**
 * @brief 用于配置 StereoSGBM 的参数。
 */
struct SgbmParameters {
    /** @brief SGBM 模式。 */
    std::string mode = "3way";
    /** @brief 最小视差。 */
    int min_disparity = 0;
    /** @brief 视差搜索范围。 */
    int num_disparities = 64;
    /** @brief 块匹配窗口大小。 */
    int block_size = 5;
    /** @brief 可选的 P1 惩罚项。 */
    std::optional<int> p1;
    /** @brief 可选的 P2 惩罚项。 */
    std::optional<int> p2;
    /** @brief 唯一性比率。 */
    int uniqueness_ratio = 10;
    /** @brief 斑点过滤窗口大小。 */
    int speckle_window_size = 100;
    /** @brief 斑点过滤范围。 */
    int speckle_range = 2;
    /** @brief 左右一致性检查阈值。 */
    int disp12_max_diff = 1;
    /** @brief 预滤波截断值。 */
    int pre_filter_cap = 31;
    /** @brief 中值滤波核大小。 */
    int median_blur = 0;
    /** @brief 图像缩放比例。 */
    double scale = 0.25;
    /** @brief 是否对视差图应用 WLS 滤波。 */
    bool wls_filter = false;
    /** @brief WLS 平滑强度。 */
    double wls_lambda = 8000.0;
    /** @brief WLS 颜色空间标准差。 */
    double wls_sigma_color = 1.5;
};

/**
 * @brief 将批处理选项转换为 SGBM 参数。
 * @param options 批处理选项。
 * @return SGBM 参数集。
 */
SgbmParameters sgbmParametersFromOptions(const Options& options);
/**
 * @brief 校验 StereoSGBM 参数。
 * @param parameters 待校验参数。
 */
void validateSgbmParameters(const SgbmParameters& parameters);
/**
 * @brief 计算指定缩放比例下的处理图像尺寸。
 * @param image_size 输入图像尺寸。
 * @param scale 缩放比例。
 * @return 缩放后的图像尺寸。
 */
cv::Size scaledImageSize(const cv::Size& image_size, double scale);
/**
 * @brief 校验图像尺寸是否适合当前 StereoSGBM 搜索范围。
 * @param parameters StereoSGBM 参数。
 * @param image_size 实际参与匹配的图像尺寸。
 * @param image_label 用于错误信息的图像来源描述。
 */
void validateSgbmImageGeometry(const SgbmParameters& parameters,
                               const cv::Size& image_size,
                               const std::string& image_label);
/**
 * @brief 使用已加载的标定结果对双目图像进行校正。
 * @param calibration 双目标定数据。
 * @param left 左图。
 * @param right 右图。
 * @param rectified_left 输出的校正左图。
 * @param rectified_right 输出的校正右图。
 */
void rectifyStereoPair(const StereoCalibration& calibration,
                       const cv::Mat& left,
                       const cv::Mat& right,
                       cv::Mat& rectified_left,
                       cv::Mat& rectified_right);
/**
 * @brief 按统一缩放比例调整图像大小。
 * @param image 输入图像。
 * @param scale 缩放比例。
 * @return 调整后的图像。
 */
cv::Mat resizeByScale(const cv::Mat& image, double scale);
/**
 * @brief 将两张图像左右拼接。
 * @param left 左图。
 * @param right 右图。
 * @return 拼接后的图像。
 */
cv::Mat makeSideBySideStereoPair(const cv::Mat& left, const cv::Mat& right);
/**
 * @brief 依据显式参数创建 StereoSGBM 匹配器。
 * @param parameters SGBM 参数。
 * @return 已配置的匹配器。
 */
cv::Ptr<cv::StereoSGBM> createMatcher(const SgbmParameters& parameters);
/**
 * @brief 依据批处理选项创建 StereoSGBM 匹配器。
 * @param options 批处理选项。
 * @return 已配置的匹配器。
 */
cv::Ptr<cv::StereoSGBM> createMatcher(const Options& options);
/**
 * @brief 将归一化视差值映射为 BGR 颜色。
 * @param value 取值范围为 [0, 1] 的归一化数值。
 * @return BGR 颜色。
 */
cv::Vec3b disparityColorForNormalizedValue(float value);
/**
 * @brief 将视差图转换为彩色可视化结果。
 * @param disparity 原始视差图。
 * @param min_disparity 用于过滤无效像素的最小视差。
 * @return 彩色可视化图像。
 */
cv::Mat makeDisparityVisualizationColor(const cv::Mat& disparity, int min_disparity);
/**
 * @brief 将 SGBM 视差图转换为 16 位毫米深度图。
 * @param disparity 原始 CV_16S 视差图，数值需除以 16 后才是真实视差。
 * @param min_disparity 最小视差，小于等于该值的像素写为 0。
 * @param focal_length_pixels 校正并缩放后的焦距，单位像素。
 * @param baseline_meters 双目基线，单位米。
 * @return 单通道 CV_16U 深度图，像素值单位为毫米。
 */
cv::Mat makeDepthMapMillimeters(const cv::Mat& disparity,
                                int min_disparity,
                                double focal_length_pixels,
                                double baseline_meters);
/**
 * @brief 对视差图应用可选的中值滤波。
 * @param disparity 视差图。
 * @param median_blur 核大小，0 表示禁用滤波。
 * @return 滤波后的视差图。
 */
cv::Mat maybeMedianBlur(const cv::Mat& disparity, int median_blur);

}  // namespace sgbm_app
