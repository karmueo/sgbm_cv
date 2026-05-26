/**
 * @file point_cloud.hpp
 * @brief 由视差图和双目标定生成 PLY 点云的工具。
 */

#pragma once

#include "sgbm_app/common/camchain.hpp"

#include <filesystem>
#include <string>

#include <opencv2/core.hpp>

namespace sgbm_app {

namespace fs = std::filesystem;

/**
 * @brief 写出点云前使用的过滤参数。
 */
struct PointCloudFilterOptions {
    /** @brief 最小保留深度，单位米。 */
    double min_depth = 0.0;
    /** @brief 最大保留深度，单位米。 */
    double max_depth = 5.0;
    /** @brief 图像边界裁剪宽度，单位像素。 */
    int edge_margin = 2;
    /** @brief 最小连通区域面积，单位像素，0 表示关闭。 */
    int min_component_area = 64;
};

/**
 * @brief 根据输出目录和图像索引构建点云输出路径。
 * @param output_dir 输出目录路径。
 * @param index 图像对索引。
 * @return PLY 点云文件路径。
 */
fs::path pointCloudOutputPathForIndex(const std::string& output_dir, const std::string& index);
/**
 * @brief 根据双目标定和处理缩放比例生成重投影矩阵。
 * @param calibration 双目标定数据。
 * @param scale 参与 SGBM 的图像缩放比例。
 * @return 匹配缩放后视差图的 4x4 重投影矩阵。
 */
cv::Mat reprojectionMatrixForCalibration(const StereoCalibration& calibration, double scale);
/**
 * @brief 将原始 SGBM 视差图写为 ASCII PLY 点云。
 * @param path 输出 PLY 路径。
 * @param disparity 原始 CV_16S 视差图，数值需除以 16 后才是真实视差。
 * @param left_gray 与视差图同尺寸的左图灰度图。
 * @param reprojection 4x4 重投影矩阵。
 * @param min_disparity 最小视差，用于过滤无效点。
 * @param filter_options 点云过滤参数。
 */
void writePointCloudPly(const std::string& path,
                        const cv::Mat& disparity,
                        const cv::Mat& left_gray,
                        const cv::Mat& reprojection,
                        int min_disparity,
                        const PointCloudFilterOptions& filter_options);

}  // namespace sgbm_app
