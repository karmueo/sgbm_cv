/**
 * @file options.hpp
 * @brief 批处理 StereoSGBM 的命令行选项。
 */

#pragma once

#include "sgbm_app/common/processing.hpp"

#include <optional>
#include <ostream>
#include <string>

namespace sgbm_app {

/**
 * @brief 批量视差处理工具的命令行配置。
 */
struct Options {
    /** @brief 输入目录。 */
    std::string input_dir = "Examples/stereo";
    /** @brief 输出目录。 */
    std::string output_dir = "disparities";
    /** @brief camchain 文件路径。 */
    std::string camchain_path;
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
    /** @brief 是否保存左右校正后的拼接图。 */
    bool save_rectified_pairs = false;
    /** @brief 是否保存 ASCII PLY 点云。 */
    bool save_point_clouds = false;
    /** @brief 是否对视差图应用 WLS 滤波。 */
    bool wls_filter = false;
    /** @brief WLS 平滑强度。 */
    double wls_lambda = 8000.0;
    /** @brief WLS 颜色空间标准差。 */
    double wls_sigma_color = 1.5;
    /** @brief 点云最小深度，单位米。 */
    double point_cloud_min_depth = 0.0;
    /** @brief 点云最大深度，单位米。 */
    double point_cloud_max_depth = 5.0;
    /** @brief 点云边界裁剪宽度，单位像素。 */
    int point_cloud_edge_margin = 2;
    /** @brief 点云最小连通区域面积，单位像素，0 表示关闭。 */
    int point_cloud_min_component_area = 64;
};

/**
 * @brief 打印批处理工具帮助信息。
 * @param program 帮助信息中显示的程序名。
 * @param output 输出流。
 */
void printUsage(const char* program, std::ostream& output);
/**
 * @brief 将命令行参数解析为 Options 结构。
 * @param argc 参数个数。
 * @param argv 参数数组。
 * @return 解析后的选项。
 */
Options parseArgs(int argc, char** argv);
/**
 * @brief 解析整数值。
 * @param text 待解析文本。
 * @param value 输出整数。
 * @return 成功返回 true。
 */
bool parseInt(const std::string& text, int& value);
/**
 * @brief 解析浮点值。
 * @param text 待解析文本。
 * @param value 输出浮点数。
 * @return 成功返回 true。
 */
bool parseDouble(const std::string& text, double& value);
/**
 * @brief 将批处理选项转换为 SGBM 参数。
 * @param options 批处理选项。
 * @return SGBM 参数集。
 */
SgbmParameters sgbmParametersFromOptions(const Options& options);
/**
 * @brief 依据批处理选项创建 StereoSGBM 匹配器。
 * @param options 批处理选项。
 * @return 已配置的匹配器。
 */
cv::Ptr<cv::StereoSGBM> createMatcher(const Options& options);
/**
 * @brief 校验批处理选项。
 * @param options 待校验的选项。
 */
void validateOptions(const Options& options);

}  // namespace sgbm_app
