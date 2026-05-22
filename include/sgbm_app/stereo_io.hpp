/**
 * @file stereo_io.hpp
 * @brief 双目图像发现、加载和输出辅助工具。
 */

#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace sgbm_app {

namespace fs = std::filesystem;

/**
 * @brief 双目图像文件名的解析结果。
 */
struct ImageNameParts {
    /** @brief 图像侧别，通常为 left 或 right。 */
    std::string side;
    /** @brief 图像索引。 */
    std::string index;
};

/**
 * @brief 已匹配的双目图像对路径。
 */
struct StereoPairPaths {
    /** @brief 图像索引。 */
    std::string index;
    /** @brief 左图路径。 */
    fs::path left_path;
    /** @brief 右图路径。 */
    fs::path right_path;
};

/**
 * @brief 已加载的双目图像及其源路径。
 */
struct LoadedStereoPair {
    /** @brief 图像索引。 */
    std::string index;
    /** @brief 左图路径。 */
    fs::path left_path;
    /** @brief 右图路径。 */
    fs::path right_path;
    /** @brief 原始左图。 */
    cv::Mat left_original;
    /** @brief 原始右图。 */
    cv::Mat right_original;
};

/**
 * @brief 将图像读取为 8 位灰度矩阵。
 * @param path 图像路径。
 * @return 读取到的灰度图。
 */
cv::Mat loadGray(const std::string& path);
/**
 * @brief 将文本转换为小写。
 * @param text 输入文本。
 * @return 小写文本。
 */
std::string lowerText(std::string text);
/**
 * @brief 检查路径是否具有受支持的图像扩展名。
 * @param path 待检查路径。
 * @return 如果扩展名受支持则返回 true。
 */
bool isSupportedImagePath(const fs::path& path);
/**
 * @brief 检查字符串是否只包含数字。
 * @param text 输入文本。
 * @return 如果非空且只包含数字则返回 true。
 */
bool isDigitsOnly(const std::string& text);
/**
 * @brief 将双目图像文件名解析为侧别和索引。
 * @param path 图像路径。
 * @return 文件名解析结果。
 */
ImageNameParts parseImageName(const fs::path& path);
/**
 * @brief 在输入目录中发现所有匹配的双目图像对。
 * @param input_dir 待扫描目录。
 * @return 有序的双目图像对路径列表。
 */
std::vector<StereoPairPaths> discoverStereoPairs(const std::string& input_dir);
/**
 * @brief 将双目图像对列表加载到内存中。
 * @param pairs 已发现的双目图像对路径。
 * @return 已加载的双目图像对。
 */
std::vector<LoadedStereoPair> loadStereoPairs(const std::vector<StereoPairPaths>& pairs);
/**
 * @brief 在需要时创建输出目录。
 * @param output_dir 输出目录路径。
 */
void prepareOutputDirectory(const std::string& output_dir);
/**
 * @brief 构建某个视差图索引对应的输出路径。
 * @param output_dir 输出目录路径。
 * @param index 图像对索引。
 * @return 输出文件路径。
 */
fs::path outputPathForIndex(const std::string& output_dir, const std::string& index);
/**
 * @brief 构建校正后双目拼接图的输出路径。
 * @param output_dir 输出目录路径。
 * @param index 图像对索引。
 * @return 输出文件路径。
 */
fs::path rectifiedPairOutputPathForIndex(const std::string& output_dir, const std::string& index);
/**
 * @brief 写出图像，失败则抛出错误。
 * @param path 输出路径。
 * @param image 待写入图像。
 */
void writeImageOrThrow(const std::string& path, const cv::Mat& image);

}  // namespace sgbm_app
