/**
 * @file config_file.hpp
 * @brief YAML 配置文件解析辅助工具。
 */

#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/core/persistence.hpp>

namespace sgbm_app {

/**
 * @brief 打开 YAML 配置文件，必要时自动补充 OpenCV YAML 头。
 * @param config_path 配置文件路径。
 * @return 已打开的 FileStorage。
 */
cv::FileStorage openConfigStorage(const std::string& config_path);

/**
 * @brief 拒绝配置段中的未知字段。
 * @param section 配置段节点。
 * @param section_name 配置段名称，用于错误信息。
 * @param allowed_fields 允许的字段名。
 */
void rejectUnknownFields(const cv::FileNode& section,
                         const std::string& section_name,
                         const std::vector<std::string>& allowed_fields);

/**
 * @brief 从配置段读取字符串字段。
 */
std::string readConfigString(const cv::FileNode& section,
                             const std::string& section_name,
                             const std::string& field_name);

/**
 * @brief 从配置段读取整数字段。
 */
int readConfigInteger(const cv::FileNode& section,
                      const std::string& section_name,
                      const std::string& field_name);

/**
 * @brief 从配置段读取数值字段。
 */
double readConfigDouble(const cv::FileNode& section,
                        const std::string& section_name,
                        const std::string& field_name);

/**
 * @brief 从配置段读取布尔字段。
 */
bool readConfigBool(const cv::FileNode& section,
                    const std::string& section_name,
                    const std::string& field_name);

/**
 * @brief 将配置文件中的相对路径按配置文件目录解析。
 */
std::string resolveConfigPath(const std::filesystem::path& config_dir, const std::string& value);

}  // namespace sgbm_app
