/**
 * @file v4l2_sgbm_viewer_options.hpp
 * @brief 实时 V4L2 StereoSGBM 查看器的启动选项。
 */

#pragma once

#include "sgbm_app/common/processing.hpp"
#include "sgbm_app/v4l2_common/v4l2_viewer_options.hpp"

#include <iosfwd>
#include <string>

namespace sgbm_app {

/**
 * @brief 实时 StereoSGBM 查看器的启动配置。
 */
struct V4l2SgbmViewerOptions {
    /** @brief 采集相关选项。 */
    V4l2ViewerOptions capture;
    /** @brief SGBM 相关选项。 */
    SgbmParameters sgbm;
    /** @brief 按键保存输出目录，空字符串表示禁用保存。 */
    std::string save_dir;
    /** @brief 是否只显示帮助。 */
    bool show_help = false;
};

/**
 * @brief 解析实时查看器的命令行参数和可选 YAML 配置文件。
 * @param argc 参数个数。
 * @param argv 参数数组。
 * @return 解析后的选项。
 */
V4l2SgbmViewerOptions parseV4l2SgbmViewerArgs(int argc, char** argv);

/**
 * @brief 打印实时查看器帮助信息。
 * @param program 帮助信息中显示的程序名。
 * @param os 输出流。
 */
void printV4l2SgbmViewerUsage(const char* program, std::ostream& os);

}  // namespace sgbm_app
