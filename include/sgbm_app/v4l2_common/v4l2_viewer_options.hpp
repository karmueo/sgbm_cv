/**
 * @file v4l2_viewer_options.hpp
 * @brief MJPEG V4L2 查看器的命令行选项。
 */

#pragma once

#include <iosfwd>
#include <string>

namespace sgbm_app {

/**
 * @brief MJPEG V4L2 查看器的命令行配置。
 */
struct V4l2ViewerOptions {
    /** @brief V4L2 设备路径。 */
    std::string device = "/dev/video11";
    /** @brief 采集宽度。 */
    int width = 3840;
    /** @brief 采集高度。 */
    int height = 1080;
    /** @brief 采集帧率。 */
    int fps = 60;
    /** @brief 可选的 camchain 文件路径。 */
    std::string camchain_path;
    /** @brief 窗口名称。 */
    std::string window_name = "V4L2 MJPEG Viewer";
    /** @brief 是否只显示帮助。 */
    bool show_help = false;
};

/**
 * @brief 解析 MJPEG 查看器的命令行参数。
 * @param argc 参数个数。
 * @param argv 参数数组。
 * @return 解析后的选项。
 */
V4l2ViewerOptions parseV4l2ViewerArgs(int argc, char** argv);

/**
 * @brief 构建 V4L2 MJPEG 流的 GStreamer 管线。
 * @param options 查看器选项。
 * @return GStreamer 管线字符串。
 */
std::string buildV4l2MjpegPipeline(const V4l2ViewerOptions& options);

/**
 * @brief 打印 MJPEG 查看器帮助信息。
 * @param program 帮助信息中显示的程序名。
 * @param os 输出流。
 */
void printV4l2ViewerUsage(const char* program, std::ostream& os);

}  // namespace sgbm_app
