/**
 * @file pipeline.hpp
 * @brief 批量双目处理管线入口。
 */

#pragma once

#include "sgbm_app/stereo_sgbm_3way/options.hpp"

#include <ostream>
#include <vector>

namespace sgbm_app {

/**
 * @brief 打印一组帧耗时的统计信息。
 * @param milliseconds 毫秒级耗时列表。
 * @param output 输出流。
 */
void printTimingStats(const std::vector<double>& milliseconds, std::ostream& output);

/**
 * @brief 处理双目图像目录并写出视差结果。
 */
class StereoBatchProcessor {
public:
    /**
     * @brief 运行批处理管线。
     * @param options 已解析的命令行选项。
     * @param output 输出状态信息的流。
     * @return 处理退出码。
     */
    int run(const Options& options, std::ostream& output) const;
};

}  // namespace sgbm_app
