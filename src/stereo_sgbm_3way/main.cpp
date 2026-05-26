/**
 * @file stereo_sgbm_3way.cpp
 * @brief 批处理 StereoSGBM 应用程序入口。
 */

#include "sgbm_app/stereo_sgbm_3way/options.hpp"
#include "sgbm_app/stereo_sgbm_3way/pipeline.hpp"

#include <exception>
#include <iostream>

/**
 * @brief 批处理 StereoSGBM 工具的程序入口。
 * @param argc 参数个数。
 * @param argv 参数数组。
 * @return 退出状态。
 */
int main(int argc, char** argv) {
    try {
        sgbm_app::Options options = sgbm_app::parseArgs(argc, argv);
        sgbm_app::validateOptions(options);

        const sgbm_app::StereoBatchProcessor processor;
        return processor.run(options, std::cout);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n\n";
        sgbm_app::printUsage(argv[0], std::cerr);
        return 1;
    }
}
