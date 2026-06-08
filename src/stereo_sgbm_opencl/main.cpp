/**
 * @file main.cpp
 * @brief OpenCL stereo disparity feasibility application entry point.
 */

#include "sgbm_app/stereo_sgbm_opencl/options.hpp"
#include "sgbm_app/stereo_sgbm_opencl/pipeline.hpp"

#include <exception>
#include <iostream>

int main(int argc, char** argv) {
    try {
        const sgbm_app::OpenClOptions options = sgbm_app::parseOpenClArgs(argc, argv);
        sgbm_app::validateOpenClOptions(options);

        const sgbm_app::OpenClBatchProcessor processor;
        return processor.run(options, std::cout);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n\n";
        sgbm_app::printOpenClUsage(argv[0], std::cerr);
        return 1;
    }
}
