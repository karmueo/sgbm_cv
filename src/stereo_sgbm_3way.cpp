#include "sgbm_app/options.hpp"
#include "sgbm_app/pipeline.hpp"

#include <exception>
#include <iostream>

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
