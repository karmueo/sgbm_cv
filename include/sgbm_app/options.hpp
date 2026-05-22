#pragma once

#include <optional>
#include <ostream>
#include <string>

namespace sgbm_app {

struct Options {
    std::string input_dir = "Examples/stereo";
    std::string output_dir = "disparities";
    std::string camchain_path;
    std::string mode = "3way";
    int min_disparity = 0;
    int num_disparities = 64;
    int block_size = 5;
    std::optional<int> p1;
    std::optional<int> p2;
    int uniqueness_ratio = 10;
    int speckle_window_size = 100;
    int speckle_range = 2;
    int disp12_max_diff = 1;
    int pre_filter_cap = 31;
    int median_blur = 0;
    double scale = 0.25;
    bool save_rectified_pairs = false;
};

void printUsage(const char* program, std::ostream& output);
Options parseArgs(int argc, char** argv);
bool parseInt(const std::string& text, int& value);
bool parseDouble(const std::string& text, double& value);
int modeValue(const std::string& mode);
void validateOptions(const Options& options);

}  // namespace sgbm_app
