#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace sgbm_app {

namespace fs = std::filesystem;

struct ImageNameParts {
    std::string side;
    std::string index;
};

struct StereoPairPaths {
    std::string index;
    fs::path left_path;
    fs::path right_path;
};

struct LoadedStereoPair {
    std::string index;
    fs::path left_path;
    fs::path right_path;
    cv::Mat left_original;
    cv::Mat right_original;
};

cv::Mat loadGray(const std::string& path);
std::string lowerText(std::string text);
bool isSupportedImagePath(const fs::path& path);
bool isDigitsOnly(const std::string& text);
ImageNameParts parseImageName(const fs::path& path);
std::vector<StereoPairPaths> discoverStereoPairs(const std::string& input_dir);
std::vector<LoadedStereoPair> loadStereoPairs(const std::vector<StereoPairPaths>& pairs);
void prepareOutputDirectory(const std::string& output_dir);
fs::path outputPathForIndex(const std::string& output_dir, const std::string& index);
fs::path rectifiedPairOutputPathForIndex(const std::string& output_dir, const std::string& index);
void writeImageOrThrow(const std::string& path, const cv::Mat& image);

}  // namespace sgbm_app
