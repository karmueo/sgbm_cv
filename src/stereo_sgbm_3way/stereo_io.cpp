/**
 * @file stereo_io.cpp
 * @brief 双目图像发现、加载和输出辅助实现。
 */

#include "sgbm_app/stereo_sgbm_3way/stereo_io.hpp"

#include <algorithm>
#include <cctype>
#include <map>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace sgbm_app {

namespace {

struct PairAccumulator {
    fs::path left_path;
    fs::path right_path;
};

struct SamplePairScan {
    bool saw_left = false;
    bool saw_right = false;
    fs::path left_path;
    fs::path right_path;
};

}  // namespace

cv::Mat loadGray(const std::string& path) {
    cv::Mat image = cv::imread(path, cv::IMREAD_UNCHANGED);
    if (image.empty()) {
        throw std::runtime_error("failed to read image: " + path);
    }

    cv::Mat gray;
    if (image.channels() == 1) {
        gray = image;
    } else if (image.channels() == 3) {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    } else if (image.channels() == 4) {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    } else {
        throw std::runtime_error("unsupported channel count in image: " + path);
    }

    if (gray.depth() != CV_8U) {
        cv::Mat converted;
        cv::normalize(gray, converted, 0, 255, cv::NORM_MINMAX, CV_8U);
        gray = converted;
    }
    return gray;
}

std::string lowerText(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char value) {
        return static_cast<char>(std::tolower(value));
    });
    return text;
}

bool isSupportedImagePath(const fs::path& path) {
    const std::string extension = lowerText(path.extension().string());
    return extension == ".png" || extension == ".jpg" || extension == ".jpeg" ||
           extension == ".bmp" || extension == ".tif" || extension == ".tiff";
}

bool isDigitsOnly(const std::string& text) {
    return !text.empty() &&
           std::all_of(text.begin(), text.end(), [](unsigned char value) {
               return std::isdigit(value) != 0;
           });
}

ImageNameParts parseImageName(const fs::path& path) {
    const std::string stem = path.stem().string();
    const auto underscore = stem.find('_');
    if (underscore == std::string::npos) {
        throw std::runtime_error("image file name must match left_<index> or right_<index>: " +
                                 path.filename().string());
    }

    const std::string side = stem.substr(0, underscore);
    const std::string index = stem.substr(underscore + 1);
    if ((side != "left" && side != "right") || !isDigitsOnly(index)) {
        throw std::runtime_error("image file name must match left_<index> or right_<index>: " +
                                 path.filename().string());
    }
    return {side, index};
}

std::string sampleIndexForDirectory(const fs::path& path) {
    const std::string index = path.filename().string();
    if (!index.empty()) {
        return index;
    }
    return "sample";
}

SamplePairScan scanSampleDirectory(const fs::path& path, const std::string& sample_index) {
    SamplePairScan result;
    for (const auto& entry : fs::directory_iterator(path)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const fs::path image_path = entry.path();
        if (!isSupportedImagePath(image_path)) {
            continue;
        }

        const std::string stem = lowerText(image_path.stem().string());
        if (stem == "left") {
            if (result.saw_left) {
                throw std::runtime_error("duplicate left image for sample " + sample_index);
            }
            result.saw_left = true;
            result.left_path = image_path;
        } else if (stem == "right") {
            if (result.saw_right) {
                throw std::runtime_error("duplicate right image for sample " + sample_index);
            }
            result.saw_right = true;
            result.right_path = image_path;
        }
    }
    return result;
}

bool appendSamplePairIfPresent(const std::string& sample_index,
                               const SamplePairScan& sample,
                               std::vector<StereoPairPaths>& pairs) {
    if (!sample.saw_left && !sample.saw_right) {
        return false;
    }
    if (!sample.saw_left) {
        throw std::runtime_error("missing left image for sample " + sample_index);
    }
    if (!sample.saw_right) {
        throw std::runtime_error("missing right image for sample " + sample_index);
    }
    pairs.push_back({sample_index, sample.left_path, sample.right_path});
    return true;
}

std::vector<StereoPairPaths> discoverStereoPairs(const std::string& input_dir) {
    const fs::path input_path(input_dir);
    if (!fs::is_directory(input_path)) {
        throw std::runtime_error("input path is not a directory: " + input_path.string());
    }

    std::vector<StereoPairPaths> sample_pairs;
    const std::string direct_sample_index = sampleIndexForDirectory(input_path);
    const SamplePairScan direct_sample = scanSampleDirectory(input_path, direct_sample_index);
    if (appendSamplePairIfPresent(direct_sample_index, direct_sample, sample_pairs)) {
        return sample_pairs;
    }

    std::map<std::string, PairAccumulator> by_index;
    for (const auto& entry : fs::directory_iterator(input_path)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const fs::path path = entry.path();
        if (!isSupportedImagePath(path)) {
            continue;
        }

        const ImageNameParts parts = parseImageName(path);
        PairAccumulator& pair = by_index[parts.index];
        if (parts.side == "left") {
            if (!pair.left_path.empty()) {
                throw std::runtime_error("duplicate left image for index " + parts.index);
            }
            pair.left_path = path;
        } else {
            if (!pair.right_path.empty()) {
                throw std::runtime_error("duplicate right image for index " + parts.index);
            }
            pair.right_path = path;
        }
    }

    if (!by_index.empty()) {
        std::vector<StereoPairPaths> pairs;
        pairs.reserve(by_index.size());
        for (const auto& [index, pair] : by_index) {
            if (pair.left_path.empty()) {
                throw std::runtime_error("missing left image for index " + index);
            }
            if (pair.right_path.empty()) {
                throw std::runtime_error("missing right image for index " + index);
            }
            pairs.push_back({index, pair.left_path, pair.right_path});
        }
        return pairs;
    }

    for (const auto& entry : fs::directory_iterator(input_path)) {
        if (!entry.is_directory()) {
            continue;
        }
        const std::string sample_index = entry.path().filename().string();
        const SamplePairScan sample = scanSampleDirectory(entry.path(), sample_index);
        (void)appendSamplePairIfPresent(sample_index, sample, sample_pairs);
    }
    if (sample_pairs.empty()) {
        throw std::runtime_error("no stereo image pairs found in input directory: " + input_path.string());
    }
    std::sort(sample_pairs.begin(), sample_pairs.end(), [](const StereoPairPaths& left,
                                                           const StereoPairPaths& right) {
        return left.index < right.index;
    });
    return sample_pairs;
}

std::vector<LoadedStereoPair> loadStereoPairs(const std::vector<StereoPairPaths>& pairs) {
    std::vector<LoadedStereoPair> loaded;
    loaded.reserve(pairs.size());
    for (const auto& pair : pairs) {
        cv::Mat left = loadGray(pair.left_path.string());
        cv::Mat right = loadGray(pair.right_path.string());
        if (left.size() != right.size()) {
            throw std::runtime_error("left and right images must have the same size for index " +
                                     pair.index);
        }
        loaded.push_back({pair.index, pair.left_path, pair.right_path, left, right});
    }
    return loaded;
}

void prepareOutputDirectory(const std::string& output_dir) {
    const fs::path output_path(output_dir);
    if (fs::exists(output_path)) {
        if (!fs::is_directory(output_path)) {
            throw std::runtime_error("output path exists and is not a directory: " +
                                     output_path.string());
        }
        return;
    }
    if (!fs::create_directories(output_path)) {
        throw std::runtime_error("failed to create output directory: " + output_path.string());
    }
}

fs::path outputPathForIndex(const std::string& output_dir, const std::string& index) {
    return fs::path(output_dir) / ("disparity_" + index + ".png");
}

fs::path rectifiedPairOutputPathForIndex(const std::string& output_dir, const std::string& index) {
    return fs::path(output_dir) / ("rectified_pair_" + index + ".png");
}

void writeImageOrThrow(const std::string& path, const cv::Mat& image) {
    if (!cv::imwrite(path, image)) {
        throw std::runtime_error("failed to write output image: " + path);
    }
}

}  // namespace sgbm_app
