/**
 * @file pipeline.cpp
 * @brief 批量双目处理管线实现。
 */

#include "sgbm_app/pipeline.hpp"

#include "sgbm_app/camchain.hpp"
#include "sgbm_app/processing.hpp"
#include "sgbm_app/stereo_io.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <numeric>
#include <optional>

namespace sgbm_app {

void printTimingStats(const std::vector<double>& milliseconds, std::ostream& output) {
    const auto [min_it, max_it] = std::minmax_element(milliseconds.begin(), milliseconds.end());
    const double sum = std::accumulate(milliseconds.begin(), milliseconds.end(), 0.0);
    const double avg = sum / static_cast<double>(milliseconds.size());
    const double fps = 1000.0 / avg;

    output << std::fixed << std::setprecision(3)
           << "StereoSGBM compute timing over " << milliseconds.size() << " pairs:\n"
           << "  total:   " << sum << " ms\n"
           << "  average: " << avg << " ms (" << fps << " FPS)\n"
           << "  min:     " << *min_it << " ms\n"
           << "  max:     " << *max_it << " ms\n";
}

int StereoBatchProcessor::run(const Options& options, std::ostream& output) const {
    const std::vector<StereoPairPaths> pair_paths = discoverStereoPairs(options.input_dir);
    prepareOutputDirectory(options.output_dir);
    const std::vector<LoadedStereoPair> pairs = loadStereoPairs(pair_paths);

    std::optional<StereoCalibration> calibration;
    if (!options.camchain_path.empty()) {
        calibration = loadCamchain(options.camchain_path);
    }

    const SgbmParameters sgbm_parameters = sgbmParametersFromOptions(options);
    cv::Ptr<cv::StereoSGBM> matcher = createMatcher(sgbm_parameters);
    std::vector<double> timings;
    timings.reserve(pairs.size());

    cv::Size first_processing_size;
    bool have_processing_size = false;
    for (const auto& pair : pairs) {
        cv::Mat processing_left = pair.left_original;
        cv::Mat processing_right = pair.right_original;
        if (calibration.has_value()) {
            cv::Mat rectified_left;
            cv::Mat rectified_right;
            rectifyStereoPair(*calibration, pair.left_original, pair.right_original,
                              rectified_left, rectified_right);
            processing_left = rectified_left;
            processing_right = rectified_right;
        }

        const cv::Mat left = resizeByScale(processing_left, options.scale);
        const cv::Mat right = resizeByScale(processing_right, options.scale);
        validateSgbmImageGeometry(sgbm_parameters, left.size(), "sample " + pair.index);
        if (!have_processing_size) {
            first_processing_size = left.size();
            have_processing_size = true;
        }

        if (options.save_rectified_pairs) {
            const cv::Mat rectified_pair = makeSideBySideStereoPair(processing_left, processing_right);
            const fs::path rectified_pair_path =
                rectifiedPairOutputPathForIndex(options.output_dir, pair.index);
            writeImageOrThrow(rectified_pair_path.string(), rectified_pair);
        }

        cv::Mat disparity;
        const auto start = std::chrono::steady_clock::now();
        matcher->compute(left, right, disparity);
        const auto stop = std::chrono::steady_clock::now();
        const auto elapsed = std::chrono::duration<double, std::milli>(stop - start).count();
        timings.push_back(elapsed);

        const cv::Mat output_disparity = maybeMedianBlur(disparity, options.median_blur);
        const cv::Mat visualization =
            makeDisparityVisualizationColor(output_disparity, options.min_disparity);
        const fs::path output_path = outputPathForIndex(options.output_dir, pair.index);
        writeImageOrThrow(output_path.string(), visualization);
        output << "Processed:   " << pair.index << " -> " << output_path.string() << "\n";
    }

    const cv::Size input_size = pairs.front().left_original.size();
    output << "Input dir:   " << options.input_dir << "\n"
           << "Output dir:  " << options.output_dir << "\n"
           << "Pairs:       " << pairs.size() << "\n"
           << "Input size:  " << input_size.width << " x " << input_size.height << "\n"
           << "Image size:  " << first_processing_size.width << " x "
           << first_processing_size.height << "\n"
           << "Scale:       scale=" << options.scale << "\n"
           << "Rectification: " << (options.camchain_path.empty() ? "disabled" : "enabled") << "\n"
           << "Rectified pairs: " << (options.save_rectified_pairs ? "saved" : "not saved") << "\n"
           << "Mode:        mode=" << options.mode << "\n"
           << "SGBM params: minDisparity=" << options.min_disparity
           << ", numDisparities=" << options.num_disparities
           << ", blockSize=" << options.block_size
           << ", P1=" << options.p1.value_or(8 * options.block_size * options.block_size)
           << ", P2=" << options.p2.value_or(32 * options.block_size * options.block_size)
           << ", medianBlur=" << options.median_blur << "\n";
    if (!options.camchain_path.empty()) {
        output << "Camchain:    " << options.camchain_path << "\n";
    }
    printTimingStats(timings, output);
    return 0;
}

}  // namespace sgbm_app
