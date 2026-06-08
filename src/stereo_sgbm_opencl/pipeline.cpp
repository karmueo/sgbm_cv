/**
 * @file pipeline.cpp
 * @brief OpenCL stereo batch feasibility pipeline implementation.
 */

#include "sgbm_app/stereo_sgbm_opencl/pipeline.hpp"

#include "sgbm_app/common/camchain.hpp"
#include "sgbm_app/common/processing.hpp"
#include "sgbm_app/stereo_sgbm_3way/point_cloud.hpp"
#include "sgbm_app/stereo_sgbm_3way/stereo_io.hpp"
#include "sgbm_app/stereo_sgbm_opencl/opencl_disparity.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#ifdef SGBM_APP_HAS_XIMGPROC
#include <opencv2/ximgproc/disparity_filter.hpp>
#endif

namespace sgbm_app {
namespace {

namespace fs = std::filesystem;

struct ComparisonMetrics {
    int compared_pixels = 0;
    int opencl_valid_pixels = 0;
    int opencv_valid_pixels = 0;
    double mean_absolute_error = 0.0;
    double bad_pixel_ratio = 0.0;
};

struct PairTiming {
    std::string index;
    double opencl_ms = 0.0;
    double opencl_cost_ms = 0.0;
    double opencl_filter_ms = 0.0;
    double opencl_select_ms = 0.0;
    double opencl_postprocess_ms = 0.0;
    double opencv_ms = 0.0;
    ComparisonMetrics metrics;
};

cv::Mat loadColor(const std::string& path) {
    cv::Mat image = cv::imread(path, cv::IMREAD_UNCHANGED);
    if (image.empty()) {
        throw std::runtime_error("failed to read image: " + path);
    }

    cv::Mat color;
    if (image.channels() == 1) {
        cv::cvtColor(image, color, cv::COLOR_GRAY2BGR);
    } else if (image.channels() == 3) {
        color = image;
    } else if (image.channels() == 4) {
        cv::cvtColor(image, color, cv::COLOR_BGRA2BGR);
    } else {
        throw std::runtime_error("unsupported channel count in image: " + path);
    }

    if (color.depth() != CV_8U) {
        cv::Mat converted;
        cv::normalize(color, converted, 0, 255, cv::NORM_MINMAX, CV_8U);
        color = converted;
    }
    return color;
}

double average(const std::vector<double>& values) {
    if (values.empty()) {
        return 0.0;
    }
    return std::accumulate(values.begin(), values.end(), 0.0) /
           static_cast<double>(values.size());
}

ComparisonMetrics compareDisparities(const cv::Mat& opencl_disparity,
                                      const cv::Mat& opencv_disparity,
                                      int min_disparity) {
    if (opencl_disparity.size() != opencv_disparity.size() ||
        opencl_disparity.type() != CV_16S || opencv_disparity.type() != CV_16S) {
        throw std::runtime_error("OpenCL/OpenCV disparity maps must be matching CV_16S images");
    }

    ComparisonMetrics metrics;
    const short valid_threshold = static_cast<short>((min_disparity - 1) * 16);
    double absolute_error_sum = 0.0;
    int bad_pixels = 0;
    for (int row = 0; row < opencl_disparity.rows; ++row) {
        const short* opencl_row = opencl_disparity.ptr<short>(row);
        const short* opencv_row = opencv_disparity.ptr<short>(row);
        for (int col = 0; col < opencl_disparity.cols; ++col) {
            const bool opencl_valid = opencl_row[col] > valid_threshold;
            const bool opencv_valid = opencv_row[col] > valid_threshold;
            if (opencl_valid) {
                ++metrics.opencl_valid_pixels;
            }
            if (opencv_valid) {
                ++metrics.opencv_valid_pixels;
            }
            if (!opencl_valid || !opencv_valid) {
                continue;
            }
            const double error_pixels =
                std::abs(static_cast<double>(opencl_row[col] - opencv_row[col])) / 16.0;
            absolute_error_sum += error_pixels;
            ++metrics.compared_pixels;
            if (error_pixels > 2.0) {
                ++bad_pixels;
            }
        }
    }

    if (metrics.compared_pixels > 0) {
        metrics.mean_absolute_error =
            absolute_error_sum / static_cast<double>(metrics.compared_pixels);
        metrics.bad_pixel_ratio =
            static_cast<double>(bad_pixels) / static_cast<double>(metrics.compared_pixels);
    }
    return metrics;
}

void appendReport(std::ostream& report,
                  const OpenClOptions& options,
                  const OpenClDeviceInfo& device,
                  const std::vector<PairTiming>& timings) {
    std::vector<double> opencl_ms;
    std::vector<double> opencv_ms;
    opencl_ms.reserve(timings.size());
    opencv_ms.reserve(timings.size());
    for (const PairTiming& timing : timings) {
        opencl_ms.push_back(timing.opencl_ms);
        if (timing.opencv_ms > 0.0) {
            opencv_ms.push_back(timing.opencv_ms);
        }
    }
    const double avg_opencl = average(opencl_ms);
    const double avg_opencv = average(opencv_ms);

    report << std::fixed << std::setprecision(3)
           << "OpenCL feasibility report\n"
           << "  device: " << device.platform_name << " / " << device.device_name
           << " (" << device.device_type << ")\n"
           << "  input: " << options.batch.input_dir << "\n"
           << "  output: " << options.batch.output_dir << "\n"
           << "  image scale: " << options.batch.scale << "\n"
           << "  numDisparities: " << options.batch.num_disparities << "\n"
           << "  blockSize: " << options.batch.block_size << "\n"
           << "  backend: " << options.opencl_backend << "\n"
           << "  average OpenCL matcher: " << avg_opencl << " ms";
    if (avg_opencl > 0.0) {
        report << " (" << (1000.0 / avg_opencl) << " FPS)";
    }
    report << "\n";
    if (options.compare_opencv && avg_opencv > 0.0) {
        report << "  average OpenCV matcher: " << avg_opencv << " ms"
               << " (" << (1000.0 / avg_opencv) << " FPS)\n"
               << "  speedup: " << (avg_opencv / avg_opencl) << "x\n";
    }
    for (const PairTiming& timing : timings) {
        report << "  pair " << timing.index << ": opencl=" << timing.opencl_ms
               << " ms, cost=" << timing.opencl_cost_ms
               << " ms";
        if (timing.opencl_filter_ms > 0.0) {
            report << ", filter=" << timing.opencl_filter_ms << " ms";
        }
        report << ", select=" << timing.opencl_select_ms << " ms";
        if (timing.opencl_postprocess_ms > 0.0) {
            report << ", postprocess=" << timing.opencl_postprocess_ms << " ms";
        }
        if (options.compare_opencv) {
            report << ", opencv=" << timing.opencv_ms
                   << " ms, compared=" << timing.metrics.compared_pixels
                   << ", opencl_valid=" << timing.metrics.opencl_valid_pixels
                   << ", opencv_valid=" << timing.metrics.opencv_valid_pixels
                   << ", mae=" << timing.metrics.mean_absolute_error
                   << " px, bad_pixel_ratio=" << timing.metrics.bad_pixel_ratio;
        }
        report << "\n";
    }
}

}  // namespace

int OpenClBatchProcessor::run(const OpenClOptions& options, std::ostream& output) const {
    if (options.batch.save_point_clouds && options.batch.camchain_path.empty()) {
        throw std::runtime_error("--save-point-clouds requires --camchain");
    }
#ifndef SGBM_APP_HAS_XIMGPROC
    if (options.batch.wls_filter) {
        throw std::runtime_error("--wls-filter requires OpenCV ximgproc support");
    }
#endif

    const std::vector<StereoPairPaths> pair_paths = discoverStereoPairs(options.batch.input_dir);
    prepareOutputDirectory(options.batch.output_dir);
    const std::vector<LoadedStereoPair> pairs = loadStereoPairs(pair_paths);

    std::optional<StereoCalibration> calibration;
    if (!options.batch.camchain_path.empty()) {
        calibration = loadCamchain(options.batch.camchain_path);
    }
    std::optional<cv::Mat> reprojection;
    if (options.batch.save_point_clouds) {
        reprojection = reprojectionMatrixForCalibration(*calibration, options.batch.scale);
    }

    const SgbmParameters parameters = sgbmParametersFromOptions(options.batch);
    OpenClDeviceRequest request;
    request.platform_selector = options.opencl_platform;
    request.device_selector = options.opencl_device;
    request.allow_cpu = options.allow_cpu_opencl;
    request.backend = options.opencl_backend;
    request.prime = options.prime;
    OpenClSgbmMatcher opencl_matcher(parameters, request);

    cv::Ptr<cv::StereoSGBM> opencv_matcher;
    if (options.compare_opencv) {
        opencv_matcher = createMatcher(parameters);
    }

    PointCloudFilterOptions point_cloud_filter;
    point_cloud_filter.min_depth = options.batch.point_cloud_min_depth;
    point_cloud_filter.max_depth = options.batch.point_cloud_max_depth;
    point_cloud_filter.edge_margin = options.batch.point_cloud_edge_margin;
    point_cloud_filter.min_component_area = options.batch.point_cloud_min_component_area;

    std::vector<PairTiming> timings;
    timings.reserve(pairs.size());
    cv::Size first_processing_size;
    bool have_processing_size = false;
    OpenClDeviceInfo selected_device;

    for (const LoadedStereoPair& pair : pairs) {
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

        const cv::Mat left = resizeByScale(processing_left, options.batch.scale);
        const cv::Mat right = resizeByScale(processing_right, options.batch.scale);
        validateSgbmImageGeometry(parameters, left.size(), "sample " + pair.index);
        if (!have_processing_size) {
            first_processing_size = left.size();
            have_processing_size = true;
        }

        if (options.batch.save_rectified_pairs) {
            const cv::Mat rectified_pair = makeSideBySideStereoPair(processing_left, processing_right);
            writeImageOrThrow(rectifiedPairOutputPathForIndex(options.batch.output_dir,
                                                              pair.index)
                                  .string(),
                              rectified_pair);
        }

        cv::Mat matcher_left = left;
        cv::Mat matcher_right = right;
        if (options.opencl_backend == "prime-gif") {
            cv::Mat processing_left_color = loadColor(pair.left_path.string());
            cv::Mat processing_right_color = loadColor(pair.right_path.string());
            if (calibration.has_value()) {
                cv::Mat rectified_left_color;
                cv::Mat rectified_right_color;
                rectifyStereoPair(*calibration, processing_left_color, processing_right_color,
                                  rectified_left_color, rectified_right_color);
                processing_left_color = rectified_left_color;
                processing_right_color = rectified_right_color;
            }
            matcher_left = resizeByScale(processing_left_color, options.batch.scale);
            matcher_right = resizeByScale(processing_right_color, options.batch.scale);
        }

        const OpenClDisparityResult opencl_result =
            opencl_matcher.compute(matcher_left, matcher_right);
        selected_device = opencl_result.device;
        cv::Mat output_disparity = opencl_result.disparity;
        double extra_postprocess_ms = 0.0;
#ifdef SGBM_APP_HAS_XIMGPROC
        if (options.batch.wls_filter) {
            if (opencl_result.right_disparity.empty()) {
                throw std::runtime_error("prime-gif WLS requires right disparity output");
            }
            cv::Ptr<cv::ximgproc::DisparityWLSFilter> wls_filter =
                cv::ximgproc::createDisparityWLSFilterGeneric(true);
            wls_filter->setLambda(options.batch.wls_lambda);
            wls_filter->setSigmaColor(options.batch.wls_sigma_color);
            cv::Mat filtered_disparity;
            const auto wls_start = std::chrono::steady_clock::now();
            wls_filter->filter(opencl_result.disparity, matcher_left,
                               filtered_disparity, opencl_result.right_disparity);
            const auto wls_stop = std::chrono::steady_clock::now();
            extra_postprocess_ms =
                std::chrono::duration<double, std::milli>(wls_stop - wls_start).count();
            output_disparity = filtered_disparity;
        }
#endif
        output_disparity = maybeMedianBlur(output_disparity, options.batch.median_blur);
        const cv::Mat visualization =
            makeDisparityVisualizationColor(output_disparity, options.batch.min_disparity);
        const fs::path output_path = outputPathForIndex(options.batch.output_dir, pair.index);
        writeImageOrThrow(output_path.string(), visualization);

        if (options.batch.save_point_clouds) {
            writePointCloudPly(pointCloudOutputPathForIndex(options.batch.output_dir, pair.index)
                                   .string(),
                               output_disparity, left, *reprojection,
                               options.batch.min_disparity, point_cloud_filter);
        }

        PairTiming timing;
        timing.index = pair.index;
        timing.opencl_ms = opencl_result.compute_milliseconds;
        timing.opencl_cost_ms = opencl_result.cost_milliseconds;
        timing.opencl_filter_ms = opencl_result.filter_milliseconds;
        timing.opencl_select_ms = opencl_result.select_milliseconds;
        timing.opencl_postprocess_ms =
            opencl_result.postprocess_milliseconds + extra_postprocess_ms;
        timing.opencl_ms += extra_postprocess_ms;
        if (options.compare_opencv) {
            cv::Mat opencv_disparity;
            const auto start = std::chrono::steady_clock::now();
            opencv_matcher->compute(left, right, opencv_disparity);
            const auto stop = std::chrono::steady_clock::now();
            timing.opencv_ms =
                std::chrono::duration<double, std::milli>(stop - start).count();
            timing.metrics = compareDisparities(output_disparity, opencv_disparity,
                                                options.batch.min_disparity);
        }
        timings.push_back(timing);
        output << "Processed:   " << pair.index << " -> " << output_path.string()
               << " (opencl=" << std::fixed << std::setprecision(3)
               << timing.opencl_ms << " ms)\n";
    }

    std::ostringstream report;
    appendReport(report, options, selected_device, timings);
    output << report.str();
    if (!options.report_path.empty()) {
        std::ofstream report_file(options.report_path);
        if (!report_file) {
            throw std::runtime_error("failed to open report file: " + options.report_path);
        }
        report_file << report.str();
    }
    return 0;
}

}  // namespace sgbm_app
