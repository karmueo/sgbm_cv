#include <cassert>
#include <filesystem>
#include <functional>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "sgbm_app/common/camchain.hpp"
#include "sgbm_app/stereo_sgbm_opencl/opencl_disparity.hpp"
#include "sgbm_app/stereo_sgbm_opencl/options.hpp"
#include "sgbm_app/stereo_sgbm_3way/options.hpp"
#include "sgbm_app/stereo_sgbm_3way/pipeline.hpp"
#include "sgbm_app/stereo_sgbm_3way/point_cloud.hpp"
#include "sgbm_app/common/processing.hpp"
#include "sgbm_app/v4l2_sgbm_viewer/realtime_sgbm_processor.hpp"
#include "sgbm_app/stereo_sgbm_3way/stereo_io.hpp"
#include "sgbm_app/v4l2_common/v4l2_stereo_rectifier.hpp"
#include "sgbm_app/v4l2_common/v4l2_viewer_options.hpp"
#include "sgbm_app/v4l2_sgbm_viewer/v4l2_sgbm_viewer_options.hpp"

namespace {

void expectThrowsWith(const std::string& expected, const std::function<void()>& action) {
    try {
        action();
    } catch (const std::exception& error) {
        if (std::string(error.what()).find(expected) == std::string::npos) {
            throw std::runtime_error("unexpected exception text: " + std::string(error.what()));
        }
        return;
    }
    throw std::runtime_error("expected exception was not thrown: " + expected);
}

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::filesystem::path makeTempDir(const std::string& name) {
    const auto path = std::filesystem::temp_directory_path() / name;
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
    return path;
}

void writeTextFile(const std::filesystem::path& path, const std::string& content) {
    std::ofstream output(path);
    output << content;
}

void testOptionsDefaultsAndValidation() {
    const char* argv[] = {"stereo_sgbm_3way"};
    sgbm_app::Options options = sgbm_app::parseArgs(1, const_cast<char**>(argv));

    assert(options.input_dir == "Examples/stereo");
    assert(options.output_dir == "disparities");
    assert(options.mode == "3way");
    assert(options.num_disparities == 64);
    assert(options.block_size == 5);
    assert(options.scale == 0.25);
    require(!options.wls_filter, "WLS filter should be disabled by default");
    require(options.wls_lambda == 8000.0, "default WLS lambda should be 8000");
    require(options.wls_sigma_color == 1.5, "default WLS sigma color should be 1.5");
    require(!options.save_point_clouds, "point cloud output should be disabled by default");
    require(options.point_cloud_min_depth == 0.0, "default point cloud min depth should be 0m");
    require(options.point_cloud_max_depth == 5.0, "default point cloud max depth should be 5m");
    require(options.point_cloud_edge_margin == 2, "default point cloud edge margin should be 2");
    require(options.point_cloud_min_component_area == 64,
            "default point cloud component threshold should be 64");
    sgbm_app::validateOptions(options);

    options.scale = 0.0;
    expectThrowsWith("--scale must be > 0 and <= 1.0", [&] {
        sgbm_app::validateOptions(options);
    });

    options.scale = 0.25;
    options.point_cloud_max_depth = 0.0;
    expectThrowsWith("--point-cloud-max-depth must be > 0", [&] {
        sgbm_app::validateOptions(options);
    });

    options.point_cloud_max_depth = 5.0;
    options.point_cloud_min_depth = -1.0;
    expectThrowsWith("--point-cloud-min-depth must be >= 0", [&] {
        sgbm_app::validateOptions(options);
    });

    options.point_cloud_min_depth = 6.0;
    expectThrowsWith("--point-cloud-min-depth must be <= --point-cloud-max-depth", [&] {
        sgbm_app::validateOptions(options);
    });

    options.point_cloud_min_depth = 0.0;
    options.point_cloud_edge_margin = -1;
    expectThrowsWith("--point-cloud-edge-margin must be >= 0", [&] {
        sgbm_app::validateOptions(options);
    });

    options.point_cloud_edge_margin = 2;
    options.point_cloud_min_component_area = -1;
    expectThrowsWith("--point-cloud-min-component-area must be >= 0", [&] {
        sgbm_app::validateOptions(options);
    });

    options.point_cloud_min_component_area = 64;
    options.wls_lambda = 0.0;
    expectThrowsWith("--wls-lambda must be > 0", [&] {
        sgbm_app::validateOptions(options);
    });

    options.wls_lambda = 8000.0;
    options.wls_sigma_color = 0.0;
    expectThrowsWith("--wls-sigma-color must be > 0", [&] {
        sgbm_app::validateOptions(options);
    });
}

void testParseArgsEnablesPointCloudOutput() {
    const char* argv[] = {"stereo_sgbm_3way", "--save-point-clouds",
                          "--point-cloud-max-depth", "3.5"};
    const sgbm_app::Options options = sgbm_app::parseArgs(4, const_cast<char**>(argv));

    require(options.save_point_clouds, "point cloud output should be enabled");
    require(options.point_cloud_max_depth == 3.5, "point cloud max depth should parse");
}

void testParseArgsPointCloudFilteringAndWlsOptions() {
    const char* argv[] = {
        "stereo_sgbm_3way",
        "--save-point-clouds",
        "--point-cloud-min-depth", "0.25",
        "--point-cloud-max-depth", "4.0",
        "--point-cloud-edge-margin", "3",
        "--point-cloud-min-component-area", "128",
        "--wls-filter",
        "--wls-lambda", "9000",
        "--wls-sigma-color", "2.0"};
    const sgbm_app::Options options =
        sgbm_app::parseArgs(static_cast<int>(sizeof(argv) / sizeof(argv[0])),
                            const_cast<char**>(argv));

    require(options.save_point_clouds, "point cloud output should be enabled");
    require(options.point_cloud_min_depth == 0.25, "point cloud min depth should parse");
    require(options.point_cloud_max_depth == 4.0, "point cloud max depth should parse");
    require(options.point_cloud_edge_margin == 3, "point cloud edge margin should parse");
    require(options.point_cloud_min_component_area == 128,
            "point cloud component threshold should parse");
    require(options.wls_filter, "WLS filter should be enabled");
    require(options.wls_lambda == 9000.0, "WLS lambda should parse");
    require(options.wls_sigma_color == 2.0, "WLS sigma color should parse");
}

void testParseArgsRejectsInvalidInteger() {
    const char* argv[] = {"stereo_sgbm_3way", "--num-disparities", "abc"};
    expectThrowsWith("invalid integer for --num-disparities", [&] {
        (void)sgbm_app::parseArgs(3, const_cast<char**>(argv));
    });
}

void testParseArgsReadsConfigFile() {
    const auto root = makeTempDir("sgbm_unit_batch_config");
    const auto config = root / "batch.yml";
    writeTextFile(config,
                  "batch:\n"
                  "  input: images\n"
                  "  camchain: calibration/stereo.yml\n"
                  "output:\n"
                  "  dir: results\n"
                  "  save_rectified_pairs: true\n"
                  "  save_point_clouds: 1\n"
                  "  point_cloud_min_depth: 0.25\n"
                  "  point_cloud_max_depth: 4.5\n"
                  "  point_cloud_edge_margin: 3\n"
                  "  point_cloud_min_component_area: 128\n"
                  "sgbm:\n"
                  "  mode: hh\n"
                  "  min_disparity: 1\n"
                  "  num_disparities: 32\n"
                  "  block_size: 7\n"
                  "  p1: 100\n"
                  "  p2: 400\n"
                  "  uniqueness_ratio: 12\n"
                  "  speckle_window_size: 80\n"
                  "  speckle_range: 3\n"
                  "  disp12_max_diff: 2\n"
                  "  pre_filter_cap: 21\n"
                  "  median_blur: 3\n"
                  "  scale: 0.5\n"
                  "  wls_filter:\n"
                  "    enabled: false\n"
                  "    lambda: 9000\n"
                  "    sigma_color: 2.0\n");
    const std::string config_path = config.string();
    const char* argv[] = {"stereo_sgbm_3way", "--config", config_path.c_str()};

    const sgbm_app::Options options = sgbm_app::parseArgs(3, const_cast<char**>(argv));

    require(options.input_dir == (root / "images").string(), "config input path should resolve");
    require(options.camchain_path == (root / "calibration/stereo.yml").string(),
            "config camchain path should resolve");
    require(options.output_dir == (root / "results").string(),
            "config output path should resolve");
    require(options.save_rectified_pairs, "config should enable rectified pair output");
    require(options.save_point_clouds, "config should enable point cloud output");
    require(options.point_cloud_min_depth == 0.25, "config point cloud min depth should parse");
    require(options.point_cloud_max_depth == 4.5, "config point cloud max depth should parse");
    require(options.point_cloud_edge_margin == 3, "config point cloud margin should parse");
    require(options.point_cloud_min_component_area == 128,
            "config point cloud area should parse");
    require(options.mode == "hh", "config mode should parse");
    require(options.min_disparity == 1, "config min disparity should parse");
    require(options.num_disparities == 32, "config num disparities should parse");
    require(options.block_size == 7, "config block size should parse");
    require(options.p1 == 100, "config P1 should parse");
    require(options.p2 == 400, "config P2 should parse");
    require(options.uniqueness_ratio == 12, "config uniqueness ratio should parse");
    require(options.speckle_window_size == 80, "config speckle window should parse");
    require(options.speckle_range == 3, "config speckle range should parse");
    require(options.disp12_max_diff == 2, "config disp12 max diff should parse");
    require(options.pre_filter_cap == 21, "config pre-filter cap should parse");
    require(options.median_blur == 3, "config median blur should parse");
    require(options.scale == 0.5, "config scale should parse");
    require(!options.wls_filter, "config WLS filter should parse");
    require(options.wls_lambda == 9000.0, "config WLS lambda should parse");
    require(options.wls_sigma_color == 2.0, "config WLS sigma color should parse");

    std::filesystem::remove_all(root);
}

void testParseArgsCommandLineOverridesConfigFile() {
    const auto root = makeTempDir("sgbm_unit_batch_config_override");
    const auto config = root / "batch.yml";
    writeTextFile(config,
                  "%YAML:1.0\n"
                  "batch:\n"
                  "  input: images\n"
                  "output:\n"
                  "  dir: results\n"
                  "sgbm:\n"
                  "  num_disparities: 32\n");
    const std::string config_path = config.string();
    const char* argv[] = {"stereo_sgbm_3way", "--config", config_path.c_str(),
                          "--input", "cli-images", "--output", "cli-results",
                          "--num-disparities", "64"};

    const sgbm_app::Options options =
        sgbm_app::parseArgs(static_cast<int>(sizeof(argv) / sizeof(argv[0])),
                            const_cast<char**>(argv));

    require(options.input_dir == "cli-images", "CLI input should override config");
    require(options.output_dir == "cli-results", "CLI output should override config");
    require(options.num_disparities == 64, "CLI SGBM option should override config");

    std::filesystem::remove_all(root);
}

void testParseArgsConfigRejectsUnknownField() {
    const auto root = makeTempDir("sgbm_unit_batch_config_unknown");
    const auto config = root / "batch.yml";
    writeTextFile(config,
                  "%YAML:1.0\n"
                  "batch:\n"
                  "  unknown: 1\n");
    const std::string config_path = config.string();
    const char* argv[] = {"stereo_sgbm_3way", "--config", config_path.c_str()};

    expectThrowsWith("unknown config field: batch.unknown", [&] {
        (void)sgbm_app::parseArgs(3, const_cast<char**>(argv));
    });

    std::filesystem::remove_all(root);
}

void testParseArgsRejectsMissingConfigFile() {
    const char* argv[] = {"stereo_sgbm_3way", "--config", "missing-batch.yml"};

    expectThrowsWith("failed to read config: missing-batch.yml", [&] {
        (void)sgbm_app::parseArgs(3, const_cast<char**>(argv));
    });
}

void testParseArgsConfigRejectsInvalidType() {
    const auto root = makeTempDir("sgbm_unit_batch_config_type");
    const auto config = root / "batch.yml";
    writeTextFile(config,
                  "%YAML:1.0\n"
                  "sgbm:\n"
                  "  num_disparities: bad\n");
    const std::string config_path = config.string();
    const char* argv[] = {"stereo_sgbm_3way", "--config", config_path.c_str()};

    expectThrowsWith("config field sgbm.num_disparities must be an integer", [&] {
        (void)sgbm_app::parseArgs(3, const_cast<char**>(argv));
    });

    std::filesystem::remove_all(root);
}

void testParseArgsRejectsDuplicateConfigOption() {
    const char* argv[] = {"stereo_sgbm_3way", "--config", "a.yml", "--config", "b.yml"};

    expectThrowsWith("--config may only be specified once", [&] {
        (void)sgbm_app::parseArgs(5, const_cast<char**>(argv));
    });
}

void testParseArgsRejectsEmptyConfigOption() {
    const char* argv[] = {"stereo_sgbm_3way", "--config", ""};

    expectThrowsWith("--config must not be empty", [&] {
        (void)sgbm_app::parseArgs(3, const_cast<char**>(argv));
    });
}

void testImageNameParsing() {
    const auto left = sgbm_app::parseImageName(std::filesystem::path("left_0007.png"));
    assert(left.side == "left");
    assert(left.index == "0007");

    expectThrowsWith("image file name must match left_<index> or right_<index>", [] {
        (void)sgbm_app::parseImageName(std::filesystem::path("center_0007.png"));
    });
}

void testDiscoverStereoPairsDetectsMissingRight() {
    const auto dir = makeTempDir("sgbm_unit_missing_right");
    std::ofstream(dir / "left_0000.png").put('x');

    expectThrowsWith("missing right image for index 0000", [&] {
        (void)sgbm_app::discoverStereoPairs(dir.string());
    });

    std::filesystem::remove_all(dir);
}

void testDiscoverStereoPairsSupportsSingleSampleDirectory() {
    const auto root = makeTempDir("sgbm_unit_single_sample");
    const auto sample = root / "kitti";
    std::filesystem::create_directories(sample);
    std::ofstream(sample / "left.png").put('x');
    std::ofstream(sample / "right.png").put('x');
    std::ofstream(sample / "ground.png").put('x');

    const std::vector<sgbm_app::StereoPairPaths> pairs =
        sgbm_app::discoverStereoPairs(sample.string());

    assert(pairs.size() == 1);
    assert(pairs[0].index == "kitti");
    assert(pairs[0].left_path.filename() == "left.png");
    assert(pairs[0].right_path.filename() == "right.png");

    const std::vector<sgbm_app::StereoPairPaths> trailing_separator_pairs =
        sgbm_app::discoverStereoPairs(sample.string() + std::filesystem::path::preferred_separator);

    assert(trailing_separator_pairs.size() == 1);
    assert(trailing_separator_pairs[0].index == "kitti");

    std::filesystem::remove_all(root);
}

void testDiscoverStereoPairsSupportsSamplesRootDirectory() {
    const auto root = makeTempDir("sgbm_unit_samples_root");
    const auto cones = root / "cones";
    const auto teddy = root / "teddy";
    std::filesystem::create_directories(cones);
    std::filesystem::create_directories(teddy);
    std::ofstream(cones / "left.png").put('x');
    std::ofstream(cones / "right.png").put('x');
    std::ofstream(teddy / "left.png").put('x');
    std::ofstream(teddy / "right.png").put('x');
    std::ofstream(teddy / "ground.png").put('x');

    const std::vector<sgbm_app::StereoPairPaths> pairs =
        sgbm_app::discoverStereoPairs(root.string());

    assert(pairs.size() == 2);
    assert(pairs[0].index == "cones");
    assert(pairs[0].left_path.filename() == "left.png");
    assert(pairs[0].right_path.filename() == "right.png");
    assert(pairs[1].index == "teddy");
    assert(pairs[1].left_path.filename() == "left.png");
    assert(pairs[1].right_path.filename() == "right.png");

    std::filesystem::remove_all(root);
}

void testDiscoverStereoPairsDetectsMissingSampleRight() {
    const auto root = makeTempDir("sgbm_unit_missing_sample_right");
    const auto sample = root / "kitti";
    std::filesystem::create_directories(sample);
    std::ofstream(sample / "left.png").put('x');

    expectThrowsWith("missing right image for sample kitti", [&] {
        (void)sgbm_app::discoverStereoPairs(root.string());
    });

    std::filesystem::remove_all(root);
}

void testLoadCamchainFixture() {
    const sgbm_app::StereoCalibration calibration =
        sgbm_app::loadCamchain("stereo-camchain.yaml");

    assert(calibration.cam0.camera_model == "pinhole");
    assert(calibration.cam1.distortion_model == "radtan");
    assert(calibration.cam0.intrinsics.size() == 4);
    assert(calibration.cam0.resolution == cv::Size(1920, 1080));

    expectThrowsWith("camchain camera resolutions must match", [] {
        (void)sgbm_app::loadCamchain("tests/fixtures/camera-resolution-mismatch-camchain.yaml");
    });
}

void testDisparityVisualization() {
    cv::Mat disparity(1, 3, CV_16S);
    disparity.at<short>(0, 0) = -16;
    disparity.at<short>(0, 1) = 0;
    disparity.at<short>(0, 2) = 32;

    const cv::Mat visualization = sgbm_app::makeDisparityVisualizationColor(disparity, 0);
    assert(visualization.type() == CV_8UC3);
    assert(visualization.size() == disparity.size());
    assert(visualization.at<cv::Vec3b>(0, 0) == cv::Vec3b(0, 0, 0));

    cv::Mat invalid(1, 2, CV_16S, cv::Scalar(-16));
    expectThrowsWith("computed disparity contains no valid pixels", [&] {
        (void)sgbm_app::makeDisparityVisualizationColor(invalid, 0);
    });
}

void testDepthMapMillimetersConvertsValidDisparity() {
    cv::Mat disparity(1, 4, CV_16S);
    disparity.at<short>(0, 0) = -16;
    disparity.at<short>(0, 1) = 0;
    disparity.at<short>(0, 2) = 32;
    disparity.at<short>(0, 3) = 64;

    const cv::Mat depth =
        sgbm_app::makeDepthMapMillimeters(disparity, 0, 100.0, 0.1);

    assert(depth.type() == CV_16U);
    assert(depth.size() == disparity.size());
    assert(depth.at<unsigned short>(0, 0) == 0);
    assert(depth.at<unsigned short>(0, 1) == 0);
    assert(depth.at<unsigned short>(0, 2) == 5000);
    assert(depth.at<unsigned short>(0, 3) == 2500);
}

void testValidateSgbmImageGeometryRejectsTooWideDisparitySearch() {
    sgbm_app::SgbmParameters parameters;
    parameters.min_disparity = 0;
    parameters.num_disparities = 208;

    sgbm_app::validateSgbmImageGeometry(parameters, cv::Size(216, 190), "sample bull");

    parameters.num_disparities = 224;
    expectThrowsWith("sample bull image size 216x190 is too narrow", [&] {
        sgbm_app::validateSgbmImageGeometry(parameters, cv::Size(216, 190), "sample bull");
    });
}

void testBatchProcessorRejectsTooWideDisparityBeforeWritingOutput() {
    const auto root = makeTempDir("sgbm_unit_batch_geometry");
    const auto output = root / "output";
    cv::Mat left(190, 216, CV_8UC1, cv::Scalar(128));
    cv::Mat right(190, 216, CV_8UC1, cv::Scalar(128));
    require(cv::imwrite((root / "left.png").string(), left), "failed to write test left image");
    require(cv::imwrite((root / "right.png").string(), right), "failed to write test right image");

    sgbm_app::Options options;
    options.input_dir = root.string();
    options.output_dir = output.string();
    options.num_disparities = 224;
    options.scale = 1.0;
    options.save_rectified_pairs = true;

    const sgbm_app::StereoBatchProcessor processor;
    std::ostringstream stream;
    expectThrowsWith("sample sgbm_unit_batch_geometry image size 216x190 is too narrow", [&] {
        (void)processor.run(options, stream);
    });
    assert(!std::filesystem::exists(output / "rectified_pair_sgbm_unit_batch_geometry.png"));
    assert(!std::filesystem::exists(output / "disparity_sgbm_unit_batch_geometry.png"));

    std::filesystem::remove_all(root);
}

void testBatchProcessorRequiresCamchainForPointClouds() {
    const auto root = makeTempDir("sgbm_unit_point_cloud_requires_camchain");
    const auto output = root / "output";
    cv::Mat left(32, 96, CV_8UC1, cv::Scalar(128));
    cv::Mat right(32, 96, CV_8UC1, cv::Scalar(128));
    require(cv::imwrite((root / "left.png").string(), left), "failed to write test left image");
    require(cv::imwrite((root / "right.png").string(), right), "failed to write test right image");

    sgbm_app::Options options;
    options.input_dir = root.string();
    options.output_dir = output.string();
    options.num_disparities = 16;
    options.scale = 1.0;
    options.save_point_clouds = true;

    const sgbm_app::StereoBatchProcessor processor;
    std::ostringstream stream;
    expectThrowsWith("--save-point-clouds requires --camchain", [&] {
        (void)processor.run(options, stream);
    });
    assert(!std::filesystem::exists(output / "point_cloud_sgbm_unit_point_cloud_requires_camchain.ply"));

    std::filesystem::remove_all(root);
}

void testPointCloudPlyWriterFiltersInvalidDisparityAndWritesGrayscaleColor() {
    const auto root = makeTempDir("sgbm_unit_point_cloud_ply");
    const auto path = root / "cloud.ply";

    cv::Mat disparity(1, 3, CV_16S);
    disparity.at<short>(0, 0) = -16;
    disparity.at<short>(0, 1) = 32;
    disparity.at<short>(0, 2) = 64;

    cv::Mat left_gray(1, 3, CV_8UC1);
    left_gray.at<uchar>(0, 0) = 10;
    left_gray.at<uchar>(0, 1) = 20;
    left_gray.at<uchar>(0, 2) = 30;

    const cv::Mat reprojection = (cv::Mat_<double>(4, 4) <<
        1.0, 0.0, 0.0, -1.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 2.0,
        0.0, 0.0, 10.0, 0.0);

    sgbm_app::PointCloudFilterOptions filter_options;
    filter_options.max_depth = 0.07;
    filter_options.edge_margin = 0;
    filter_options.min_component_area = 0;

    sgbm_app::writePointCloudPly(path.string(), disparity, left_gray, reprojection, 0,
                                 filter_options);

    std::ifstream input(path);
    const std::string content((std::istreambuf_iterator<char>(input)),
                              std::istreambuf_iterator<char>());

    require(content.find("ply\n") == 0, "PLY header should start with ply");
    require(content.find("format ascii 1.0\n") != std::string::npos, "PLY should be ASCII");
    require(content.find("element vertex 1\n") != std::string::npos,
            "PLY should contain only one retained point");
    require(content.find("property float x\n") != std::string::npos, "PLY should contain x");
    require(content.find("property uchar red\n") != std::string::npos, "PLY should contain color");
    require(content.find("20 20 20\n") == std::string::npos,
            "PLY should filter the far low-disparity point");
    require(content.find("30 30 30\n") != std::string::npos, "PLY should keep the near point");

    std::filesystem::remove_all(root);
}

void testPointCloudPlyWriterFiltersDepthMarginsAndSmallComponents() {
    const auto root = makeTempDir("sgbm_unit_point_cloud_filtering");
    const auto path = root / "cloud.ply";

    cv::Mat disparity(5, 7, CV_16S, cv::Scalar(-16));
    cv::Mat left_gray(5, 7, CV_8UC1);
    for (int row = 0; row < left_gray.rows; ++row) {
        for (int col = 0; col < left_gray.cols; ++col) {
            left_gray.at<uchar>(row, col) = static_cast<uchar>(row * 20 + col);
        }
    }

    for (int row = 1; row <= 3; ++row) {
        for (int col = 1; col <= 3; ++col) {
            disparity.at<short>(row, col) = 32;
        }
    }
    disparity.at<short>(2, 2) = 64;
    disparity.at<short>(0, 3) = 32;
    disparity.at<short>(2, 5) = 32;

    const cv::Mat reprojection = (cv::Mat_<double>(4, 4) <<
        1.0, 0.0, 0.0, -1.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 2.0,
        0.0, 0.0, 10.0, 0.0);

    sgbm_app::PointCloudFilterOptions filter_options;
    filter_options.min_depth = 0.06;
    filter_options.max_depth = 0.2;
    filter_options.edge_margin = 1;
    filter_options.min_component_area = 4;

    sgbm_app::writePointCloudPly(path.string(), disparity, left_gray, reprojection, 0,
                                 filter_options);

    std::ifstream input(path);
    const std::string content((std::istreambuf_iterator<char>(input)),
                              std::istreambuf_iterator<char>());

    require(content.find("element vertex 8\n") != std::string::npos,
            "PLY should retain only the large component pixels within depth range");
    require(content.find("3 3 3\n") == std::string::npos,
            "PLY should filter points inside the edge margin");
    require(content.find("45 45 45\n") == std::string::npos,
            "PLY should filter small isolated components");
    require(content.find("42 42 42\n") == std::string::npos,
            "PLY should filter points closer than min depth");
    require(content.find("21 21 21\n") != std::string::npos,
            "PLY should keep retained component points");

    std::filesystem::remove_all(root);
}

void testV4l2ViewerDefaults() {
    const char* argv[] = {"v4l2_mjpeg_viewer"};
    const sgbm_app::V4l2ViewerOptions options =
        sgbm_app::parseV4l2ViewerArgs(1, const_cast<char**>(argv));

    assert(options.device == "/dev/video11");
    assert(options.width == 3840);
    assert(options.height == 1080);
    assert(options.fps == 60);
    assert(options.camchain_path.empty());
    assert(options.window_name == "V4L2 MJPEG Viewer");
}

void testV4l2ViewerParsesCamchainPath() {
    const char* argv[] = {"v4l2_mjpeg_viewer", "--camchain", "stereo-camchain.yaml"};
    const sgbm_app::V4l2ViewerOptions options =
        sgbm_app::parseV4l2ViewerArgs(3, const_cast<char**>(argv));

    assert(options.camchain_path == "stereo-camchain.yaml");
}

void testV4l2ViewerPipelineUsesMjpegCaps() {
    sgbm_app::V4l2ViewerOptions options;
    options.device = "/dev/video3";
    options.width = 1280;
    options.height = 720;
    options.fps = 30;

    const std::string pipeline = sgbm_app::buildV4l2MjpegPipeline(options);

    assert(pipeline.find("v4l2src device=/dev/video3") != std::string::npos);
    assert(pipeline.find("image/jpeg,width=1280,height=720,framerate=30/1") !=
           std::string::npos);
    assert(pipeline.find("jpegdec") != std::string::npos);
    assert(pipeline.find("appsink") != std::string::npos);
}

void testV4l2ViewerRejectsInvalidDimensions() {
    const char* argv[] = {"v4l2_mjpeg_viewer", "--width", "0"};
    expectThrowsWith("--width must be a positive integer", [&] {
        (void)sgbm_app::parseV4l2ViewerArgs(3, const_cast<char**>(argv));
    });
}

sgbm_app::StereoCalibration makeTinyStereoCalibration() {
    sgbm_app::StereoCalibration calibration;
    calibration.cam0.camera_model = "pinhole";
    calibration.cam0.distortion_model = "radtan";
    calibration.cam0.intrinsics = {2.0, 2.0, 2.0, 1.0};
    calibration.cam0.distortion_coeffs = {0.0, 0.0, 0.0, 0.0};
    calibration.cam0.resolution = cv::Size(4, 2);
    calibration.cam1 = calibration.cam0;
    calibration.rotation_cam1_cam0 = cv::Mat::eye(3, 3, CV_64F);
    calibration.translation_cam1_cam0 = (cv::Mat_<double>(3, 1) << -0.1, 0.0, 0.0);
    return calibration;
}

sgbm_app::StereoCalibration makeRealtimeStereoCalibration() {
    sgbm_app::StereoCalibration calibration;
    calibration.cam0.camera_model = "pinhole";
    calibration.cam0.distortion_model = "radtan";
    calibration.cam0.intrinsics = {80.0, 80.0, 48.0, 16.0};
    calibration.cam0.distortion_coeffs = {0.0, 0.0, 0.0, 0.0};
    calibration.cam0.resolution = cv::Size(96, 32);
    calibration.cam1 = calibration.cam0;
    calibration.rotation_cam1_cam0 = cv::Mat::eye(3, 3, CV_64F);
    calibration.translation_cam1_cam0 = (cv::Mat_<double>(3, 1) << -0.1, 0.0, 0.0);
    return calibration;
}

void testV4l2RectifierRejectsMismatchedCombinedFrameSize() {
    const sgbm_app::V4l2StereoRectifier rectifier(makeTinyStereoCalibration());
    cv::Mat too_narrow(2, 7, CV_8UC3);

    expectThrowsWith("combined stereo frame size 7x2 does not match expected 8x2", [&] {
        (void)rectifier.rectifyCombinedFrame(too_narrow);
    });
}

void testV4l2RectifierReturnsCombinedRectifiedFrame() {
    const sgbm_app::V4l2StereoRectifier rectifier(makeTinyStereoCalibration());
    cv::Mat combined(2, 8, CV_8UC3, cv::Scalar(32, 64, 96));

    const cv::Mat rectified = rectifier.rectifyCombinedFrame(combined);

    assert(rectified.size() == combined.size());
    assert(rectified.type() == combined.type());
}

void testV4l2RectifierReturnsSeparateRectifiedFrames() {
    const sgbm_app::V4l2StereoRectifier rectifier(makeTinyStereoCalibration());
    cv::Mat combined(2, 8, CV_8UC3, cv::Scalar(32, 64, 96));

    const sgbm_app::RectifiedStereoPair rectified = rectifier.rectifyCombinedFrameToPair(combined);

    assert(rectified.left.size() == cv::Size(4, 2));
    assert(rectified.right.size() == cv::Size(4, 2));
    assert(rectified.left.type() == combined.type());
    assert(rectified.right.type() == combined.type());
}

void testV4l2SgbmViewerDefaultsCamchain() {
    const char* argv[] = {"v4l2_sgbm_viewer"};
    const sgbm_app::V4l2SgbmViewerOptions options =
        sgbm_app::parseV4l2SgbmViewerArgs(1, const_cast<char**>(argv));

    assert(options.capture.camchain_path == "stereo-camchain.yaml");
}

void testV4l2SgbmViewerParsesCaptureAndSgbmOptions() {
    const char* argv[] = {
        "v4l2_sgbm_viewer", "--device", "/dev/video3", "--width", "1280",
        "--height", "720", "--fps", "30", "--camchain", "stereo-camchain.yaml",
        "--window-name", "Depth", "--mode", "sgbm", "--num-disparities", "32",
        "--block-size", "7", "--scale", "0.5", "--median-blur", "3",
        "--wls-filter", "--wls-lambda", "9000", "--wls-sigma-color", "2.0",
        "--save-dir", "build/captures"};
    const sgbm_app::V4l2SgbmViewerOptions options =
        sgbm_app::parseV4l2SgbmViewerArgs(static_cast<int>(sizeof(argv) / sizeof(argv[0])),
                                          const_cast<char**>(argv));

    assert(options.capture.device == "/dev/video3");
    assert(options.capture.width == 1280);
    assert(options.capture.height == 720);
    assert(options.capture.fps == 30);
    assert(options.capture.camchain_path == "stereo-camchain.yaml");
    assert(options.capture.window_name == "Depth");
    assert(options.sgbm.mode == "sgbm");
    assert(options.sgbm.num_disparities == 32);
    assert(options.sgbm.block_size == 7);
    assert(options.sgbm.scale == 0.5);
    assert(options.sgbm.median_blur == 3);
    assert(options.sgbm.wls_filter);
    assert(options.sgbm.wls_lambda == 9000.0);
    assert(options.sgbm.wls_sigma_color == 2.0);
    assert(options.save_dir == "build/captures");
}

void testV4l2SgbmViewerRejectsEmptySaveDir() {
    const char* argv[] = {"v4l2_sgbm_viewer", "--save-dir", ""};

    expectThrowsWith("--save-dir must not be empty", [&] {
        (void)sgbm_app::parseV4l2SgbmViewerArgs(3, const_cast<char**>(argv));
    });
}

void testV4l2SgbmViewerRejectsInvalidWlsParameters() {
    const char* lambda_argv[] = {"v4l2_sgbm_viewer", "--wls-lambda", "0"};
    expectThrowsWith("--wls-lambda must be > 0", [&] {
        (void)sgbm_app::parseV4l2SgbmViewerArgs(3, const_cast<char**>(lambda_argv));
    });

    const char* sigma_argv[] = {"v4l2_sgbm_viewer", "--wls-sigma-color", "0"};
    expectThrowsWith("--wls-sigma-color must be > 0", [&] {
        (void)sgbm_app::parseV4l2SgbmViewerArgs(3, const_cast<char**>(sigma_argv));
    });
}

void testV4l2SgbmViewerParsesConfigFile() {
    const auto root = makeTempDir("sgbm_unit_v4l2_sgbm_config");
    const auto config = root / "viewer.yml";
    writeTextFile(config,
                  "capture:\n"
                  "  device: /dev/video5\n"
                  "  width: 2560\n"
                  "  height: 720\n"
                  "  fps: 30\n"
                  "  camchain: calibration/stereo.yml\n"
                  "  window_name: Configured Depth\n"
                  "output:\n"
                  "  save_dir: captures\n"
                  "sgbm:\n"
                  "  mode: hh\n"
                  "  min_disparity: 1\n"
                  "  num_disparities: 32\n"
                  "  block_size: 7\n"
                  "  p1: 100\n"
                  "  p2: 400\n"
                  "  uniqueness_ratio: 12\n"
                  "  speckle_window_size: 80\n"
                  "  speckle_range: 3\n"
                  "  disp12_max_diff: 2\n"
                  "  pre_filter_cap: 21\n"
                  "  median_blur: 3\n"
                  "  scale: 0.5\n"
                  "  wls_filter:\n"
                  "    enabled: 1\n"
                  "    lambda: 9000\n"
                  "    sigma_color: 2.0\n");
    const std::string config_path = config.string();
    const char* argv[] = {"v4l2_sgbm_viewer", "--config", config_path.c_str()};

    const sgbm_app::V4l2SgbmViewerOptions options =
        sgbm_app::parseV4l2SgbmViewerArgs(3, const_cast<char**>(argv));

    assert(options.capture.device == "/dev/video5");
    assert(options.capture.width == 2560);
    assert(options.capture.height == 720);
    assert(options.capture.fps == 30);
    assert(options.capture.camchain_path == (root / "calibration/stereo.yml").string());
    assert(options.capture.window_name == "Configured Depth");
    assert(options.save_dir == (root / "captures").string());
    assert(options.sgbm.mode == "hh");
    assert(options.sgbm.min_disparity == 1);
    assert(options.sgbm.num_disparities == 32);
    assert(options.sgbm.block_size == 7);
    assert(options.sgbm.p1 == 100);
    assert(options.sgbm.p2 == 400);
    assert(options.sgbm.uniqueness_ratio == 12);
    assert(options.sgbm.speckle_window_size == 80);
    assert(options.sgbm.speckle_range == 3);
    assert(options.sgbm.disp12_max_diff == 2);
    assert(options.sgbm.pre_filter_cap == 21);
    assert(options.sgbm.median_blur == 3);
    assert(options.sgbm.scale == 0.5);
    assert(options.sgbm.wls_filter);
    assert(options.sgbm.wls_lambda == 9000.0);
    assert(options.sgbm.wls_sigma_color == 2.0);

    std::filesystem::remove_all(root);
}

void testV4l2SgbmViewerCommandLineOverridesConfigFile() {
    const auto root = makeTempDir("sgbm_unit_v4l2_sgbm_config_override");
    const auto config = root / "viewer.yml";
    writeTextFile(config,
                  "%YAML:1.0\n"
                  "capture:\n"
                  "  device: /dev/video5\n"
                  "sgbm:\n"
                  "  num_disparities: 32\n");
    const std::string config_path = config.string();
    const char* argv[] = {"v4l2_sgbm_viewer", "--config", config_path.c_str(),
                          "--device", "/dev/video9", "--num-disparities", "64"};

    const sgbm_app::V4l2SgbmViewerOptions options =
        sgbm_app::parseV4l2SgbmViewerArgs(static_cast<int>(sizeof(argv) / sizeof(argv[0])),
                                          const_cast<char**>(argv));

    assert(options.capture.device == "/dev/video9");
    assert(options.sgbm.num_disparities == 64);

    std::filesystem::remove_all(root);
}

void testV4l2SgbmViewerConfigRejectsUnknownField() {
    const auto root = makeTempDir("sgbm_unit_v4l2_sgbm_config_unknown");
    const auto config = root / "viewer.yml";
    writeTextFile(config,
                  "%YAML:1.0\n"
                  "capture:\n"
                  "  unknown: 1\n");
    const std::string config_path = config.string();
    const char* argv[] = {"v4l2_sgbm_viewer", "--config", config_path.c_str()};

    expectThrowsWith("unknown config field: capture.unknown", [&] {
        (void)sgbm_app::parseV4l2SgbmViewerArgs(3, const_cast<char**>(argv));
    });

    std::filesystem::remove_all(root);
}

void testV4l2SgbmViewerRejectsMissingConfigFile() {
    const char* argv[] = {"v4l2_sgbm_viewer", "--config", "missing-viewer.yml"};

    expectThrowsWith("failed to read config: missing-viewer.yml", [&] {
        (void)sgbm_app::parseV4l2SgbmViewerArgs(3, const_cast<char**>(argv));
    });
}

void testV4l2SgbmViewerConfigRejectsInvalidType() {
    const auto root = makeTempDir("sgbm_unit_v4l2_sgbm_config_type");
    const auto config = root / "viewer.yml";
    writeTextFile(config,
                  "%YAML:1.0\n"
                  "capture:\n"
                  "  width: bad\n");
    const std::string config_path = config.string();
    const char* argv[] = {"v4l2_sgbm_viewer", "--config", config_path.c_str()};

    expectThrowsWith("config field capture.width must be an integer", [&] {
        (void)sgbm_app::parseV4l2SgbmViewerArgs(3, const_cast<char**>(argv));
    });

    std::filesystem::remove_all(root);
}

void testV4l2SgbmViewerRejectsDuplicateConfigOption() {
    const char* argv[] = {"v4l2_sgbm_viewer", "--config", "a.yml", "--config", "b.yml"};

    expectThrowsWith("--config may only be specified once", [&] {
        (void)sgbm_app::parseV4l2SgbmViewerArgs(5, const_cast<char**>(argv));
    });
}

void testV4l2SgbmViewerHelpDoesNotReadConfigFile() {
    const char* argv[] = {"v4l2_sgbm_viewer", "--help", "--config", "missing-viewer.yml"};
    const sgbm_app::V4l2SgbmViewerOptions options =
        sgbm_app::parseV4l2SgbmViewerArgs(4, const_cast<char**>(argv));

    assert(options.show_help);
}

void testRealtimeSgbmProcessorProducesColorDisparity() {
    const sgbm_app::V4l2StereoRectifier rectifier(makeRealtimeStereoCalibration());
    sgbm_app::SgbmParameters parameters;
    parameters.num_disparities = 16;
    parameters.block_size = 3;
    parameters.scale = 1.0;
    parameters.speckle_window_size = 0;
    parameters.uniqueness_ratio = 0;

    constexpr int width = 96;
    constexpr int height = 32;
    constexpr int disparity = 4;
    cv::Mat left(height, width, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat right(height, width, CV_8UC3, cv::Scalar(0, 0, 0));
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            const auto value = static_cast<uchar>((row * 17 + col * 13 + ((col / 4) % 2) * 60) % 256);
            left.at<cv::Vec3b>(row, col) = cv::Vec3b(value, value, value);
            if (col + disparity < width) {
                right.at<cv::Vec3b>(row, col) = left.at<cv::Vec3b>(row, col + disparity);
            }
        }
    }
    cv::Mat combined;
    cv::hconcat(left, right, combined);

    const sgbm_app::RealtimeStereoSgbmProcessor processor(rectifier, parameters);
    const sgbm_app::RealtimeSgbmResult result = processor.process(combined);

    assert(result.raw_left.type() == CV_8UC3);
    assert(result.raw_left.size() == cv::Size(width, height));
    assert(result.raw_right.type() == CV_8UC3);
    assert(result.raw_right.size() == cv::Size(width, height));
    assert(result.disparity.type() == CV_16S);
    assert(result.disparity.size() == cv::Size(width, height));
    assert(result.visualization.type() == CV_8UC3);
    assert(result.visualization.size() == cv::Size(width, height));
    assert(result.depth_millimeters.type() == CV_16U);
    assert(result.depth_millimeters.size() == cv::Size(width, height));
    assert(result.compute_milliseconds >= 0.0);
}

#ifdef SGBM_APP_HAS_XIMGPROC
void testRealtimeSgbmProcessorProducesColorDisparityWithWls() {
    const cv::Mat left = cv::imread("Examples/data/bull/left.png", cv::IMREAD_COLOR);
    const cv::Mat right = cv::imread("Examples/data/bull/right.png", cv::IMREAD_COLOR);
    require(!left.empty(), "failed to load bull left image");
    require(!right.empty(), "failed to load bull right image");
    require(left.size() == right.size(), "bull stereo pair sizes should match");

    sgbm_app::StereoCalibration calibration;
    calibration.cam0.camera_model = "pinhole";
    calibration.cam0.distortion_model = "radtan";
    calibration.cam0.intrinsics = {300.0, 300.0,
                                   static_cast<double>(left.cols) / 2.0,
                                   static_cast<double>(left.rows) / 2.0};
    calibration.cam0.distortion_coeffs = {0.0, 0.0, 0.0, 0.0};
    calibration.cam0.resolution = left.size();
    calibration.cam1 = calibration.cam0;
    calibration.rotation_cam1_cam0 = cv::Mat::eye(3, 3, CV_64F);
    calibration.translation_cam1_cam0 = (cv::Mat_<double>(3, 1) << -0.1, 0.0, 0.0);

    const sgbm_app::V4l2StereoRectifier rectifier(calibration);
    sgbm_app::SgbmParameters parameters;
    parameters.num_disparities = 64;
    parameters.block_size = 5;
    parameters.scale = 0.5;
    parameters.wls_filter = true;
    parameters.wls_lambda = 9000.0;
    parameters.wls_sigma_color = 2.0;

    cv::Mat combined;
    cv::hconcat(left, right, combined);

    const sgbm_app::RealtimeStereoSgbmProcessor processor(rectifier, parameters);
    const sgbm_app::RealtimeSgbmResult result = processor.process(combined);

    assert(result.disparity.type() == CV_16S);
    assert(result.disparity.size() == sgbm_app::scaledImageSize(left.size(), parameters.scale));
    assert(result.visualization.type() == CV_8UC3);
    assert(result.visualization.size() == result.disparity.size());
    assert(result.depth_millimeters.type() == CV_16U);
    assert(result.depth_millimeters.size() == result.disparity.size());
}
#endif

void testRealtimeSgbmProcessorRejectsTooWideDisparitySearch() {
    const sgbm_app::V4l2StereoRectifier rectifier(makeRealtimeStereoCalibration());
    sgbm_app::SgbmParameters parameters;
    parameters.num_disparities = 64;
    parameters.scale = 0.5;

    expectThrowsWith("realtime stereo frame image size 48x16 is too narrow", [&] {
        (void)sgbm_app::RealtimeStereoSgbmProcessor(rectifier, parameters);
    });
}

void testOpenClOptionsDefaultsAndValidation() {
    const char* argv[] = {"stereo_sgbm_opencl"};
    const sgbm_app::OpenClOptions options =
        sgbm_app::parseOpenClArgs(1, const_cast<char**>(argv));

    assert(options.batch.input_dir == "Examples/stereo");
    assert(options.batch.output_dir == "disparities-opencl");
    require(!options.compare_opencv, "OpenCV comparison should be disabled by default");
    require(!options.allow_cpu_opencl, "CPU OpenCL fallback should be disabled by default");
    require(options.opencl_platform.empty(), "default OpenCL platform selector should be empty");
    require(options.opencl_device.empty(), "default OpenCL device selector should be empty");
    require(options.opencl_backend == "sad-parallel",
            "default OpenCL backend should be sad-parallel");
    require(options.prime.subsample_rate == 8, "default PRiME subsample rate should be 8");
    require(options.prime.output_side == "both", "default PRiME output side should be both");
    require(options.prime.postprocess == "joint_wmf", "default PRiME postprocess should be JointWMF");
    require(options.prime.pp_radius == 9, "default PRiME postprocess radius should be 9");
    require(options.prime.subpixel, "default PRiME subpixel should be enabled");
    require(options.report_path.empty(), "default report path should be empty");
    sgbm_app::validateOpenClOptions(options);

    const char* compare_argv[] = {"stereo_sgbm_opencl", "--compare-opencv",
                                  "--allow-cpu-opencl", "--report", "report.txt",
                                  "--opencl-platform", "0", "--opencl-device", "cpu",
                                  "--opencl-backend", "sad-pyramid-roi"};
    const sgbm_app::OpenClOptions compare_options =
        sgbm_app::parseOpenClArgs(static_cast<int>(sizeof(compare_argv) / sizeof(compare_argv[0])),
                                  const_cast<char**>(compare_argv));
    require(compare_options.compare_opencv, "OpenCV comparison should parse");
    require(compare_options.allow_cpu_opencl, "CPU OpenCL fallback should parse");
    require(compare_options.report_path == "report.txt", "report path should parse");
    require(compare_options.opencl_platform == "0", "platform selector should parse");
    require(compare_options.opencl_device == "cpu", "device selector should parse");
    require(compare_options.opencl_backend == "sad-pyramid-roi",
            "backend selector should parse");

    const char* sgm2_argv[] = {"stereo_sgbm_opencl", "--opencl-backend", "sad-sgm2"};
    const sgbm_app::OpenClOptions sgm2_options =
        sgbm_app::parseOpenClArgs(3, const_cast<char**>(sgm2_argv));
    require(sgm2_options.opencl_backend == "sad-sgm2", "SGM2 backend selector should parse");

    const char* tile_argv[] = {"stereo_sgbm_opencl", "--opencl-backend", "sad-tile"};
    const sgbm_app::OpenClOptions tile_options =
        sgbm_app::parseOpenClArgs(3, const_cast<char**>(tile_argv));
    require(tile_options.opencl_backend == "sad-tile", "tile backend selector should parse");

    const char* prime_argv[] = {"stereo_sgbm_opencl", "--opencl-backend", "prime-gif",
                                "--prime-subsample-rate", "4",
                                "--prime-output-side", "left_only",
                                "--prime-postprocess", "none",
                                "--prime-pp-radius", "5",
                                "--prime-no-subpixel",
                                "--wls-filter"};
    const sgbm_app::OpenClOptions prime_options =
        sgbm_app::parseOpenClArgs(static_cast<int>(sizeof(prime_argv) / sizeof(prime_argv[0])),
                                  const_cast<char**>(prime_argv));
    require(prime_options.opencl_backend == "prime-gif", "PRiME backend selector should parse");
    require(prime_options.prime.subsample_rate == 4, "PRiME subsample rate should parse");
    require(prime_options.prime.output_side == "both",
            "WLS should force PRiME right-disparity output");
    require(prime_options.prime.postprocess == "none", "PRiME postprocess should parse");
    require(prime_options.prime.pp_radius == 5, "PRiME pp radius should parse");
    require(!prime_options.prime.subpixel, "PRiME no-subpixel flag should parse");
    require(prime_options.batch.wls_filter, "PRiME backend should allow WLS option");

    const char* invalid_backend_argv[] = {"stereo_sgbm_opencl", "--opencl-backend", "bad"};
    expectThrowsWith("--opencl-backend must be one of: sad-parallel, sad-naive, "
                     "census-parallel, sad-sgm2, sad-pyramid-roi, sad-tile, "
                     "sad-pyramid-roi-fallback, prime-gif",
                     [&] {
                         (void)sgbm_app::parseOpenClArgs(
                             3, const_cast<char**>(invalid_backend_argv));
                     });

    const char* wls_argv[] = {"stereo_sgbm_opencl", "--wls-filter"};
    expectThrowsWith("--wls-filter is not supported by stereo_sgbm_opencl feasibility backend", [&] {
        (void)sgbm_app::parseOpenClArgs(2, const_cast<char**>(wls_argv));
    });

    const char* invalid_prime_argv[] = {"stereo_sgbm_opencl", "--opencl-backend", "prime-gif",
                                        "--prime-subsample-rate", "3"};
    expectThrowsWith("--prime-subsample-rate must be one of: 2, 4, 8", [&] {
        (void)sgbm_app::parseOpenClArgs(
            static_cast<int>(sizeof(invalid_prime_argv) / sizeof(invalid_prime_argv[0])),
            const_cast<char**>(invalid_prime_argv));
    });
}

void testOpenClOptionsReadsConfigFileAndCommandLineOverridesIt() {
    const auto root = makeTempDir("sgbm_unit_opencl_config");
    const auto config = root / "opencl.yml";
    writeTextFile(config,
                  "batch:\n"
                  "  input: images\n"
                  "  camchain: calibration/stereo.yml\n"
                  "output:\n"
                  "  dir: results\n"
                  "sgbm:\n"
                  "  num_disparities: 32\n"
                  "  block_size: 3\n"
                  "  scale: 0.5\n"
                  "opencl:\n"
                  "  platform: rusticl\n"
                  "  device: Mali\n"
                  "  backend: sad-pyramid-roi\n"
                  "  allow_cpu: true\n"
                  "  compare_opencv: true\n"
                  "  report: reports/opencl.txt\n"
                  "  prime:\n"
                  "    subsample_rate: 2\n"
                  "    output_side: left_only\n"
                  "    postprocess: none\n"
                  "    pp_radius: 7\n"
                  "    subpixel: false\n");
    const std::string config_path = config.string();
    const char* argv[] = {"stereo_sgbm_opencl", "--config", config_path.c_str(),
                          "--opencl-backend", "sad-sgm2", "--output", "cli-results"};

    const sgbm_app::OpenClOptions options =
        sgbm_app::parseOpenClArgs(static_cast<int>(sizeof(argv) / sizeof(argv[0])),
                                  const_cast<char**>(argv));

    require(options.batch.input_dir == (root / "images").string(),
            "OpenCL config input path should resolve");
    require(options.batch.camchain_path == (root / "calibration/stereo.yml").string(),
            "OpenCL config camchain path should resolve");
    require(options.batch.output_dir == "cli-results", "CLI output should override config");
    require(options.batch.num_disparities == 32, "OpenCL config SGBM option should parse");
    require(options.batch.block_size == 3, "OpenCL config block size should parse");
    require(options.batch.scale == 0.5, "OpenCL config scale should parse");
    require(options.opencl_platform == "rusticl", "OpenCL platform should parse from config");
    require(options.opencl_device == "Mali", "OpenCL device should parse from config");
    require(options.opencl_backend == "sad-sgm2", "CLI backend should override OpenCL config");
    require(options.allow_cpu_opencl, "OpenCL CPU fallback should parse from config");
    require(options.compare_opencv, "OpenCV comparison should parse from config");
    require(options.report_path == (root / "reports/opencl.txt").string(),
            "OpenCL report path should resolve relative to config");
    require(options.prime.subsample_rate == 2, "PRiME config subsample rate should parse");
    require(options.prime.output_side == "left_only", "PRiME config output side should parse");
    require(options.prime.postprocess == "none", "PRiME config postprocess should parse");
    require(options.prime.pp_radius == 7, "PRiME config pp radius should parse");
    require(!options.prime.subpixel, "PRiME config subpixel flag should parse");

    std::filesystem::remove_all(root);
}

void testOpenClOptionsConfigRejectsUnknownOpenClField() {
    const auto root = makeTempDir("sgbm_unit_opencl_config_unknown");
    const auto config = root / "opencl.yml";
    writeTextFile(config,
                  "opencl:\n"
                  "  backend: sad-pyramid-roi\n"
                  "  typo: true\n");
    const std::string config_path = config.string();
    const char* argv[] = {"stereo_sgbm_opencl", "--config", config_path.c_str()};

    expectThrowsWith("unknown config field: opencl.typo", [&] {
        (void)sgbm_app::parseOpenClArgs(3, const_cast<char**>(argv));
    });

    std::filesystem::remove_all(root);
}

void testOpenClDeviceSelectionRequiresGpuUnlessCpuFallbackIsExplicit() {
    std::vector<sgbm_app::OpenClDeviceInfo> devices = {
        {"Portable Computing Language", "cpu--cortex-a53", "CPU", 0, 0},
        {"Mali Platform", "Mali-G52 MC3", "GPU", 1, 0},
    };

    sgbm_app::OpenClDeviceRequest request;
    const sgbm_app::OpenClDeviceInfo selected = sgbm_app::selectOpenClDevice(devices, request);
    require(selected.device_name == "Mali-G52 MC3", "default selection should prefer GPU");

    devices.pop_back();
    expectThrowsWith("no GPU OpenCL device found", [&] {
        (void)sgbm_app::selectOpenClDevice(devices, request);
    });

    request.allow_cpu = true;
    const sgbm_app::OpenClDeviceInfo fallback = sgbm_app::selectOpenClDevice(devices, request);
    require(fallback.device_name == "cpu--cortex-a53", "explicit CPU fallback should select CPU");
}

void testOpenClMatcherProducesCv16sDisparityWhenRuntimeIsAvailable() {
    const std::vector<sgbm_app::OpenClDeviceInfo> devices = sgbm_app::listOpenClDevices();
    sgbm_app::OpenClDeviceRequest request;
    request.allow_cpu = true;
    if (devices.empty()) {
        return;
    }

    sgbm_app::SgbmParameters parameters;
    parameters.min_disparity = 0;
    parameters.num_disparities = 16;
    parameters.block_size = 5;
    parameters.uniqueness_ratio = 0;
    parameters.scale = 1.0;
    parameters.speckle_window_size = 0;
    parameters.speckle_range = 0;
    parameters.disp12_max_diff = -1;

    constexpr int width = 64;
    constexpr int height = 32;
    constexpr int shift = 4;
    cv::Mat left(height, width, CV_8UC1, cv::Scalar(20));
    cv::Mat right(height, width, CV_8UC1, cv::Scalar(20));
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            if (col == 32 || col == 33 || (row == 10 && col > 20 && col < 45)) {
                left.at<uchar>(row, col) = 220;
            }
        }
    }
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            if (col + shift < width) {
                right.at<uchar>(row, col) = left.at<uchar>(row, col + shift);
            }
        }
    }

    sgbm_app::OpenClSgbmMatcher matcher(parameters, request);
    const sgbm_app::OpenClDisparityResult result = matcher.compute(left, right);

    assert(result.disparity.type() == CV_16S);
    assert(result.disparity.size() == left.size());
    require(result.compute_milliseconds >= 0.0, "OpenCL compute timing should be non-negative");
    int matching_pixels = 0;
    int valid_pixels = 0;
    for (int row = 8; row < 24; ++row) {
        for (int col = 28; col < 40; ++col) {
            const short value = result.disparity.at<short>(row, col);
            if (value > 0) {
                ++valid_pixels;
            }
            if (std::abs(static_cast<int>(value) - shift * 16) <= 16) {
                ++matching_pixels;
            }
        }
    }
    if (valid_pixels <= 0) {
        throw std::runtime_error("OpenCL matcher should produce valid disparity pixels; valid=" +
                                 std::to_string(valid_pixels) + ", matching=" +
                                 std::to_string(matching_pixels));
    }
    require(matching_pixels > valid_pixels / 3,
            "OpenCL matcher should recover the synthetic horizontal shift");
}

void testOpenClParallelBackendMatchesNaiveBackendWhenRuntimeIsAvailable() {
    const std::vector<sgbm_app::OpenClDeviceInfo> devices = sgbm_app::listOpenClDevices();
    if (devices.empty()) {
        return;
    }

    sgbm_app::SgbmParameters parameters;
    parameters.min_disparity = 0;
    parameters.num_disparities = 16;
    parameters.block_size = 5;
    parameters.uniqueness_ratio = 0;
    parameters.scale = 1.0;
    parameters.speckle_window_size = 0;
    parameters.speckle_range = 0;
    parameters.disp12_max_diff = -1;

    constexpr int width = 64;
    constexpr int height = 32;
    constexpr int shift = 4;
    cv::Mat left(height, width, CV_8UC1, cv::Scalar(20));
    cv::Mat right(height, width, CV_8UC1, cv::Scalar(20));
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            if (col == 32 || col == 33 || (row == 10 && col > 20 && col < 45)) {
                left.at<uchar>(row, col) = 220;
            }
        }
    }
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            if (col + shift < width) {
                right.at<uchar>(row, col) = left.at<uchar>(row, col + shift);
            }
        }
    }

    sgbm_app::OpenClDeviceRequest naive_request;
    naive_request.allow_cpu = true;
    naive_request.backend = "sad-naive";
    sgbm_app::OpenClSgbmMatcher naive_matcher(parameters, naive_request);
    const sgbm_app::OpenClDisparityResult naive = naive_matcher.compute(left, right);

    sgbm_app::OpenClDeviceRequest parallel_request;
    parallel_request.allow_cpu = true;
    parallel_request.backend = "sad-parallel";
    sgbm_app::OpenClSgbmMatcher parallel_matcher(parameters, parallel_request);
    const sgbm_app::OpenClDisparityResult parallel = parallel_matcher.compute(left, right);

    assert(parallel.disparity.type() == CV_16S);
    assert(parallel.disparity.size() == left.size());
    require(parallel.backend == "sad-parallel", "parallel result should report backend");
    require(parallel.cost_milliseconds >= 0.0, "parallel cost timing should be non-negative");
    require(parallel.select_milliseconds >= 0.0, "parallel select timing should be non-negative");

    int differences = 0;
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            if (parallel.disparity.at<short>(row, col) != naive.disparity.at<short>(row, col)) {
                ++differences;
            }
        }
    }
    require(differences == 0, "parallel backend should match naive backend on synthetic input");
}

void testOpenClCensusBackendRecoversSyntheticShiftWhenRuntimeIsAvailable() {
    const std::vector<sgbm_app::OpenClDeviceInfo> devices = sgbm_app::listOpenClDevices();
    if (devices.empty()) {
        return;
    }

    sgbm_app::SgbmParameters parameters;
    parameters.min_disparity = 0;
    parameters.num_disparities = 16;
    parameters.block_size = 5;
    parameters.uniqueness_ratio = 0;
    parameters.scale = 1.0;
    parameters.speckle_window_size = 0;
    parameters.speckle_range = 0;
    parameters.disp12_max_diff = -1;

    constexpr int width = 64;
    constexpr int height = 32;
    constexpr int shift = 4;
    cv::Mat left(height, width, CV_8UC1);
    cv::Mat right(height, width, CV_8UC1, cv::Scalar(0));
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            left.at<uchar>(row, col) =
                static_cast<uchar>((row * 17 + col * 31 + ((row + col) % 7) * 23) % 251);
        }
    }
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col + shift < width; ++col) {
            right.at<uchar>(row, col) = left.at<uchar>(row, col + shift);
        }
    }

    sgbm_app::OpenClDeviceRequest request;
    request.allow_cpu = true;
    request.backend = "census-parallel";
    sgbm_app::OpenClSgbmMatcher matcher(parameters, request);
    const sgbm_app::OpenClDisparityResult result = matcher.compute(left, right);

    assert(result.disparity.type() == CV_16S);
    assert(result.disparity.size() == left.size());
    require(result.backend == "census-parallel", "census result should report backend");

    int matching_pixels = 0;
    int valid_pixels = 0;
    for (int row = 8; row < height - 8; ++row) {
        for (int col = 18; col < width - 8; ++col) {
            const short value = result.disparity.at<short>(row, col);
            if (value > 0) {
                ++valid_pixels;
            }
            if (std::abs(static_cast<int>(value) - shift * 16) <= 16) {
                ++matching_pixels;
            }
        }
    }
    require(valid_pixels > 0, "census backend should produce valid disparity pixels");
    require(matching_pixels > valid_pixels / 3,
            "census backend should recover the synthetic horizontal shift");
}

void testOpenClSgm2BackendRecoversSyntheticShiftWhenRuntimeIsAvailable() {
    const std::vector<sgbm_app::OpenClDeviceInfo> devices = sgbm_app::listOpenClDevices();
    if (devices.empty()) {
        return;
    }

    sgbm_app::SgbmParameters parameters;
    parameters.min_disparity = 0;
    parameters.num_disparities = 16;
    parameters.block_size = 5;
    parameters.uniqueness_ratio = 0;
    parameters.scale = 1.0;
    parameters.speckle_window_size = 0;
    parameters.speckle_range = 0;
    parameters.disp12_max_diff = -1;
    parameters.p1 = 24;
    parameters.p2 = 96;

    constexpr int width = 80;
    constexpr int height = 40;
    constexpr int shift = 5;
    cv::Mat left(height, width, CV_8UC1);
    cv::Mat right(height, width, CV_8UC1, cv::Scalar(0));
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            left.at<uchar>(row, col) =
                static_cast<uchar>((row * 19 + col * 29 + ((row * col) % 11) * 17) % 251);
        }
    }
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col + shift < width; ++col) {
            right.at<uchar>(row, col) = left.at<uchar>(row, col + shift);
        }
    }

    sgbm_app::OpenClDeviceRequest request;
    request.allow_cpu = true;
    request.backend = "sad-sgm2";
    sgbm_app::OpenClSgbmMatcher matcher(parameters, request);
    const sgbm_app::OpenClDisparityResult result = matcher.compute(left, right);

    assert(result.disparity.type() == CV_16S);
    assert(result.disparity.size() == left.size());
    require(result.backend == "sad-sgm2", "SGM2 result should report backend");

    int matching_pixels = 0;
    int valid_pixels = 0;
    for (int row = 8; row < height - 8; ++row) {
        for (int col = 20; col < width - 8; ++col) {
            const short value = result.disparity.at<short>(row, col);
            if (value > 0) {
                ++valid_pixels;
            }
            if (std::abs(static_cast<int>(value) - shift * 16) <= 16) {
                ++matching_pixels;
            }
        }
    }
    require(valid_pixels > 0, "SGM2 backend should produce valid disparity pixels");
    require(matching_pixels > valid_pixels / 2,
            "SGM2 backend should recover the synthetic horizontal shift");
}

void testOpenClPyramidRoiBackendRecoversSyntheticShiftWhenRuntimeIsAvailable() {
    const std::vector<sgbm_app::OpenClDeviceInfo> devices = sgbm_app::listOpenClDevices();
    if (devices.empty()) {
        return;
    }

    sgbm_app::SgbmParameters parameters;
    parameters.min_disparity = 0;
    parameters.num_disparities = 16;
    parameters.block_size = 5;
    parameters.uniqueness_ratio = 0;
    parameters.scale = 1.0;
    parameters.speckle_window_size = 0;
    parameters.speckle_range = 0;
    parameters.disp12_max_diff = -1;

    constexpr int width = 96;
    constexpr int height = 48;
    constexpr int shift = 6;
    cv::Mat left(height, width, CV_8UC1);
    cv::Mat right(height, width, CV_8UC1, cv::Scalar(0));
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            left.at<uchar>(row, col) =
                static_cast<uchar>((row * 13 + col * 37 + ((row + col * 3) % 9) * 21) % 251);
        }
    }
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col + shift < width; ++col) {
            right.at<uchar>(row, col) = left.at<uchar>(row, col + shift);
        }
    }

    sgbm_app::OpenClDeviceRequest request;
    request.allow_cpu = true;
    request.backend = "sad-pyramid-roi";
    sgbm_app::OpenClSgbmMatcher matcher(parameters, request);
    const sgbm_app::OpenClDisparityResult result = matcher.compute(left, right);

    assert(result.disparity.type() == CV_16S);
    assert(result.disparity.size() == left.size());
    require(result.backend == "sad-pyramid-roi", "pyramid ROI result should report backend");

    int matching_pixels = 0;
    int valid_pixels = 0;
    for (int row = 10; row < height - 10; ++row) {
        for (int col = 24; col < width - 8; ++col) {
            const short value = result.disparity.at<short>(row, col);
            if (value > 0) {
                ++valid_pixels;
            }
            if (std::abs(static_cast<int>(value) - shift * 16) <= 16) {
                ++matching_pixels;
            }
        }
    }
    require(valid_pixels > 0, "pyramid ROI backend should produce valid disparity pixels");
    require(matching_pixels > valid_pixels / 2,
            "pyramid ROI backend should recover the synthetic horizontal shift");
}

void testOpenClTileBackendMatchesParallelBackendWhenRuntimeIsAvailable() {
    const std::vector<sgbm_app::OpenClDeviceInfo> devices = sgbm_app::listOpenClDevices();
    if (devices.empty()) {
        return;
    }

    sgbm_app::SgbmParameters parameters;
    parameters.min_disparity = 0;
    parameters.num_disparities = 16;
    parameters.block_size = 5;
    parameters.uniqueness_ratio = 0;
    parameters.scale = 1.0;
    parameters.speckle_window_size = 0;
    parameters.speckle_range = 0;
    parameters.disp12_max_diff = -1;

    constexpr int width = 80;
    constexpr int height = 40;
    constexpr int shift = 5;
    cv::Mat left(height, width, CV_8UC1);
    cv::Mat right(height, width, CV_8UC1, cv::Scalar(0));
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            left.at<uchar>(row, col) =
                static_cast<uchar>((row * 23 + col * 17 + ((row + col) % 5) * 31) % 251);
        }
    }
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col + shift < width; ++col) {
            right.at<uchar>(row, col) = left.at<uchar>(row, col + shift);
        }
    }

    sgbm_app::OpenClDeviceRequest parallel_request;
    parallel_request.allow_cpu = true;
    parallel_request.backend = "sad-parallel";
    sgbm_app::OpenClSgbmMatcher parallel_matcher(parameters, parallel_request);
    const sgbm_app::OpenClDisparityResult parallel = parallel_matcher.compute(left, right);

    sgbm_app::OpenClDeviceRequest tile_request;
    tile_request.allow_cpu = true;
    tile_request.backend = "sad-tile";
    sgbm_app::OpenClSgbmMatcher tile_matcher(parameters, tile_request);
    const sgbm_app::OpenClDisparityResult tile = tile_matcher.compute(left, right);

    assert(tile.disparity.type() == CV_16S);
    assert(tile.disparity.size() == left.size());
    require(tile.backend == "sad-tile", "tile result should report backend");

    int differences = 0;
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            if (tile.disparity.at<short>(row, col) !=
                parallel.disparity.at<short>(row, col)) {
                ++differences;
            }
        }
    }
    require(differences == 0, "tile backend should match SAD parallel backend");
}

void testOpenClPyramidRoiFallbackBackendRecoversSyntheticShiftWhenRuntimeIsAvailable() {
    const std::vector<sgbm_app::OpenClDeviceInfo> devices = sgbm_app::listOpenClDevices();
    if (devices.empty()) {
        return;
    }

    sgbm_app::SgbmParameters parameters;
    parameters.min_disparity = 0;
    parameters.num_disparities = 16;
    parameters.block_size = 5;
    parameters.uniqueness_ratio = 0;
    parameters.scale = 1.0;
    parameters.speckle_window_size = 0;
    parameters.speckle_range = 0;
    parameters.disp12_max_diff = -1;

    constexpr int width = 96;
    constexpr int height = 48;
    constexpr int shift = 6;
    cv::Mat left(height, width, CV_8UC1);
    cv::Mat right(height, width, CV_8UC1, cv::Scalar(0));
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            left.at<uchar>(row, col) =
                static_cast<uchar>((row * 11 + col * 41 + ((row * 2 + col) % 13) * 19) % 251);
        }
    }
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col + shift < width; ++col) {
            right.at<uchar>(row, col) = left.at<uchar>(row, col + shift);
        }
    }

    sgbm_app::OpenClDeviceRequest request;
    request.allow_cpu = true;
    request.backend = "sad-pyramid-roi-fallback";
    sgbm_app::OpenClSgbmMatcher matcher(parameters, request);
    const sgbm_app::OpenClDisparityResult result = matcher.compute(left, right);

    assert(result.disparity.type() == CV_16S);
    assert(result.disparity.size() == left.size());
    require(result.backend == "sad-pyramid-roi-fallback",
            "pyramid ROI fallback result should report backend");

    int matching_pixels = 0;
    int valid_pixels = 0;
    for (int row = 10; row < height - 10; ++row) {
        for (int col = 24; col < width - 8; ++col) {
            const short value = result.disparity.at<short>(row, col);
            if (value > 0) {
                ++valid_pixels;
            }
            if (std::abs(static_cast<int>(value) - shift * 16) <= 16) {
                ++matching_pixels;
            }
        }
    }
    require(valid_pixels > 0, "pyramid ROI fallback backend should produce valid pixels");
    require(matching_pixels > valid_pixels / 2,
            "pyramid ROI fallback backend should recover the synthetic shift");
}

void testOpenClPrimeGifBackendRecoversSyntheticShiftWhenRuntimeIsAvailable() {
    const std::vector<sgbm_app::OpenClDeviceInfo> devices = sgbm_app::listOpenClDevices();
    if (devices.empty()) {
        return;
    }

    sgbm_app::SgbmParameters parameters;
    parameters.min_disparity = 0;
    parameters.num_disparities = 16;
    parameters.block_size = 5;
    parameters.uniqueness_ratio = 0;
    parameters.scale = 1.0;
    parameters.speckle_window_size = 0;
    parameters.speckle_range = 0;
    parameters.disp12_max_diff = -1;

    constexpr int width = 96;
    constexpr int height = 48;
    constexpr int shift = 6;
    cv::Mat left(height, width, CV_8UC3);
    cv::Mat right(height, width, CV_8UC3, cv::Scalar(0, 0, 0));
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            left.at<cv::Vec3b>(row, col) = cv::Vec3b(
                static_cast<uchar>((row * 13 + col * 37) % 251),
                static_cast<uchar>((row * 17 + col * 19 + 40) % 251),
                static_cast<uchar>((row * 7 + col * 29 + ((row + col) % 9) * 21) % 251));
        }
    }
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col + shift < width; ++col) {
            right.at<cv::Vec3b>(row, col) = left.at<cv::Vec3b>(row, col + shift);
        }
    }

    sgbm_app::OpenClDeviceRequest request;
    request.allow_cpu = true;
    request.backend = "prime-gif";
    request.prime.subsample_rate = 4;
    request.prime.postprocess = "none";
    request.prime.output_side = "both";
    request.prime.subpixel = true;
    sgbm_app::OpenClSgbmMatcher matcher(parameters, request);
    const sgbm_app::OpenClDisparityResult result = matcher.compute(left, right);

    assert(result.disparity.type() == CV_16S);
    assert(result.disparity.size() == left.size());
    assert(result.right_disparity.type() == CV_16S);
    assert(result.right_disparity.size() == left.size());
    require(result.backend == "prime-gif", "PRiME GIF result should report backend");
    require(result.filter_milliseconds >= 0.0, "PRiME GIF filter timing should be non-negative");

    int matching_pixels = 0;
    int valid_pixels = 0;
    for (int row = 10; row < height - 10; ++row) {
        for (int col = 24; col < width - 8; ++col) {
            const short value = result.disparity.at<short>(row, col);
            if (value > 0) {
                ++valid_pixels;
            }
            if (std::abs(static_cast<int>(value) - shift * 16) <= 16) {
                ++matching_pixels;
            }
        }
    }
    require(valid_pixels > 0, "PRiME GIF backend should produce valid pixels");
    require(matching_pixels > valid_pixels / 2,
            "PRiME GIF backend should recover the synthetic shift");
}

void testOpenClPrimeGifBackendDoesNotApplySgbmUniquenessWhenRuntimeIsAvailable() {
    const std::vector<sgbm_app::OpenClDeviceInfo> devices = sgbm_app::listOpenClDevices();
    if (devices.empty()) {
        return;
    }

    sgbm_app::SgbmParameters parameters;
    parameters.min_disparity = 0;
    parameters.num_disparities = 16;
    parameters.block_size = 5;
    parameters.uniqueness_ratio = 100;
    parameters.scale = 1.0;
    parameters.speckle_window_size = 0;
    parameters.speckle_range = 0;
    parameters.disp12_max_diff = -1;

    const cv::Mat left(32, 64, CV_8UC3, cv::Scalar(80, 120, 160));
    const cv::Mat right(32, 64, CV_8UC3, cv::Scalar(80, 120, 160));

    sgbm_app::OpenClDeviceRequest request;
    request.allow_cpu = true;
    request.backend = "prime-gif";
    request.prime.subsample_rate = 4;
    request.prime.postprocess = "none";
    request.prime.output_side = "left_only";
    request.prime.subpixel = false;
    sgbm_app::OpenClSgbmMatcher matcher(parameters, request);
    const sgbm_app::OpenClDisparityResult result = matcher.compute(left, right);

    int valid_pixels = 0;
    for (int row = 8; row < left.rows - 8; ++row) {
        for (int col = 24; col < left.cols - 8; ++col) {
            if (result.disparity.at<short>(row, col) > 0) {
                ++valid_pixels;
            }
        }
    }
    require(valid_pixels > 0, "PRiME GIF WTA should not be cleared by SGBM uniqueness");
}

}  // namespace

int main() {
    testOptionsDefaultsAndValidation();
    testParseArgsRejectsInvalidInteger();
    testParseArgsEnablesPointCloudOutput();
    testParseArgsPointCloudFilteringAndWlsOptions();
    testParseArgsReadsConfigFile();
    testParseArgsCommandLineOverridesConfigFile();
    testParseArgsConfigRejectsUnknownField();
    testParseArgsRejectsMissingConfigFile();
    testParseArgsConfigRejectsInvalidType();
    testParseArgsRejectsDuplicateConfigOption();
    testParseArgsRejectsEmptyConfigOption();
    testImageNameParsing();
    testDiscoverStereoPairsDetectsMissingRight();
    testDiscoverStereoPairsSupportsSingleSampleDirectory();
    testDiscoverStereoPairsSupportsSamplesRootDirectory();
    testDiscoverStereoPairsDetectsMissingSampleRight();
    testLoadCamchainFixture();
    testDisparityVisualization();
    testDepthMapMillimetersConvertsValidDisparity();
    testValidateSgbmImageGeometryRejectsTooWideDisparitySearch();
    testBatchProcessorRejectsTooWideDisparityBeforeWritingOutput();
    testBatchProcessorRequiresCamchainForPointClouds();
    testPointCloudPlyWriterFiltersInvalidDisparityAndWritesGrayscaleColor();
    testPointCloudPlyWriterFiltersDepthMarginsAndSmallComponents();
    testV4l2ViewerDefaults();
    testV4l2ViewerParsesCamchainPath();
    testV4l2ViewerPipelineUsesMjpegCaps();
    testV4l2ViewerRejectsInvalidDimensions();
    testV4l2RectifierRejectsMismatchedCombinedFrameSize();
    testV4l2RectifierReturnsCombinedRectifiedFrame();
    testV4l2RectifierReturnsSeparateRectifiedFrames();
    testV4l2SgbmViewerDefaultsCamchain();
    testV4l2SgbmViewerParsesCaptureAndSgbmOptions();
    testV4l2SgbmViewerRejectsEmptySaveDir();
    testV4l2SgbmViewerRejectsInvalidWlsParameters();
    testV4l2SgbmViewerParsesConfigFile();
    testV4l2SgbmViewerCommandLineOverridesConfigFile();
    testV4l2SgbmViewerConfigRejectsUnknownField();
    testV4l2SgbmViewerRejectsMissingConfigFile();
    testV4l2SgbmViewerConfigRejectsInvalidType();
    testV4l2SgbmViewerRejectsDuplicateConfigOption();
    testV4l2SgbmViewerHelpDoesNotReadConfigFile();
    testRealtimeSgbmProcessorProducesColorDisparity();
#ifdef SGBM_APP_HAS_XIMGPROC
    testRealtimeSgbmProcessorProducesColorDisparityWithWls();
#endif
    testRealtimeSgbmProcessorRejectsTooWideDisparitySearch();
    testOpenClOptionsDefaultsAndValidation();
    testOpenClOptionsReadsConfigFileAndCommandLineOverridesIt();
    testOpenClOptionsConfigRejectsUnknownOpenClField();
    testOpenClDeviceSelectionRequiresGpuUnlessCpuFallbackIsExplicit();
    testOpenClMatcherProducesCv16sDisparityWhenRuntimeIsAvailable();
    testOpenClParallelBackendMatchesNaiveBackendWhenRuntimeIsAvailable();
    testOpenClCensusBackendRecoversSyntheticShiftWhenRuntimeIsAvailable();
    testOpenClSgm2BackendRecoversSyntheticShiftWhenRuntimeIsAvailable();
    testOpenClPyramidRoiBackendRecoversSyntheticShiftWhenRuntimeIsAvailable();
    testOpenClTileBackendMatchesParallelBackendWhenRuntimeIsAvailable();
    testOpenClPyramidRoiFallbackBackendRecoversSyntheticShiftWhenRuntimeIsAvailable();
    testOpenClPrimeGifBackendRecoversSyntheticShiftWhenRuntimeIsAvailable();
    testOpenClPrimeGifBackendDoesNotApplySgbmUniquenessWhenRuntimeIsAvailable();
    return 0;
}
