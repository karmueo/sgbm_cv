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

#include "sgbm_app/camchain.hpp"
#include "sgbm_app/options.hpp"
#include "sgbm_app/pipeline.hpp"
#include "sgbm_app/processing.hpp"
#include "sgbm_app/realtime_sgbm_processor.hpp"
#include "sgbm_app/stereo_io.hpp"
#include "sgbm_app/v4l2_stereo_rectifier.hpp"
#include "sgbm_app/v4l2_viewer_options.hpp"
#include "sgbm_app/v4l2_sgbm_viewer_options.hpp"

namespace {

void expectThrowsWith(const std::string& expected, const std::function<void()>& action) {
    try {
        action();
    } catch (const std::exception& error) {
        assert(std::string(error.what()).find(expected) != std::string::npos);
        return;
    }
    assert(false && "expected exception was not thrown");
}

std::filesystem::path makeTempDir(const std::string& name) {
    const auto path = std::filesystem::temp_directory_path() / name;
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
    return path;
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
    sgbm_app::validateOptions(options);

    options.scale = 0.0;
    expectThrowsWith("--scale must be > 0 and <= 1.0", [&] {
        sgbm_app::validateOptions(options);
    });
}

void testParseArgsRejectsInvalidInteger() {
    const char* argv[] = {"stereo_sgbm_3way", "--num-disparities", "abc"};
    expectThrowsWith("invalid integer for --num-disparities", [&] {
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
    assert(cv::imwrite((root / "left.png").string(), left));
    assert(cv::imwrite((root / "right.png").string(), right));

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
        "--block-size", "7", "--scale", "0.5", "--median-blur", "3"};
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

    assert(result.visualization.type() == CV_8UC3);
    assert(result.visualization.size() == cv::Size(width, height));
    assert(result.compute_milliseconds >= 0.0);
}

void testRealtimeSgbmProcessorRejectsTooWideDisparitySearch() {
    const sgbm_app::V4l2StereoRectifier rectifier(makeRealtimeStereoCalibration());
    sgbm_app::SgbmParameters parameters;
    parameters.num_disparities = 64;
    parameters.scale = 0.5;

    expectThrowsWith("realtime stereo frame image size 48x16 is too narrow", [&] {
        (void)sgbm_app::RealtimeStereoSgbmProcessor(rectifier, parameters);
    });
}

}  // namespace

int main() {
    testOptionsDefaultsAndValidation();
    testParseArgsRejectsInvalidInteger();
    testImageNameParsing();
    testDiscoverStereoPairsDetectsMissingRight();
    testDiscoverStereoPairsSupportsSingleSampleDirectory();
    testDiscoverStereoPairsSupportsSamplesRootDirectory();
    testDiscoverStereoPairsDetectsMissingSampleRight();
    testLoadCamchainFixture();
    testDisparityVisualization();
    testValidateSgbmImageGeometryRejectsTooWideDisparitySearch();
    testBatchProcessorRejectsTooWideDisparityBeforeWritingOutput();
    testV4l2ViewerDefaults();
    testV4l2ViewerParsesCamchainPath();
    testV4l2ViewerPipelineUsesMjpegCaps();
    testV4l2ViewerRejectsInvalidDimensions();
    testV4l2RectifierRejectsMismatchedCombinedFrameSize();
    testV4l2RectifierReturnsCombinedRectifiedFrame();
    testV4l2RectifierReturnsSeparateRectifiedFrames();
    testV4l2SgbmViewerDefaultsCamchain();
    testV4l2SgbmViewerParsesCaptureAndSgbmOptions();
    testRealtimeSgbmProcessorProducesColorDisparity();
    testRealtimeSgbmProcessorRejectsTooWideDisparitySearch();
    return 0;
}
