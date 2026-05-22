#include <cassert>
#include <filesystem>
#include <functional>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "sgbm_app/camchain.hpp"
#include "sgbm_app/options.hpp"
#include "sgbm_app/processing.hpp"
#include "sgbm_app/stereo_io.hpp"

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

void testLoadCamchainFixture() {
    const sgbm_app::StereoCalibration calibration =
        sgbm_app::loadCamchain("stereo-camchain.yaml");

    assert(calibration.cam0.camera_model == "pinhole");
    assert(calibration.cam1.distortion_model == "radtan");
    assert(calibration.cam0.intrinsics.size() == 4);
    assert(calibration.cam0.resolution == cv::Size(1920, 1080));

    expectThrowsWith("camchain camera resolutions must match", [] {
        (void)sgbm_app::loadCamchain("tests/fixtures/mismatched-camchain.yaml");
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

}  // namespace

int main() {
    testOptionsDefaultsAndValidation();
    testParseArgsRejectsInvalidInteger();
    testImageNameParsing();
    testDiscoverStereoPairsDetectsMissingRight();
    testLoadCamchainFixture();
    testDisparityVisualization();
    return 0;
}
