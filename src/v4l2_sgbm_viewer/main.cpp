/**
 * @file v4l2_sgbm_viewer.cpp
 * @brief 实时 V4L2 StereoSGBM 查看器应用程序入口。
 */

#include "sgbm_app/common/camchain.hpp"
#include "sgbm_app/v4l2_sgbm_viewer/realtime_sgbm_processor.hpp"
#include "sgbm_app/v4l2_sgbm_viewer/v4l2_sgbm_viewer_options.hpp"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

namespace {

namespace fs = std::filesystem;

/**
 * @brief 调整显示窗口尺寸，使其适配屏幕。
 * @param window_name OpenCV 窗口名。
 * @param width 显示宽度。
 * @param height 显示高度。
 */
void resizeWindowToFit(const std::string& window_name, int width, int height) {
    constexpr int max_width = 1920;
    constexpr int max_height = 1080;

    const double scale =
        std::min(1.0, std::min(static_cast<double>(max_width) / width,
                               static_cast<double>(max_height) / height));
    cv::resizeWindow(window_name, static_cast<int>(width * scale),
                     static_cast<int>(height * scale));
}

/**
 * @brief 构建按键保存的图像路径。
 * @param output_dir 输出目录。
 * @param prefix 文件名前缀。
 * @param index 保存序号。
 * @return 图像输出路径。
 */
fs::path savedImagePath(const fs::path& output_dir,
                        const std::string& prefix,
                        std::size_t index) {
    std::ostringstream name;
    name << prefix << "_" << std::setw(6) << std::setfill('0') << index << ".png";
    return output_dir / name.str();
}

/**
 * @brief 写入一张图像，失败时抛出异常。
 * @param path 输出路径。
 * @param image 待写入图像。
 */
void writeImageOrThrow(const fs::path& path, const cv::Mat& image) {
    if (!cv::imwrite(path.string(), image)) {
        throw std::runtime_error("failed to write image: " + path.string());
    }
}

/**
 * @brief 保存当前实时处理结果。
 * @param output_dir 输出目录。
 * @param index 保存序号。
 * @param result 当前处理结果。
 */
void saveCurrentResult(const fs::path& output_dir,
                       std::size_t index,
                       const sgbm_app::RealtimeSgbmResult& result) {
    const fs::path left_path = savedImagePath(output_dir, "left", index);
    const fs::path right_path = savedImagePath(output_dir, "right", index);
    const fs::path disparity_path = savedImagePath(output_dir, "disparity", index);
    const fs::path depth_path = savedImagePath(output_dir, "depth", index);

    writeImageOrThrow(left_path, result.raw_left);
    writeImageOrThrow(right_path, result.raw_right);
    writeImageOrThrow(disparity_path, result.visualization);
    writeImageOrThrow(depth_path, result.depth_millimeters);

    std::cout << "Saved frame " << std::setw(6) << std::setfill('0') << index
              << ":\n"
              << "  " << left_path << "\n"
              << "  " << right_path << "\n"
              << "  " << disparity_path << "\n"
              << "  " << depth_path << "\n";
}

}  // namespace

/**
 * @brief 实时 StereoSGBM 查看器程序入口。
 * @param argc 参数个数。
 * @param argv 参数数组。
 * @return 退出状态。
 */
int main(int argc, char** argv) {
    try {
        const sgbm_app::V4l2SgbmViewerOptions options =
            sgbm_app::parseV4l2SgbmViewerArgs(argc, argv);

        if (options.show_help) {
            sgbm_app::printV4l2SgbmViewerUsage(argv[0], std::cout);
            return 0;
        }

        const sgbm_app::StereoCalibration calibration =
            sgbm_app::loadCamchain(options.capture.camchain_path);
        sgbm_app::V4l2StereoRectifier rectifier(calibration);
        rectifier.validateCombinedFrameSize(cv::Size(options.capture.width, options.capture.height));

        const std::string pipeline = sgbm_app::buildV4l2MjpegPipeline(options.capture);
        cv::VideoCapture capture(pipeline, cv::CAP_GSTREAMER);
        if (!capture.isOpened()) {
            throw std::runtime_error("failed to open camera with pipeline: " + pipeline);
        }

        const sgbm_app::RealtimeStereoSgbmProcessor processor(rectifier, options.sgbm);
        const fs::path save_dir(options.save_dir);
        if (!options.save_dir.empty()) {
            fs::create_directories(save_dir);
            if (!fs::is_directory(save_dir)) {
                throw std::runtime_error("save path exists and is not a directory: " +
                                         save_dir.string());
            }
        }

        cv::namedWindow(options.capture.window_name, cv::WINDOW_NORMAL);
        const int display_width =
            std::max(1, cvRound(static_cast<double>(calibration.cam0.resolution.width) *
                                options.sgbm.scale));
        const int display_height =
            std::max(1, cvRound(static_cast<double>(calibration.cam0.resolution.height) *
                                options.sgbm.scale));
        resizeWindowToFit(options.capture.window_name, display_width, display_height);

        std::cout << "Opened " << options.capture.device << " as MJPEG "
                  << options.capture.width << "x" << options.capture.height << "@"
                  << options.capture.fps << "fps\n"
                  << "Camchain:    " << options.capture.camchain_path << "\n"
                  << "Rectification: enabled\n"
                  << "Display:     realtime color disparity\n"
                  << "Save dir:    "
                  << (options.save_dir.empty() ? "disabled" : save_dir.string()) << "\n"
                  << "SGBM params: mode=" << options.sgbm.mode
                  << ", minDisparity=" << options.sgbm.min_disparity
                  << ", numDisparities=" << options.sgbm.num_disparities
                  << ", blockSize=" << options.sgbm.block_size
                  << ", scale=" << options.sgbm.scale
                  << ", medianBlur=" << options.sgbm.median_blur
                  << ", wlsFilter=" << (options.sgbm.wls_filter ? "enabled" : "disabled")
                  << ", wlsLambda=" << options.sgbm.wls_lambda
                  << ", wlsSigmaColor=" << options.sgbm.wls_sigma_color << "\n"
                  << "Press s to save the current frame; q or Esc to quit.\n";

        cv::Mat frame;
        std::size_t save_index = 1;
        while (true) {
            if (!capture.read(frame) || frame.empty()) {
                throw std::runtime_error("failed to read frame from camera");
            }

            const sgbm_app::RealtimeSgbmResult result = processor.process(frame);
            cv::imshow(options.capture.window_name, result.visualization);
            const int key = cv::waitKey(1) & 0xff;
            if (key == 'q' || key == 27) {
                break;
            }
            if (key == 's') {
                if (options.save_dir.empty()) {
                    std::cout << "Save disabled. Start with --save-dir PATH to enable it.\n";
                } else {
                    saveCurrentResult(save_dir, save_index, result);
                    ++save_index;
                }
            }
        }

        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n\n";
        sgbm_app::printV4l2SgbmViewerUsage(argv[0], std::cerr);
        return 1;
    }
}
