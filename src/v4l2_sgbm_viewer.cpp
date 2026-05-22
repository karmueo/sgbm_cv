/**
 * @file v4l2_sgbm_viewer.cpp
 * @brief 实时 V4L2 StereoSGBM 查看器应用程序入口。
 */

#include "sgbm_app/camchain.hpp"
#include "sgbm_app/realtime_sgbm_processor.hpp"
#include "sgbm_app/v4l2_sgbm_viewer_options.hpp"

#include <algorithm>
#include <exception>
#include <iostream>
#include <stdexcept>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>

namespace {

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
                  << "SGBM params: mode=" << options.sgbm.mode
                  << ", minDisparity=" << options.sgbm.min_disparity
                  << ", numDisparities=" << options.sgbm.num_disparities
                  << ", blockSize=" << options.sgbm.block_size
                  << ", scale=" << options.sgbm.scale
                  << ", medianBlur=" << options.sgbm.median_blur << "\n"
                  << "Press q or Esc in the video window to quit.\n";

        cv::Mat frame;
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
        }

        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n\n";
        sgbm_app::printV4l2SgbmViewerUsage(argv[0], std::cerr);
        return 1;
    }
}
