/**
 * @file v4l2_mjpeg_viewer.cpp
 * @brief MJPEG V4L2 查看器应用程序入口。
 */

#include "sgbm_app/common/camchain.hpp"
#include "sgbm_app/v4l2_common/v4l2_stereo_rectifier.hpp"
#include "sgbm_app/v4l2_common/v4l2_viewer_options.hpp"

#include <algorithm>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>

#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>

namespace {

/**
 * @brief 调整显示窗口尺寸，使其适配屏幕。
 * @param window_name OpenCV 窗口名。
 * @param width 图像宽度。
 * @param height 图像高度。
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
 * @brief MJPEG 查看器程序入口。
 * @param argc 参数个数。
 * @param argv 参数数组。
 * @return 退出状态。
 */
int main(int argc, char** argv) {
    try {
        const sgbm_app::V4l2ViewerOptions options =
            sgbm_app::parseV4l2ViewerArgs(argc, argv);

        if (options.show_help) {
            sgbm_app::printV4l2ViewerUsage(argv[0], std::cout);
            return 0;
        }

        const std::string pipeline = sgbm_app::buildV4l2MjpegPipeline(options);
        cv::VideoCapture capture(pipeline, cv::CAP_GSTREAMER);
        if (!capture.isOpened()) {
            throw std::runtime_error("failed to open camera with pipeline: " + pipeline);
        }

        std::optional<sgbm_app::V4l2StereoRectifier> rectifier;
        if (!options.camchain_path.empty()) {
            rectifier.emplace(sgbm_app::loadCamchain(options.camchain_path));
            rectifier->validateCombinedFrameSize(cv::Size(options.width, options.height));
        }

        cv::namedWindow(options.window_name, cv::WINDOW_NORMAL);
        resizeWindowToFit(options.window_name, options.width, options.height);

        std::cout << "Opened " << options.device << " as MJPEG " << options.width << "x"
                  << options.height << "@" << options.fps << "fps\n"
                  << "Rectification: " << (rectifier.has_value() ? "enabled" : "disabled")
                  << "\n"
                  << "Press q or Esc in the video window to quit.\n";
        if (!options.camchain_path.empty()) {
            std::cout << "Camchain: " << options.camchain_path << "\n";
        }

        cv::Mat frame;
        while (true) {
            if (!capture.read(frame) || frame.empty()) {
                throw std::runtime_error("failed to read frame from camera");
            }

            const cv::Mat display_frame =
                rectifier.has_value() ? rectifier->rectifyCombinedFrame(frame) : frame;
            cv::imshow(options.window_name, display_frame);
            const int key = cv::waitKey(1) & 0xff;
            if (key == 'q' || key == 27) {
                break;
            }
        }

        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n\n";
        sgbm_app::printV4l2ViewerUsage(argv[0], std::cerr);
        return 1;
    }
}
