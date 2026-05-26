/**
 * @file camchain.cpp
 * @brief 双目标定文件的解析与校验辅助实现。
 */

#include "sgbm_app/common/camchain.hpp"

#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace sgbm_app {

std::string trim(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return "";
    }
    const auto last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

bool startsWith(const std::string& text, const std::string& prefix) {
    return text.rfind(prefix, 0) == 0;
}

std::string valueAfterColon(const std::string& line, const std::string& field) {
    const std::string prefix = field + ":";
    if (!startsWith(line, prefix)) {
        throw std::runtime_error("expected camchain field: " + field);
    }
    return trim(line.substr(prefix.size()));
}

std::vector<double> parseNumberList(const std::string& text, const std::string& field) {
    const auto open = text.find('[');
    const auto close = text.find(']', open == std::string::npos ? 0 : open);
    if (open == std::string::npos || close == std::string::npos || close <= open) {
        throw std::runtime_error("invalid camchain numeric list for " + field);
    }

    std::vector<double> values;
    std::stringstream stream(text.substr(open + 1, close - open - 1));
    std::string item;
    while (std::getline(stream, item, ',')) {
        item = trim(item);
        if (item.empty()) {
            throw std::runtime_error("empty value in camchain numeric list for " + field);
        }
        try {
            size_t parsed = 0;
            const double value = std::stod(item, &parsed);
            if (parsed != item.size() || !std::isfinite(value)) {
                throw std::runtime_error("");
            }
            values.push_back(value);
        } catch (const std::exception&) {
            throw std::runtime_error("invalid numeric value in camchain field " + field);
        }
    }
    return values;
}

cv::Size parseResolution(const std::string& text, const std::string& field) {
    const std::vector<double> values = parseNumberList(text, field);
    if (values.size() != 2) {
        throw std::runtime_error("camchain " + field + " must contain 2 values");
    }
    const int width = cvRound(values[0]);
    const int height = cvRound(values[1]);
    if (std::abs(values[0] - width) > 1e-9 || std::abs(values[1] - height) > 1e-9 ||
        width <= 0 || height <= 0) {
        throw std::runtime_error("camchain " + field + " must contain positive integer values");
    }
    return cv::Size(width, height);
}

cv::Mat cameraMatrixFromIntrinsics(const std::vector<double>& intrinsics) {
    return (cv::Mat_<double>(3, 3) << intrinsics[0], 0.0, intrinsics[2],
            0.0, intrinsics[1], intrinsics[3],
            0.0, 0.0, 1.0);
}

cv::Mat distortionFromCoeffs(const std::vector<double>& coeffs) {
    return (cv::Mat_<double>(1, 4) << coeffs[0], coeffs[1], coeffs[2], coeffs[3]);
}

void validateCameraCalibration(const CameraCalibration& camera, const std::string& name) {
    if (camera.camera_model != "pinhole") {
        throw std::runtime_error(name + " camera_model must be pinhole");
    }
    if (camera.distortion_model != "radtan") {
        throw std::runtime_error(name + " distortion_model must be radtan");
    }
    if (camera.intrinsics.size() != 4) {
        throw std::runtime_error(name + " intrinsics must contain 4 values");
    }
    if (camera.distortion_coeffs.size() != 4) {
        throw std::runtime_error(name + " distortion_coeffs must contain 4 values");
    }
    if (camera.resolution.width <= 0 || camera.resolution.height <= 0) {
        throw std::runtime_error(name + " resolution is missing or invalid");
    }
}

StereoCalibration loadCamchain(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("failed to read camchain: " + path);
    }

    StereoCalibration calibration;
    std::vector<std::vector<double>> transform_rows;
    int current_camera = -1;
    bool reading_transform = false;

    std::string raw_line;
    while (std::getline(input, raw_line)) {
        const auto comment = raw_line.find('#');
        if (comment != std::string::npos) {
            raw_line = raw_line.substr(0, comment);
        }
        const std::string line = trim(raw_line);
        if (line.empty()) {
            continue;
        }

        if (line == "cam0:") {
            current_camera = 0;
            reading_transform = false;
            continue;
        }
        if (line == "cam1:") {
            current_camera = 1;
            reading_transform = false;
            continue;
        }

        if (reading_transform) {
            if (startsWith(line, "-")) {
                transform_rows.push_back(parseNumberList(line.substr(1), "cam1.T_cn_cnm1"));
                continue;
            }
            reading_transform = false;
        }

        if (current_camera < 0) {
            continue;
        }

        CameraCalibration& camera = current_camera == 0 ? calibration.cam0 : calibration.cam1;
        if (startsWith(line, "camera_model:")) {
            camera.camera_model = valueAfterColon(line, "camera_model");
        } else if (startsWith(line, "distortion_model:")) {
            camera.distortion_model = valueAfterColon(line, "distortion_model");
        } else if (startsWith(line, "intrinsics:")) {
            camera.intrinsics = parseNumberList(valueAfterColon(line, "intrinsics"), "intrinsics");
        } else if (startsWith(line, "distortion_coeffs:")) {
            camera.distortion_coeffs =
                parseNumberList(valueAfterColon(line, "distortion_coeffs"), "distortion_coeffs");
        } else if (startsWith(line, "resolution:")) {
            camera.resolution = parseResolution(valueAfterColon(line, "resolution"), "resolution");
        } else if (current_camera == 1 && line == "T_cn_cnm1:") {
            transform_rows.clear();
            reading_transform = true;
        }
    }

    validateCameraCalibration(calibration.cam0, "cam0");
    validateCameraCalibration(calibration.cam1, "cam1");
    if (calibration.cam0.resolution != calibration.cam1.resolution) {
        throw std::runtime_error("camchain camera resolutions must match");
    }
    if (transform_rows.size() != 4) {
        throw std::runtime_error("cam1.T_cn_cnm1 must contain 4 rows");
    }
    for (const auto& row : transform_rows) {
        if (row.size() != 4) {
            throw std::runtime_error("each cam1.T_cn_cnm1 row must contain 4 values");
        }
    }

    calibration.rotation_cam1_cam0 = (cv::Mat_<double>(3, 3) <<
        transform_rows[0][0], transform_rows[0][1], transform_rows[0][2],
        transform_rows[1][0], transform_rows[1][1], transform_rows[1][2],
        transform_rows[2][0], transform_rows[2][1], transform_rows[2][2]);
    calibration.translation_cam1_cam0 = (cv::Mat_<double>(3, 1) <<
        transform_rows[0][3], transform_rows[1][3], transform_rows[2][3]);
    return calibration;
}

std::string sizeText(const cv::Size& size) {
    return std::to_string(size.width) + "x" + std::to_string(size.height);
}

void validateInputSizeMatchesCamchain(const cv::Size& image_size, const StereoCalibration& calibration) {
    if (image_size != calibration.cam0.resolution) {
        throw std::runtime_error("image size " + sizeText(image_size) +
                                 " does not match camchain resolution " +
                                 sizeText(calibration.cam0.resolution));
    }
}

}  // namespace sgbm_app
