#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace sgbm_app {

struct CameraCalibration {
    std::string camera_model;
    std::string distortion_model;
    std::vector<double> intrinsics;
    std::vector<double> distortion_coeffs;
    cv::Size resolution;
};

struct StereoCalibration {
    CameraCalibration cam0;
    CameraCalibration cam1;
    cv::Mat rotation_cam1_cam0;
    cv::Mat translation_cam1_cam0;
};

std::string trim(const std::string& text);
bool startsWith(const std::string& text, const std::string& prefix);
std::string valueAfterColon(const std::string& line, const std::string& field);
std::vector<double> parseNumberList(const std::string& text, const std::string& field);
cv::Size parseResolution(const std::string& text, const std::string& field);
cv::Mat cameraMatrixFromIntrinsics(const std::vector<double>& intrinsics);
cv::Mat distortionFromCoeffs(const std::vector<double>& coeffs);
void validateCameraCalibration(const CameraCalibration& camera, const std::string& name);
StereoCalibration loadCamchain(const std::string& path);
std::string sizeText(const cv::Size& size);
void validateInputSizeMatchesCamchain(const cv::Size& image_size, const StereoCalibration& calibration);

}  // namespace sgbm_app
