/**
 * @file camchain.hpp
 * @brief 解析和校验双目相机标定文件的工具。
 */

#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace sgbm_app {

/**
 * @brief 双目相机对中单个相机的标定数据。
 */
struct CameraCalibration {
    /** @brief 相机模型名称。 */
    std::string camera_model;
    /** @brief 畸变模型名称。 */
    std::string distortion_model;
    /** @brief 内参列表，顺序为 fx、fy、cx、cy。 */
    std::vector<double> intrinsics;
    /** @brief 畸变系数列表。 */
    std::vector<double> distortion_coeffs;
    /** @brief 图像分辨率。 */
    cv::Size resolution;
};

/**
 * @brief 双目相机对的标定数据。
 */
struct StereoCalibration {
    /** @brief 左相机标定数据。 */
    CameraCalibration cam0;
    /** @brief 右相机标定数据。 */
    CameraCalibration cam1;
    /** @brief 从右相机到左相机的旋转矩阵。 */
    cv::Mat rotation_cam1_cam0;
    /** @brief 从右相机到左相机的平移向量。 */
    cv::Mat translation_cam1_cam0;
};

/**
 * @brief 去除字符串两端的 ASCII 空白字符。
 * @param text 输入字符串。
 * @return 去除首尾空白后的字符串。
 */
std::string trim(const std::string& text);
/**
 * @brief 判断字符串是否以前缀开头。
 * @param text 输入字符串。
 * @param prefix 前缀。
 * @return 如果以该前缀开头则返回 true。
 */
bool startsWith(const std::string& text, const std::string& prefix);
/**
 * @brief 提取并修剪 YAML 风格字段名后面的值。
 * @param line 输入行。
 * @param field 字段名。
 * @return 修剪后的字段值。
 */
std::string valueAfterColon(const std::string& line, const std::string& field);
/**
 * @brief 解析方括号包裹的逗号分隔数值列表。
 * @param text 输入文本。
 * @param field 用于错误信息的字段名。
 * @return 解析得到的浮点数列表。
 */
std::vector<double> parseNumberList(const std::string& text, const std::string& field);
/**
 * @brief 将两个数值的分辨率列表解析为 OpenCV 尺寸。
 * @param text 输入文本。
 * @param field 用于错误信息的字段名。
 * @return 解析得到的图像尺寸。
 */
cv::Size parseResolution(const std::string& text, const std::string& field);
/**
 * @brief 根据 Kalibr 内参构建 3x3 相机矩阵。
 * @param intrinsics 按 fx、fy、cx、cy 顺序排列的内参。
 * @return 相机矩阵。
 */
cv::Mat cameraMatrixFromIntrinsics(const std::vector<double>& intrinsics);
/**
 * @brief 根据 Kalibr 系数构建径向-切向畸变向量。
 * @param coeffs 畸变系数。
 * @return 畸变矩阵。
 */
cv::Mat distortionFromCoeffs(const std::vector<double>& coeffs);
/**
 * @brief 校验相机标定是否包含必要字段。
 * @param camera 待校验的相机标定。
 * @param name 用于错误信息的相机名称。
 */
void validateCameraCalibration(const CameraCalibration& camera, const std::string& name);
/**
 * @brief 读取双目 camchain YAML 文件。
 * @param path camchain 文件路径。
 * @return 解析后的双目标定数据。
 */
StereoCalibration loadCamchain(const std::string& path);
/**
 * @brief 将尺寸格式化为 WIDTHxHEIGHT。
 * @param size 待格式化尺寸。
 * @return 格式化后的尺寸文本。
 */
std::string sizeText(const cv::Size& size);
/**
 * @brief 检查输入图像尺寸是否与 camchain 分辨率一致。
 * @param image_size 实际图像尺寸。
 * @param calibration 已加载的双目标定数据。
 */
void validateInputSizeMatchesCamchain(const cv::Size& image_size, const StereoCalibration& calibration);

}  // namespace sgbm_app
