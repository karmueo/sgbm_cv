/**
 * @file point_cloud.cpp
 * @brief 由视差图生成 PLY 点云的实现。
 */

#include "sgbm_app/stereo_sgbm_3way/point_cloud.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace sgbm_app {

namespace {

struct PointCloudVertex {
    cv::Vec3f point;
    uchar gray = 0;
};

cv::Mat scaleReprojectionMatrix(const cv::Mat& reprojection, double scale) {
    cv::Mat scaled;
    reprojection.convertTo(scaled, CV_64F);
    scaled.at<double>(0, 3) *= scale;
    scaled.at<double>(1, 3) *= scale;
    scaled.at<double>(2, 3) *= scale;
    scaled.at<double>(3, 3) *= scale;
    return scaled;
}

bool isFinitePoint(const cv::Vec3f& point) {
    return std::isfinite(point[0]) && std::isfinite(point[1]) && std::isfinite(point[2]);
}

void validatePointCloudFilterOptions(const PointCloudFilterOptions& options) {
    if (!std::isfinite(options.min_depth) || options.min_depth < 0.0) {
        throw std::runtime_error("point cloud min depth must be >= 0");
    }
    if (!std::isfinite(options.max_depth) || options.max_depth <= 0.0) {
        throw std::runtime_error("point cloud max depth must be > 0");
    }
    if (options.min_depth > options.max_depth) {
        throw std::runtime_error("point cloud min depth must be <= max depth");
    }
    if (options.edge_margin < 0) {
        throw std::runtime_error("point cloud edge margin must be >= 0");
    }
    if (options.min_component_area < 0) {
        throw std::runtime_error("point cloud min component area must be >= 0");
    }
}

}  // namespace

fs::path pointCloudOutputPathForIndex(const std::string& output_dir, const std::string& index) {
    return fs::path(output_dir) / ("point_cloud_" + index + ".ply");
}

cv::Mat reprojectionMatrixForCalibration(const StereoCalibration& calibration, double scale) {
    validateInputSizeMatchesCamchain(calibration.cam0.resolution, calibration);

    const cv::Mat camera_matrix_left = cameraMatrixFromIntrinsics(calibration.cam0.intrinsics);
    const cv::Mat camera_matrix_right = cameraMatrixFromIntrinsics(calibration.cam1.intrinsics);
    const cv::Mat dist_left = distortionFromCoeffs(calibration.cam0.distortion_coeffs);
    const cv::Mat dist_right = distortionFromCoeffs(calibration.cam1.distortion_coeffs);

    cv::Mat rect_left;
    cv::Mat rect_right;
    cv::Mat proj_left;
    cv::Mat proj_right;
    cv::Mat reprojection;
    cv::stereoRectify(camera_matrix_left, dist_left,
                      camera_matrix_right, dist_right,
                      calibration.cam0.resolution,
                      calibration.rotation_cam1_cam0,
                      calibration.translation_cam1_cam0,
                      rect_left, rect_right,
                      proj_left, proj_right,
                      reprojection,
                      cv::CALIB_ZERO_DISPARITY,
                      -1.0,
                      calibration.cam0.resolution);

    return scaleReprojectionMatrix(reprojection, scale);
}

void writePointCloudPly(const std::string& path,
                        const cv::Mat& disparity,
                        const cv::Mat& left_gray,
                        const cv::Mat& reprojection,
                        int min_disparity,
                        const PointCloudFilterOptions& filter_options) {
    if (disparity.type() != CV_16S) {
        throw std::runtime_error("point cloud disparity must be CV_16S");
    }
    if (left_gray.type() != CV_8UC1) {
        throw std::runtime_error("point cloud left image must be CV_8UC1");
    }
    if (disparity.size() != left_gray.size()) {
        throw std::runtime_error("point cloud disparity and left image sizes must match");
    }
    if (reprojection.size() != cv::Size(4, 4)) {
        throw std::runtime_error("point cloud reprojection matrix must be 4x4");
    }
    validatePointCloudFilterOptions(filter_options);

    cv::Mat disparity_float;
    disparity.convertTo(disparity_float, CV_32F, 1.0 / 16.0);

    cv::Mat points;
    cv::reprojectImageTo3D(disparity_float, points, reprojection, false, CV_32F);

    const float invalid_threshold = static_cast<float>(min_disparity);
    cv::Mat valid_mask(disparity.size(), CV_8UC1, cv::Scalar(0));
    const int margin = filter_options.edge_margin;
    const int first_row = std::min(margin, disparity_float.rows);
    const int last_row = std::max(first_row, disparity_float.rows - margin);
    const int first_col = std::min(margin, disparity_float.cols);
    const int last_col = std::max(first_col, disparity_float.cols - margin);

    for (int row = first_row; row < last_row; ++row) {
        const float* disparity_row = disparity_float.ptr<float>(row);
        const cv::Vec3f* point_row = points.ptr<cv::Vec3f>(row);
        uchar* mask_row = valid_mask.ptr<uchar>(row);
        for (int col = first_col; col < last_col; ++col) {
            if (disparity_row[col] <= invalid_threshold || !isFinitePoint(point_row[col])) {
                continue;
            }
            const float z = point_row[col][2];
            if (z <= 0.0F ||
                z < static_cast<float>(filter_options.min_depth) ||
                z > static_cast<float>(filter_options.max_depth)) {
                continue;
            }
            mask_row[col] = 255;
        }
    }

    if (filter_options.min_component_area > 1 && cv::countNonZero(valid_mask) > 0) {
        cv::Mat labels;
        cv::Mat stats;
        cv::Mat centroids;
        const int component_count =
            cv::connectedComponentsWithStats(valid_mask, labels, stats, centroids, 8, CV_32S);
        for (int row = 0; row < valid_mask.rows; ++row) {
            const int* label_row = labels.ptr<int>(row);
            uchar* mask_row = valid_mask.ptr<uchar>(row);
            for (int col = 0; col < valid_mask.cols; ++col) {
                if (mask_row[col] == 0) {
                    continue;
                }
                const int label = label_row[col];
                if (label <= 0 || label >= component_count ||
                    stats.at<int>(label, cv::CC_STAT_AREA) < filter_options.min_component_area) {
                    mask_row[col] = 0;
                }
            }
        }
    }

    std::vector<PointCloudVertex> vertices;
    vertices.reserve(static_cast<size_t>(disparity.rows) * static_cast<size_t>(disparity.cols));
    for (int row = 0; row < disparity_float.rows; ++row) {
        const uchar* gray_row = left_gray.ptr<uchar>(row);
        const cv::Vec3f* point_row = points.ptr<cv::Vec3f>(row);
        const uchar* mask_row = valid_mask.ptr<uchar>(row);
        for (int col = 0; col < disparity_float.cols; ++col) {
            if (mask_row[col] == 0) {
                continue;
            }
            vertices.push_back({point_row[col], gray_row[col]});
        }
    }

    if (vertices.empty()) {
        throw std::runtime_error("point cloud contains no valid points");
    }

    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("failed to write point cloud: " + path);
    }

    output << "ply\n"
           << "format ascii 1.0\n"
           << "element vertex " << vertices.size() << "\n"
           << "property float x\n"
           << "property float y\n"
           << "property float z\n"
           << "property uchar red\n"
           << "property uchar green\n"
           << "property uchar blue\n"
           << "end_header\n"
           << std::fixed << std::setprecision(6);
    for (const PointCloudVertex& vertex : vertices) {
        const int gray = static_cast<int>(vertex.gray);
        output << vertex.point[0] << ' '
               << vertex.point[1] << ' '
               << vertex.point[2] << ' '
               << gray << ' ' << gray << ' ' << gray << '\n';
    }
    if (!output) {
        throw std::runtime_error("failed to write point cloud: " + path);
    }
}

}  // namespace sgbm_app
