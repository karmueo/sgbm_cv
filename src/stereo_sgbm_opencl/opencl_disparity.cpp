/**
 * @file opencl_disparity.cpp
 * @brief OpenCL SGBM-like matcher implementation.
 */

#include "sgbm_app/stereo_sgbm_opencl/opencl_disparity.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>

#ifdef SGBM_APP_HAS_OPENCL
#include <CL/cl.h>
#include <opencv2/imgproc.hpp>

constexpr cl_int kClPlatformNotFound = -1001;
#endif

namespace sgbm_app {
namespace {

std::string lowerText(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char value) {
        return static_cast<char>(std::tolower(value));
    });
    return text;
}

bool selectorMatches(const std::string& selector, int index, const std::string& name) {
    if (selector.empty()) {
        return true;
    }
    if (selector == std::to_string(index)) {
        return true;
    }
    return lowerText(name).find(lowerText(selector)) != std::string::npos;
}

bool isGpu(const OpenClDeviceInfo& device) {
    return lowerText(device.device_type).find("gpu") != std::string::npos;
}

bool isCpu(const OpenClDeviceInfo& device) {
    return lowerText(device.device_type).find("cpu") != std::string::npos;
}

size_t roundUp(size_t value, size_t multiple) {
    return ((value + multiple - 1) / multiple) * multiple;
}

cv::Mat jointWeightedMedianFilter(const cv::Mat& disparity,
                                  const cv::Mat& guide,
                                  int radius,
                                  int min_disparity) {
    if (disparity.type() != CV_16S ||
        (guide.type() != CV_8UC1 && guide.type() != CV_8UC3) ||
        disparity.size() != guide.size()) {
        throw std::runtime_error("PRiME joint_wmf postprocess expects matching CV_16S disparity and CV_8U guide images");
    }
    if (radius <= 0) {
        return disparity;
    }

    cv::Mat output(disparity.size(), CV_16S);
    const short invalid = static_cast<short>((min_disparity - 1) * 16);
    const double spatial_sigma = 9.0;
    const double color_sigma = 25.5;
    const double inv_spatial = 1.0 / (2.0 * spatial_sigma * spatial_sigma);
    const double inv_color = 1.0 / (2.0 * color_sigma * color_sigma);
    std::vector<std::pair<short, double>> weighted_values;
    weighted_values.reserve(static_cast<size_t>((2 * radius + 1) * (2 * radius + 1)));

    auto color_distance_sq = [&](int row_a, int col_a, int row_b, int col_b) {
        if (guide.channels() == 1) {
            const int diff = static_cast<int>(guide.at<uchar>(row_a, col_a)) -
                             static_cast<int>(guide.at<uchar>(row_b, col_b));
            return static_cast<double>(diff * diff);
        }
        const cv::Vec3b a = guide.at<cv::Vec3b>(row_a, col_a);
        const cv::Vec3b b = guide.at<cv::Vec3b>(row_b, col_b);
        double distance = 0.0;
        for (int channel = 0; channel < 3; ++channel) {
            const int diff = static_cast<int>(a[channel]) - static_cast<int>(b[channel]);
            distance += static_cast<double>(diff * diff);
        }
        return distance;
    };

    for (int row = 0; row < disparity.rows; ++row) {
        short* output_row = output.ptr<short>(row);
        for (int col = 0; col < disparity.cols; ++col) {
            weighted_values.clear();
            double total_weight = 0.0;
            for (int dy = -radius; dy <= radius; ++dy) {
                const int yy = std::clamp(row + dy, 0, disparity.rows - 1);
                const short* disparity_row = disparity.ptr<short>(yy);
                for (int dx = -radius; dx <= radius; ++dx) {
                    const int xx = std::clamp(col + dx, 0, disparity.cols - 1);
                    const short value = disparity_row[xx];
                    if (value <= invalid) {
                        continue;
                    }
                    const double spatial_distance = static_cast<double>(dx * dx + dy * dy);
                    const double color_distance = color_distance_sq(row, col, yy, xx);
                    const double weight =
                        std::exp(-(spatial_distance * inv_spatial +
                                   color_distance * inv_color));
                    weighted_values.push_back({value, weight});
                    total_weight += weight;
                }
            }
            if (weighted_values.empty()) {
                output_row[col] = disparity.at<short>(row, col);
                continue;
            }
            std::sort(weighted_values.begin(), weighted_values.end(),
                      [](const auto& left_value, const auto& right_value) {
                          return left_value.first < right_value.first;
                      });
            const double half_weight = total_weight * 0.5;
            double cumulative = 0.0;
            short median = weighted_values.back().first;
            for (const auto& [value, weight] : weighted_values) {
                cumulative += weight;
                if (cumulative >= half_weight) {
                    median = value;
                    break;
                }
            }
            output_row[col] = median;
        }
    }
    return output;
}

void validateBackendName(const std::string& backend) {
    if (backend != "sad-parallel" && backend != "sad-naive" &&
        backend != "census-parallel" && backend != "sad-sgm2" &&
        backend != "sad-pyramid-roi" && backend != "sad-tile" &&
        backend != "sad-pyramid-roi-fallback" && backend != "prime-gif") {
        throw std::runtime_error(
            "--opencl-backend must be one of: sad-parallel, sad-naive, census-parallel, "
            "sad-sgm2, sad-pyramid-roi, sad-tile, sad-pyramid-roi-fallback, prime-gif");
    }
}

void validatePrimeGifOptions(const PrimeGifOptions& options) {
    if (options.subsample_rate != 2 && options.subsample_rate != 4 &&
        options.subsample_rate != 8) {
        throw std::runtime_error("--prime-subsample-rate must be one of: 2, 4, 8");
    }
    if (options.output_side != "both" && options.output_side != "left_only") {
        throw std::runtime_error("--prime-output-side must be one of: both, left_only");
    }
    if (options.postprocess != "joint_wmf" && options.postprocess != "none") {
        throw std::runtime_error("--prime-postprocess must be one of: joint_wmf, none");
    }
    if (options.pp_radius < 0) {
        throw std::runtime_error("--prime-pp-radius must be >= 0");
    }
}

#ifdef SGBM_APP_HAS_OPENCL
void checkCl(cl_int status, const std::string& action) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(action + " failed with OpenCL error " +
                                 std::to_string(status));
    }
}

std::string clString(cl_platform_id platform, cl_platform_info field) {
    size_t size = 0;
    cl_int status = clGetPlatformInfo(platform, field, 0, nullptr, &size);
    checkCl(status, "clGetPlatformInfo");
    std::string text(size, '\0');
    status = clGetPlatformInfo(platform, field, text.size(), text.data(), nullptr);
    checkCl(status, "clGetPlatformInfo");
    if (!text.empty() && text.back() == '\0') {
        text.pop_back();
    }
    return text;
}

std::string clString(cl_device_id device, cl_device_info field) {
    size_t size = 0;
    cl_int status = clGetDeviceInfo(device, field, 0, nullptr, &size);
    checkCl(status, "clGetDeviceInfo");
    std::string text(size, '\0');
    status = clGetDeviceInfo(device, field, text.size(), text.data(), nullptr);
    checkCl(status, "clGetDeviceInfo");
    if (!text.empty() && text.back() == '\0') {
        text.pop_back();
    }
    return text;
}

std::string deviceTypeText(cl_device_type type) {
    if ((type & CL_DEVICE_TYPE_GPU) != 0) {
        return "GPU";
    }
    if ((type & CL_DEVICE_TYPE_CPU) != 0) {
        return "CPU";
    }
    if ((type & CL_DEVICE_TYPE_ACCELERATOR) != 0) {
        return "ACCELERATOR";
    }
    return "OTHER";
}

std::vector<cl_platform_id> platformIds() {
    cl_uint count = 0;
    cl_int status = clGetPlatformIDs(0, nullptr, &count);
    if (status == kClPlatformNotFound || count == 0) {
        return {};
    }
    checkCl(status, "clGetPlatformIDs");
    std::vector<cl_platform_id> platforms(count);
    status = clGetPlatformIDs(count, platforms.data(), nullptr);
    checkCl(status, "clGetPlatformIDs");
    return platforms;
}

std::vector<cl_device_id> deviceIds(cl_platform_id platform) {
    cl_uint count = 0;
    cl_int status = clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 0, nullptr, &count);
    if (status == CL_DEVICE_NOT_FOUND || count == 0) {
        return {};
    }
    checkCl(status, "clGetDeviceIDs");
    std::vector<cl_device_id> devices(count);
    status = clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, count, devices.data(), nullptr);
    checkCl(status, "clGetDeviceIDs");
    return devices;
}

cl_device_id resolveDeviceHandle(const OpenClDeviceInfo& selected) {
    const std::vector<cl_platform_id> platforms = platformIds();
    if (selected.platform_index < 0 ||
        selected.platform_index >= static_cast<int>(platforms.size())) {
        throw std::runtime_error("selected OpenCL platform index is no longer available");
    }
    const std::vector<cl_device_id> devices = deviceIds(platforms[selected.platform_index]);
    if (selected.device_index < 0 || selected.device_index >= static_cast<int>(devices.size())) {
        throw std::runtime_error("selected OpenCL device index is no longer available");
    }
    return devices[selected.device_index];
}

cl_platform_id resolvePlatformHandle(const OpenClDeviceInfo& selected) {
    const std::vector<cl_platform_id> platforms = platformIds();
    if (selected.platform_index < 0 ||
        selected.platform_index >= static_cast<int>(platforms.size())) {
        throw std::runtime_error("selected OpenCL platform index is no longer available");
    }
    return platforms[selected.platform_index];
}

const char* kSgbmLikeKernel = R"CLC(
__kernel void sgbm_like_match(__global const uchar* left,
                              __global const uchar* right,
                              __global short* disparity,
                              int width,
                              int height,
                              int min_disparity,
                              int num_disparities,
                              int block_size,
                              int uniqueness_ratio) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }

    const int radius = block_size / 2;
    const short invalid = (short)((min_disparity - 1) * 16);
    if (x < radius || x >= width - radius || y < radius || y >= height - radius) {
        disparity[y * width + x] = invalid;
        return;
    }

    int best_cost = 2147483647;
    int second_cost = 2147483647;
    int best_disparity = min_disparity - 1;
    for (int d = min_disparity; d < min_disparity + num_disparities; ++d) {
        const int xr = x - d;
        if (xr < radius || xr >= width - radius) {
            continue;
        }

        int cost = 0;
        for (int dy = -radius; dy <= radius; ++dy) {
            const int row = (y + dy) * width;
            for (int dx = -radius; dx <= radius; ++dx) {
                const int a = (int)left[row + x + dx];
                const int b = (int)right[row + xr + dx];
                cost += abs(a - b);
            }
        }

        if (cost < best_cost) {
            second_cost = best_cost;
            best_cost = cost;
            best_disparity = d;
        } else if (cost < second_cost) {
            second_cost = cost;
        }
    }

    if (best_disparity < min_disparity) {
        disparity[y * width + x] = invalid;
        return;
    }
    if (uniqueness_ratio > 0 &&
        second_cost <= best_cost + (best_cost * uniqueness_ratio) / 100) {
        disparity[y * width + x] = invalid;
        return;
    }
    disparity[y * width + x] = (short)(best_disparity * 16);
}

__kernel void compute_sad_cost_volume(__global const uchar* left,
                                      __global const uchar* right,
                                      __global uint* cost_volume,
                                      int width,
                                      int height,
                                      int min_disparity,
                                      int num_disparities,
                                      int block_size) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int disparity_index = get_global_id(2);
    if (x >= width || y >= height || disparity_index >= num_disparities) {
        return;
    }

    const int output_index = ((y * width + x) * num_disparities) + disparity_index;
    const int radius = block_size / 2;
    const int d = min_disparity + disparity_index;
    const int xr = x - d;
    if (x < radius || x >= width - radius || xr < radius || xr >= width - radius) {
        cost_volume[output_index] = 0xffffffffU;
        return;
    }

    uint cost = 0U;
    const int row = y * width;
    for (int dx = -radius; dx <= radius; ++dx) {
        const int a = (int)left[row + x + dx];
        const int b = (int)right[row + xr + dx];
        cost += (uint)abs(a - b);
    }
    cost_volume[output_index] = cost;
}

__kernel void compute_sad_tiled_cost_volume(__global const uchar* left,
                                            __global const uchar* right,
                                            __global uint* cost_volume,
                                            __local uchar* left_tile,
                                            __local uchar* right_tile,
                                            int width,
                                            int height,
                                            int min_disparity,
                                            int num_disparities,
                                            int block_size) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int disparity_index = get_global_id(2);
    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int local_width = get_local_size(0);
    const int local_height = get_local_size(1);
    const int radius = block_size / 2;
    const int tile_width = local_width + 2 * radius;
    const int tile_height = local_height + 2 * radius;
    const int tile_pixels = tile_width * tile_height;
    const int group_x = get_group_id(0) * local_width;
    const int group_y = get_group_id(1) * local_height;
    const int d = min_disparity + disparity_index;
    const int load_count = local_width * local_height;
    const int load_index = ly * local_width + lx;

    for (int index = load_index; index < tile_pixels; index += load_count) {
        const int tx = index % tile_width;
        const int ty = index / tile_width;
        const int left_x = group_x + tx - radius;
        const int sample_y = group_y + ty - radius;
        const int right_x = left_x - d;
        left_tile[index] =
            (left_x >= 0 && left_x < width && sample_y >= 0 && sample_y < height) ?
                left[sample_y * width + left_x] : (uchar)0;
        right_tile[index] =
            (right_x >= 0 && right_x < width && sample_y >= 0 && sample_y < height) ?
                right[sample_y * width + right_x] : (uchar)0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (x >= width || y >= height || disparity_index >= num_disparities) {
        return;
    }

    const int output_index = ((y * width + x) * num_disparities) + disparity_index;
    const int xr = x - d;
    if (x < radius || x >= width - radius || y < radius || y >= height - radius ||
        xr < radius || xr >= width - radius) {
        cost_volume[output_index] = 0xffffffffU;
        return;
    }

    uint cost = 0U;
    for (int dy = 0; dy < block_size; ++dy) {
        const int tile_row = (ly + dy) * tile_width;
        for (int dx = 0; dx < block_size; ++dx) {
            const int tile_index = tile_row + lx + dx;
            cost += (uint)abs((int)left_tile[tile_index] - (int)right_tile[tile_index]);
        }
    }
    cost_volume[output_index] = cost;
}

__kernel void select_best_disparity(__global const uint* cost_volume,
                                    __global short* disparity,
                                    int width,
                                    int height,
                                    int min_disparity,
                                    int num_disparities,
                                    int uniqueness_ratio) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }

    const short invalid = (short)((min_disparity - 1) * 16);
    const int base = (y * width + x) * num_disparities;
    uint best_cost = 0xffffffffU;
    uint second_cost = 0xffffffffU;
    int best_disparity = min_disparity - 1;
    for (int i = 0; i < num_disparities; ++i) {
        const uint cost = cost_volume[base + i];
        if (cost < best_cost) {
            second_cost = best_cost;
            best_cost = cost;
            best_disparity = min_disparity + i;
        } else if (cost < second_cost) {
            second_cost = cost;
        }
    }

    if (best_disparity < min_disparity || best_cost == 0xffffffffU) {
        disparity[y * width + x] = invalid;
        return;
    }
    if (uniqueness_ratio > 0 &&
        second_cost <= best_cost + (best_cost * (uint)uniqueness_ratio) / 100U) {
        disparity[y * width + x] = invalid;
        return;
    }
    disparity[y * width + x] = (short)(best_disparity * 16);
}

__kernel void select_best_disparity_with_confidence(__global const uint* cost_volume,
                                                    __global short* disparity,
                                                    __global uchar* confidence,
                                                    int width,
                                                    int height,
                                                    int min_disparity,
                                                    int num_disparities,
                                                    int uniqueness_ratio) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }

    const short invalid = (short)((min_disparity - 1) * 16);
    const int pixel_index = y * width + x;
    const int base = pixel_index * num_disparities;
    uint best_cost = 0xffffffffU;
    uint second_cost = 0xffffffffU;
    int best_disparity = min_disparity - 1;
    for (int i = 0; i < num_disparities; ++i) {
        const uint cost = cost_volume[base + i];
        if (cost < best_cost) {
            second_cost = best_cost;
            best_cost = cost;
            best_disparity = min_disparity + i;
        } else if (cost < second_cost) {
            second_cost = cost;
        }
    }

    if (best_disparity < min_disparity || best_cost == 0xffffffffU) {
        disparity[pixel_index] = invalid;
        confidence[pixel_index] = (uchar)0;
        return;
    }
    disparity[pixel_index] = (short)(best_disparity * 16);
    confidence[pixel_index] =
        (uniqueness_ratio > 0 &&
         second_cost <= best_cost + (best_cost * (uint)uniqueness_ratio) / 100U) ?
            (uchar)0 : (uchar)1;
}

__kernel void compute_vertical_sad_volume(__global const uint* horizontal_volume,
                                          __global uint* cost_volume,
                                          int width,
                                          int height,
                                          int num_disparities,
                                          int block_size) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int disparity_index = get_global_id(2);
    if (x >= width || y >= height || disparity_index >= num_disparities) {
        return;
    }

    const int output_index = ((y * width + x) * num_disparities) + disparity_index;
    const int radius = block_size / 2;
    if (y < radius || y >= height - radius) {
        cost_volume[output_index] = 0xffffffffU;
        return;
    }

    uint cost = 0U;
    for (int dy = -radius; dy <= radius; ++dy) {
        const uint row_cost =
            horizontal_volume[(((y + dy) * width + x) * num_disparities) + disparity_index];
        if (row_cost == 0xffffffffU) {
            cost_volume[output_index] = 0xffffffffU;
            return;
        }
        cost += row_cost;
    }
    cost_volume[output_index] = cost;
}

uint census_code(__global const uchar* image,
                 int width,
                 int x,
                 int y,
                 int block_size) {
    const int radius = block_size / 2;
    const int center = (int)image[y * width + x];
    uint code = 0U;
    uint bit = 0U;
    for (int dy = -radius; dy <= radius; ++dy) {
        const int row = (y + dy) * width;
        for (int dx = -radius; dx <= radius; ++dx) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            const uint value = ((int)image[row + x + dx] < center) ? 1U : 0U;
            code |= (value << bit);
            ++bit;
        }
    }
    return code;
}

__kernel void census_wta_match(__global const uchar* left,
                               __global const uchar* right,
                               __global short* disparity,
                               int width,
                               int height,
                               int min_disparity,
                               int num_disparities,
                               int block_size,
                               int uniqueness_ratio) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }

    const int radius = block_size / 2;
    const short invalid = (short)((min_disparity - 1) * 16);
    if (x < radius || x >= width - radius || y < radius || y >= height - radius) {
        disparity[y * width + x] = invalid;
        return;
    }

    const uint left_code = census_code(left, width, x, y, block_size);
    uint best_cost = 0xffffffffU;
    uint second_cost = 0xffffffffU;
    int best_disparity = min_disparity - 1;
    for (int d = min_disparity; d < min_disparity + num_disparities; ++d) {
        const int xr = x - d;
        if (xr < radius || xr >= width - radius) {
            continue;
        }
        const uint right_code = census_code(right, width, xr, y, block_size);
        const uint cost = popcount(left_code ^ right_code);
        if (cost < best_cost) {
            second_cost = best_cost;
            best_cost = cost;
            best_disparity = d;
        } else if (cost < second_cost) {
            second_cost = cost;
        }
    }

    if (best_disparity < min_disparity || best_cost == 0xffffffffU) {
        disparity[y * width + x] = invalid;
        return;
    }
    if (uniqueness_ratio > 0 &&
        second_cost <= best_cost + (best_cost * (uint)uniqueness_ratio) / 100U) {
        disparity[y * width + x] = invalid;
        return;
    }
    disparity[y * width + x] = (short)(best_disparity * 16);
}

__kernel void aggregate_sgm2_horizontal(__global const uint* cost_volume,
                                        __global uint* aggregate_volume,
                                        int width,
                                        int height,
                                        int num_disparities,
                                        int p1,
                                        int p2) {
    const int y = get_global_id(0);
    if (y >= height || num_disparities > 256) {
        return;
    }

    const uint invalid = 0xffffffffU;
    uint prev[256];
    uint curr[256];

    for (int d = 0; d < num_disparities; ++d) {
        prev[d] = invalid;
    }
    for (int x = 0; x < width; ++x) {
        const int base = (y * width + x) * num_disparities;
        uint min_prev = invalid;
        if (x > 0) {
            for (int d = 0; d < num_disparities; ++d) {
                if (prev[d] < min_prev) {
                    min_prev = prev[d];
                }
            }
        }
        for (int d = 0; d < num_disparities; ++d) {
            const uint c = cost_volume[base + d];
            if (c == invalid) {
                curr[d] = invalid;
                aggregate_volume[base + d] = invalid;
                continue;
            }
            if (x == 0 || min_prev == invalid) {
                curr[d] = c;
            } else {
                uint best = prev[d];
                if (d > 0 && prev[d - 1] != invalid) {
                    best = min(best, prev[d - 1] + (uint)p1);
                }
                if (d + 1 < num_disparities && prev[d + 1] != invalid) {
                    best = min(best, prev[d + 1] + (uint)p1);
                }
                best = min(best, min_prev + (uint)p2);
                curr[d] = c + best - min_prev;
            }
            aggregate_volume[base + d] = curr[d];
        }
        for (int d = 0; d < num_disparities; ++d) {
            prev[d] = curr[d];
        }
    }

    for (int d = 0; d < num_disparities; ++d) {
        prev[d] = invalid;
    }
    for (int x = width - 1; x >= 0; --x) {
        const int base = (y * width + x) * num_disparities;
        uint min_prev = invalid;
        if (x + 1 < width) {
            for (int d = 0; d < num_disparities; ++d) {
                if (prev[d] < min_prev) {
                    min_prev = prev[d];
                }
            }
        }
        for (int d = 0; d < num_disparities; ++d) {
            const uint c = cost_volume[base + d];
            if (c == invalid) {
                curr[d] = invalid;
                aggregate_volume[base + d] = invalid;
                continue;
            }
            if (x + 1 >= width || min_prev == invalid) {
                curr[d] = c;
            } else {
                uint best = prev[d];
                if (d > 0 && prev[d - 1] != invalid) {
                    best = min(best, prev[d - 1] + (uint)p1);
                }
                if (d + 1 < num_disparities && prev[d + 1] != invalid) {
                    best = min(best, prev[d + 1] + (uint)p1);
                }
                best = min(best, min_prev + (uint)p2);
                curr[d] = c + best - min_prev;
            }

            const uint left_path = aggregate_volume[base + d];
            aggregate_volume[base + d] =
                (left_path == invalid || curr[d] == invalid) ? invalid : left_path + curr[d];
        }
        for (int d = 0; d < num_disparities; ++d) {
            prev[d] = curr[d];
        }
    }
}

__kernel void refine_disparity_roi(__global const uchar* left,
                                   __global const uchar* right,
                                   __global const short* initial_disparity,
                                   __global short* disparity,
                                   int width,
                                   int height,
                                   int min_disparity,
                                   int num_disparities,
                                   int block_size,
                                   int uniqueness_ratio,
                                   int roi_radius) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }

    const int radius = block_size / 2;
    const short invalid = (short)((min_disparity - 1) * 16);
    if (x < radius || x >= width - radius || y < radius || y >= height - radius) {
        disparity[y * width + x] = invalid;
        return;
    }

    const int initial = (int)initial_disparity[y * width + x] / 16;
    if (initial < min_disparity || initial >= min_disparity + num_disparities) {
        disparity[y * width + x] = invalid;
        return;
    }

    const int begin_disparity = max(min_disparity, initial - roi_radius);
    const int end_disparity = min(min_disparity + num_disparities - 1, initial + roi_radius);
    uint best_cost = 0xffffffffU;
    uint second_cost = 0xffffffffU;
    int best_disparity = min_disparity - 1;
    for (int d = begin_disparity; d <= end_disparity; ++d) {
        const int xr = x - d;
        if (xr < radius || xr >= width - radius) {
            continue;
        }

        uint cost = 0U;
        for (int dy = -radius; dy <= radius; ++dy) {
            const int row = (y + dy) * width;
            for (int dx = -radius; dx <= radius; ++dx) {
                const int a = (int)left[row + x + dx];
                const int b = (int)right[row + xr + dx];
                cost += (uint)abs(a - b);
            }
        }

        if (cost < best_cost) {
            second_cost = best_cost;
            best_cost = cost;
            best_disparity = d;
        } else if (cost < second_cost) {
            second_cost = cost;
        }
    }

    if (best_disparity < min_disparity || best_cost == 0xffffffffU) {
        disparity[y * width + x] = invalid;
        return;
    }
    if (uniqueness_ratio > 0 &&
        second_cost <= best_cost + (best_cost * (uint)uniqueness_ratio) / 100U) {
        disparity[y * width + x] = invalid;
        return;
    }
    disparity[y * width + x] = (short)(best_disparity * 16);
}

__kernel void refine_disparity_roi_fallback(__global const uchar* left,
                                            __global const uchar* right,
                                            __global const short* initial_disparity,
                                            __global const uchar* coarse_confidence,
                                            __global short* disparity,
                                            int width,
                                            int height,
                                            int min_disparity,
                                            int num_disparities,
                                            int block_size,
                                            int uniqueness_ratio,
                                            int roi_radius) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }

    const int radius = block_size / 2;
    const int pixel_index = y * width + x;
    const short invalid = (short)((min_disparity - 1) * 16);
    if (x < radius || x >= width - radius || y < radius || y >= height - radius) {
        disparity[pixel_index] = invalid;
        return;
    }

    const int initial = (int)initial_disparity[pixel_index] / 16;
    const int has_confident_seed =
        coarse_confidence[pixel_index] != (uchar)0 &&
        initial >= min_disparity &&
        initial < min_disparity + num_disparities;
    const int begin_disparity =
        has_confident_seed ? max(min_disparity, initial - roi_radius) : min_disparity;
    const int end_disparity =
        has_confident_seed ? min(min_disparity + num_disparities - 1,
                                 initial + roi_radius) :
                             min_disparity + num_disparities - 1;

    uint best_cost = 0xffffffffU;
    uint second_cost = 0xffffffffU;
    int best_disparity = min_disparity - 1;
    for (int d = begin_disparity; d <= end_disparity; ++d) {
        const int xr = x - d;
        if (xr < radius || xr >= width - radius) {
            continue;
        }

        uint cost = 0U;
        for (int dy = -radius; dy <= radius; ++dy) {
            const int row = (y + dy) * width;
            for (int dx = -radius; dx <= radius; ++dx) {
                const int a = (int)left[row + x + dx];
                const int b = (int)right[row + xr + dx];
                cost += (uint)abs(a - b);
            }
        }

        if (cost < best_cost) {
            second_cost = best_cost;
            best_cost = cost;
            best_disparity = d;
        } else if (cost < second_cost) {
            second_cost = cost;
        }
    }

    if (best_disparity < min_disparity || best_cost == 0xffffffffU) {
        disparity[pixel_index] = invalid;
        return;
    }
    if (uniqueness_ratio > 0 &&
        second_cost <= best_cost + (best_cost * (uint)uniqueness_ratio) / 100U) {
        disparity[pixel_index] = invalid;
        return;
    }
    disparity[pixel_index] = (short)(best_disparity * 16);
}

uint prime_pixel_cost(__global const uchar* left,
                      __global const uchar* right,
                      int left_index,
                      int right_index,
                      int channels) {
    uint color_cost = 0U;
    for (int c = 0; c < channels; ++c) {
        color_cost += (uint)abs((int)left[left_index * channels + c] -
                                (int)right[right_index * channels + c]);
    }
    color_cost /= (uint)channels;
    return color_cost;
}

__kernel void compute_prime_gif_cost_volume(__global const uchar* left,
                                            __global const uchar* right,
                                            __global uint* left_cost,
                                            __global uint* right_cost,
                                            int width,
                                            int height,
                                            int channels,
                                            int min_disparity,
                                            int num_disparities,
                                            int block_size,
                                            int process_right) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int disparity_index = get_global_id(2);
    if (x >= width || y >= height || disparity_index >= num_disparities) {
        return;
    }

    const int d = min_disparity + disparity_index;
    const int radius = block_size / 2;
    const int output_index = ((y * width + x) * num_disparities) + disparity_index;
    const uint invalid = 0xffffffffU;
    if (x < radius || x >= width - radius || y < radius || y >= height - radius) {
        left_cost[output_index] = invalid;
        if (process_right) {
            right_cost[output_index] = invalid;
        }
        return;
    }

    const int xr_left = x - d;
    if (xr_left < radius || xr_left >= width - radius) {
        left_cost[output_index] = invalid;
    } else {
        uint cost = 0U;
        for (int dy = -radius; dy <= radius; ++dy) {
            for (int dx = -radius; dx <= radius; ++dx) {
                const int li = (y + dy) * width + x + dx;
                const int ri = (y + dy) * width + xr_left + dx;
                const uint color = prime_pixel_cost(left, right, li, ri, channels);
                const int lx0 = max(0, x + dx - 1);
                const int lx1 = min(width - 1, x + dx + 1);
                const int rx0 = max(0, xr_left + dx - 1);
                const int rx1 = min(width - 1, xr_left + dx + 1);
                const int lbase = (y + dy) * width;
                const int rbase = (y + dy) * width;
                const int lgrad = (int)left[(lbase + lx1) * channels] -
                                  (int)left[(lbase + lx0) * channels];
                const int rgrad = (int)right[(rbase + rx1) * channels] -
                                  (int)right[(rbase + rx0) * channels];
                const uint gradient = (uint)abs(lgrad - rgrad);
                cost += min(color, (uint)28) * 9U + min(gradient, (uint)8);
            }
        }
        left_cost[output_index] = cost;
    }

    if (!process_right) {
        return;
    }
    const int xl_right = x + d;
    if (xl_right < radius || xl_right >= width - radius) {
        right_cost[output_index] = invalid;
    } else {
        uint cost = 0U;
        for (int dy = -radius; dy <= radius; ++dy) {
            for (int dx = -radius; dx <= radius; ++dx) {
                const int ri = (y + dy) * width + x + dx;
                const int li = (y + dy) * width + xl_right + dx;
                const uint color = prime_pixel_cost(right, left, ri, li, channels);
                const int rx0 = max(0, x + dx - 1);
                const int rx1 = min(width - 1, x + dx + 1);
                const int lx0 = max(0, xl_right + dx - 1);
                const int lx1 = min(width - 1, xl_right + dx + 1);
                const int rbase = (y + dy) * width;
                const int lbase = (y + dy) * width;
                const int rgrad = (int)right[(rbase + rx1) * channels] -
                                  (int)right[(rbase + rx0) * channels];
                const int lgrad = (int)left[(lbase + lx1) * channels] -
                                  (int)left[(lbase + lx0) * channels];
                const uint gradient = (uint)abs(rgrad - lgrad);
                cost += min(color, (uint)28) * 9U + min(gradient, (uint)8);
            }
        }
        right_cost[output_index] = cost;
    }
}

__kernel void filter_prime_gif_cost_volume(__global const uint* input_cost,
                                           __global uint* output_cost,
                                           int width,
                                           int height,
                                           int num_disparities,
                                           int radius) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int disparity_index = get_global_id(2);
    if (x >= width || y >= height || disparity_index >= num_disparities) {
        return;
    }
    const uint invalid = 0xffffffffU;
    ulong sum = 0UL;
    uint count = 0U;
    for (int dy = -radius; dy <= radius; ++dy) {
        const int yy = y + dy;
        if (yy < 0 || yy >= height) {
            continue;
        }
        for (int dx = -radius; dx <= radius; ++dx) {
            const int xx = x + dx;
            if (xx < 0 || xx >= width) {
                continue;
            }
            const uint value = input_cost[((yy * width + xx) * num_disparities) +
                                          disparity_index];
            if (value == invalid) {
                continue;
            }
            sum += (ulong)value;
            ++count;
        }
    }
    const int output_index = ((y * width + x) * num_disparities) + disparity_index;
    output_cost[output_index] = (count == 0U) ? invalid : (uint)(sum / (ulong)count);
}

__kernel void select_prime_gif_disparity(__global const uint* cost_volume,
                                         __global short* disparity,
                                         int width,
                                         int height,
                                         int min_disparity,
                                         int num_disparities,
                                         int uniqueness_ratio,
                                         int sign,
                                         int enable_subpixel) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }

    const uint invalid_cost = 0xffffffffU;
    const short invalid = (short)((min_disparity - 1) * 16);
    const int base = (y * width + x) * num_disparities;
    uint best_cost = invalid_cost;
    int best_index = -1;
    const int first_index = max(0, 1 - min_disparity);
    for (int i = first_index; i < num_disparities; ++i) {
        const uint cost = cost_volume[base + i];
        if (cost < best_cost) {
            best_cost = cost;
            best_index = i;
        }
    }
    if (best_index < 0 || best_cost == invalid_cost) {
        disparity[y * width + x] = invalid;
        return;
    }

    float selected = (float)(min_disparity + best_index);
    if (enable_subpixel && best_index > 0 && best_index + 1 < num_disparities) {
        const float prev = (float)cost_volume[base + best_index - 1];
        const float curr = (float)best_cost;
        const float next = (float)cost_volume[base + best_index + 1];
        const float denom = prev - 2.0f * curr + next;
        if (fabs(denom) > 1.0e-6f) {
            float delta = 0.5f * (prev - next) / denom;
            delta = fmin(0.5f, fmax(-0.5f, delta));
            selected += delta;
        }
    }
    disparity[y * width + x] = (short)rint(selected * 16.0f * (float)sign);
}
)CLC";
#endif

}  // namespace

std::vector<OpenClDeviceInfo> listOpenClDevices() {
    std::vector<OpenClDeviceInfo> result;
#ifdef SGBM_APP_HAS_OPENCL
    const std::vector<cl_platform_id> platforms = platformIds();
    for (size_t platform_index = 0; platform_index < platforms.size(); ++platform_index) {
        const cl_platform_id platform = platforms[platform_index];
        const std::string platform_name = clString(platform, CL_PLATFORM_NAME);
        const std::vector<cl_device_id> devices = deviceIds(platform);
        for (size_t device_index = 0; device_index < devices.size(); ++device_index) {
            cl_device_type type = 0;
            checkCl(clGetDeviceInfo(devices[device_index], CL_DEVICE_TYPE, sizeof(type), &type,
                                    nullptr),
                    "clGetDeviceInfo(CL_DEVICE_TYPE)");
            result.push_back({
                platform_name,
                clString(devices[device_index], CL_DEVICE_NAME),
                deviceTypeText(type),
                static_cast<int>(platform_index),
                static_cast<int>(device_index),
            });
        }
    }
#endif
    return result;
}

OpenClDeviceInfo selectOpenClDevice(const std::vector<OpenClDeviceInfo>& devices,
                                    const OpenClDeviceRequest& request) {
    std::vector<OpenClDeviceInfo> candidates;
    for (const OpenClDeviceInfo& device : devices) {
        if (!selectorMatches(request.platform_selector, device.platform_index,
                             device.platform_name)) {
            continue;
        }
        if (!selectorMatches(request.device_selector, device.device_index,
                             device.device_name)) {
            continue;
        }
        candidates.push_back(device);
    }

    if (candidates.empty()) {
        throw std::runtime_error("no OpenCL device matched the requested selectors");
    }
    const auto gpu_it = std::find_if(candidates.begin(), candidates.end(), isGpu);
    if (gpu_it != candidates.end()) {
        return *gpu_it;
    }
    if (!request.allow_cpu) {
        throw std::runtime_error("no GPU OpenCL device found; pass --allow-cpu-opencl to run the "
                                 "feasibility matcher on a CPU OpenCL device");
    }
    const auto cpu_it = std::find_if(candidates.begin(), candidates.end(), isCpu);
    if (cpu_it != candidates.end()) {
        return *cpu_it;
    }
    return candidates.front();
}

struct OpenClSgbmMatcher::Impl {
    SgbmParameters parameters;
    std::string backend = "sad-parallel";
    PrimeGifOptions prime;
    OpenClDeviceInfo selected_device;
#ifdef SGBM_APP_HAS_OPENCL
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel naive_kernel = nullptr;
    cl_kernel census_kernel = nullptr;
    cl_kernel cost_kernel = nullptr;
    cl_kernel tile_cost_kernel = nullptr;
    cl_kernel vertical_kernel = nullptr;
    cl_kernel sgm2_kernel = nullptr;
    cl_kernel select_kernel = nullptr;
    cl_kernel select_confidence_kernel = nullptr;
    cl_kernel refine_roi_kernel = nullptr;
    cl_kernel refine_roi_fallback_kernel = nullptr;
    cl_kernel prime_cost_kernel = nullptr;
    cl_kernel prime_filter_kernel = nullptr;
    cl_kernel prime_select_kernel = nullptr;
    cl_mem left_buffer = nullptr;
    cl_mem right_buffer = nullptr;
    cl_mem initial_disparity_buffer = nullptr;
    cl_mem confidence_buffer = nullptr;
    cl_mem disparity_buffer = nullptr;
    cl_mem horizontal_buffer = nullptr;
    cl_mem cost_buffer = nullptr;
    cl_mem right_cost_buffer = nullptr;
    cl_mem filtered_cost_buffer = nullptr;
    cl_mem right_filtered_cost_buffer = nullptr;
    size_t left_buffer_bytes = 0;
    size_t right_buffer_bytes = 0;
    size_t initial_disparity_buffer_bytes = 0;
    size_t confidence_buffer_bytes = 0;
    size_t disparity_buffer_bytes = 0;
    size_t horizontal_buffer_bytes = 0;
    size_t cost_buffer_bytes = 0;
    size_t right_cost_buffer_bytes = 0;
    size_t filtered_cost_buffer_bytes = 0;
    size_t right_filtered_cost_buffer_bytes = 0;
    bool queue_has_profiling = false;
#endif
};

#ifdef SGBM_APP_HAS_OPENCL
void releaseBuffer(cl_mem& buffer, size_t& bytes) {
    if (buffer != nullptr) {
        clReleaseMemObject(buffer);
        buffer = nullptr;
    }
    bytes = 0;
}

void ensureBuffer(cl_context context,
                  cl_mem_flags flags,
                  size_t required_bytes,
                  cl_mem& buffer,
                  size_t& allocated_bytes,
                  const std::string& label) {
    if (buffer != nullptr && allocated_bytes >= required_bytes) {
        return;
    }
    releaseBuffer(buffer, allocated_bytes);
    cl_int status = CL_SUCCESS;
    buffer = clCreateBuffer(context, flags, required_bytes, nullptr, &status);
    checkCl(status, "clCreateBuffer(" + label + ")");
    allocated_bytes = required_bytes;
}

double eventMilliseconds(cl_event event) {
    cl_ulong start = 0;
    cl_ulong stop = 0;
    if (event != nullptr &&
        clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(start),
                                &start, nullptr) == CL_SUCCESS &&
        clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(stop), &stop,
                                nullptr) == CL_SUCCESS &&
        stop >= start) {
        return static_cast<double>(stop - start) / 1000000.0;
    }
    return 0.0;
}
#endif

OpenClSgbmMatcher::OpenClSgbmMatcher(const SgbmParameters& parameters,
                                     const OpenClDeviceRequest& request)
    : impl_(new Impl) {
    validateSgbmParameters(parameters);
    validateBackendName(request.backend);
    if (request.backend == "census-parallel" && parameters.block_size > 5) {
        delete impl_;
        impl_ = nullptr;
        throw std::runtime_error("--opencl-backend census-parallel supports --block-size up to 5");
    }
    if (request.backend == "sad-sgm2" && parameters.num_disparities > 256) {
        delete impl_;
        impl_ = nullptr;
        throw std::runtime_error("--opencl-backend sad-sgm2 supports --num-disparities up to 256");
    }
    if (parameters.wls_filter) {
        if (request.backend != "prime-gif") {
            delete impl_;
            impl_ = nullptr;
            throw std::runtime_error(
                "--wls-filter is not supported by stereo_sgbm_opencl feasibility backend");
        }
    }
    validatePrimeGifOptions(request.prime);
    impl_->parameters = parameters;
    impl_->backend = request.backend;
    impl_->prime = request.prime;
    if (impl_->parameters.wls_filter) {
        impl_->prime.output_side = "both";
    }
    impl_->selected_device = selectOpenClDevice(listOpenClDevices(), request);

#ifdef SGBM_APP_HAS_OPENCL
    const cl_platform_id platform = resolvePlatformHandle(impl_->selected_device);
    const cl_device_id device = resolveDeviceHandle(impl_->selected_device);
    cl_context_properties properties[] = {
        CL_CONTEXT_PLATFORM,
        reinterpret_cast<cl_context_properties>(platform),
        0,
    };
    cl_int status = CL_SUCCESS;
    impl_->context = clCreateContext(properties, 1, &device, nullptr, nullptr, &status);
    checkCl(status, "clCreateContext");
    const cl_queue_properties queue_properties[] = {
        CL_QUEUE_PROPERTIES,
        CL_QUEUE_PROFILING_ENABLE,
        0,
    };
    impl_->queue = clCreateCommandQueueWithProperties(impl_->context, device,
                                                      queue_properties, &status);
    if (status == CL_SUCCESS) {
        impl_->queue_has_profiling = true;
    } else if (status == CL_INVALID_QUEUE_PROPERTIES) {
        impl_->queue = clCreateCommandQueueWithProperties(impl_->context, device, nullptr,
                                                          &status);
        checkCl(status, "clCreateCommandQueueWithProperties");
        impl_->queue_has_profiling = false;
    } else {
        checkCl(status, "clCreateCommandQueueWithProperties");
    }
    const char* source = kSgbmLikeKernel;
    const size_t source_size = std::char_traits<char>::length(source);
    impl_->program = clCreateProgramWithSource(impl_->context, 1, &source, &source_size, &status);
    checkCl(status, "clCreateProgramWithSource");
    status = clBuildProgram(impl_->program, 1, &device, "", nullptr, nullptr);
    if (status != CL_SUCCESS) {
        size_t log_size = 0;
        (void)clGetProgramBuildInfo(impl_->program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr,
                                    &log_size);
        std::string log(log_size, '\0');
        if (log_size > 0) {
            (void)clGetProgramBuildInfo(impl_->program, device, CL_PROGRAM_BUILD_LOG,
                                        log.size(), log.data(), nullptr);
        }
        throw std::runtime_error("clBuildProgram failed: " + log);
    }
    impl_->naive_kernel = clCreateKernel(impl_->program, "sgbm_like_match", &status);
    checkCl(status, "clCreateKernel(sgbm_like_match)");
    impl_->census_kernel = clCreateKernel(impl_->program, "census_wta_match", &status);
    checkCl(status, "clCreateKernel(census_wta_match)");
    impl_->cost_kernel = clCreateKernel(impl_->program, "compute_sad_cost_volume", &status);
    checkCl(status, "clCreateKernel(compute_sad_cost_volume)");
    impl_->tile_cost_kernel = clCreateKernel(impl_->program, "compute_sad_tiled_cost_volume",
                                             &status);
    checkCl(status, "clCreateKernel(compute_sad_tiled_cost_volume)");
    impl_->vertical_kernel = clCreateKernel(impl_->program, "compute_vertical_sad_volume",
                                            &status);
    checkCl(status, "clCreateKernel(compute_vertical_sad_volume)");
    impl_->sgm2_kernel = clCreateKernel(impl_->program, "aggregate_sgm2_horizontal", &status);
    checkCl(status, "clCreateKernel(aggregate_sgm2_horizontal)");
    impl_->select_kernel = clCreateKernel(impl_->program, "select_best_disparity", &status);
    checkCl(status, "clCreateKernel(select_best_disparity)");
    impl_->select_confidence_kernel =
        clCreateKernel(impl_->program, "select_best_disparity_with_confidence", &status);
    checkCl(status, "clCreateKernel(select_best_disparity_with_confidence)");
    impl_->refine_roi_kernel = clCreateKernel(impl_->program, "refine_disparity_roi", &status);
    checkCl(status, "clCreateKernel(refine_disparity_roi)");
    impl_->refine_roi_fallback_kernel =
        clCreateKernel(impl_->program, "refine_disparity_roi_fallback", &status);
    checkCl(status, "clCreateKernel(refine_disparity_roi_fallback)");
    impl_->prime_cost_kernel =
        clCreateKernel(impl_->program, "compute_prime_gif_cost_volume", &status);
    checkCl(status, "clCreateKernel(compute_prime_gif_cost_volume)");
    impl_->prime_filter_kernel =
        clCreateKernel(impl_->program, "filter_prime_gif_cost_volume", &status);
    checkCl(status, "clCreateKernel(filter_prime_gif_cost_volume)");
    impl_->prime_select_kernel =
        clCreateKernel(impl_->program, "select_prime_gif_disparity", &status);
    checkCl(status, "clCreateKernel(select_prime_gif_disparity)");
#else
    delete impl_;
    impl_ = nullptr;
    throw std::runtime_error("OpenCL support was not available at build time");
#endif
}

OpenClSgbmMatcher::~OpenClSgbmMatcher() {
    if (impl_ == nullptr) {
        return;
    }
#ifdef SGBM_APP_HAS_OPENCL
    releaseBuffer(impl_->right_filtered_cost_buffer, impl_->right_filtered_cost_buffer_bytes);
    releaseBuffer(impl_->filtered_cost_buffer, impl_->filtered_cost_buffer_bytes);
    releaseBuffer(impl_->right_cost_buffer, impl_->right_cost_buffer_bytes);
    releaseBuffer(impl_->cost_buffer, impl_->cost_buffer_bytes);
    releaseBuffer(impl_->horizontal_buffer, impl_->horizontal_buffer_bytes);
    releaseBuffer(impl_->disparity_buffer, impl_->disparity_buffer_bytes);
    releaseBuffer(impl_->confidence_buffer, impl_->confidence_buffer_bytes);
    releaseBuffer(impl_->initial_disparity_buffer, impl_->initial_disparity_buffer_bytes);
    releaseBuffer(impl_->right_buffer, impl_->right_buffer_bytes);
    releaseBuffer(impl_->left_buffer, impl_->left_buffer_bytes);
    if (impl_->refine_roi_fallback_kernel != nullptr) {
        clReleaseKernel(impl_->refine_roi_fallback_kernel);
    }
    if (impl_->prime_select_kernel != nullptr) {
        clReleaseKernel(impl_->prime_select_kernel);
    }
    if (impl_->prime_filter_kernel != nullptr) {
        clReleaseKernel(impl_->prime_filter_kernel);
    }
    if (impl_->prime_cost_kernel != nullptr) {
        clReleaseKernel(impl_->prime_cost_kernel);
    }
    if (impl_->refine_roi_kernel != nullptr) {
        clReleaseKernel(impl_->refine_roi_kernel);
    }
    if (impl_->select_confidence_kernel != nullptr) {
        clReleaseKernel(impl_->select_confidence_kernel);
    }
    if (impl_->select_kernel != nullptr) {
        clReleaseKernel(impl_->select_kernel);
    }
    if (impl_->sgm2_kernel != nullptr) {
        clReleaseKernel(impl_->sgm2_kernel);
    }
    if (impl_->vertical_kernel != nullptr) {
        clReleaseKernel(impl_->vertical_kernel);
    }
    if (impl_->tile_cost_kernel != nullptr) {
        clReleaseKernel(impl_->tile_cost_kernel);
    }
    if (impl_->cost_kernel != nullptr) {
        clReleaseKernel(impl_->cost_kernel);
    }
    if (impl_->census_kernel != nullptr) {
        clReleaseKernel(impl_->census_kernel);
    }
    if (impl_->naive_kernel != nullptr) {
        clReleaseKernel(impl_->naive_kernel);
    }
    if (impl_->program != nullptr) {
        clReleaseProgram(impl_->program);
    }
    if (impl_->queue != nullptr) {
        clReleaseCommandQueue(impl_->queue);
    }
    if (impl_->context != nullptr) {
        clReleaseContext(impl_->context);
    }
#endif
    delete impl_;
}

OpenClDisparityResult OpenClSgbmMatcher::compute(const cv::Mat& left, const cv::Mat& right) {
    if (impl_->backend == "prime-gif") {
        if ((left.type() != CV_8UC1 && left.type() != CV_8UC3) ||
            (right.type() != CV_8UC1 && right.type() != CV_8UC3)) {
            throw std::runtime_error("PRiME GIF OpenCL matcher inputs must be CV_8UC1 or CV_8UC3");
        }
        if (left.size() != right.size() || left.channels() != right.channels()) {
            throw std::runtime_error("PRiME GIF OpenCL matcher inputs must have matching size and channels");
        }
        validateSgbmImageGeometry(impl_->parameters, left.size(), "PRiME GIF OpenCL matcher");

#ifdef SGBM_APP_HAS_OPENCL
        const cv::Mat left_contiguous = left.isContinuous() ? left : left.clone();
        const cv::Mat right_contiguous = right.isContinuous() ? right : right.clone();
        const int width = left.cols;
        const int height = left.rows;
        const int channels = left.channels();
        const int min_disparity = impl_->parameters.min_disparity;
        const int num_disparities = impl_->parameters.num_disparities;
        const int block_size = impl_->parameters.block_size;
        const int uniqueness_ratio = impl_->parameters.uniqueness_ratio;
        const int process_right = (impl_->prime.output_side == "both") ? 1 : 0;
        const int filter_radius = std::max(1, impl_->prime.subsample_rate / 2);
        const int enable_subpixel = impl_->prime.subpixel ? 1 : 0;
        const size_t image_bytes = left_contiguous.total() * left_contiguous.elemSize();
        const size_t disparity_bytes = left_contiguous.total() * sizeof(short);
        const size_t cost_bytes =
            left_contiguous.total() * static_cast<size_t>(num_disparities) * sizeof(cl_uint);

        ensureBuffer(impl_->context, CL_MEM_READ_ONLY, image_bytes, impl_->left_buffer,
                     impl_->left_buffer_bytes, "prime_left");
        ensureBuffer(impl_->context, CL_MEM_READ_ONLY, image_bytes, impl_->right_buffer,
                     impl_->right_buffer_bytes, "prime_right");
        ensureBuffer(impl_->context, CL_MEM_READ_WRITE, cost_bytes, impl_->cost_buffer,
                     impl_->cost_buffer_bytes, "prime_left_cost");
        ensureBuffer(impl_->context, CL_MEM_READ_WRITE, cost_bytes, impl_->filtered_cost_buffer,
                     impl_->filtered_cost_buffer_bytes, "prime_left_filtered_cost");
        ensureBuffer(impl_->context, CL_MEM_WRITE_ONLY, disparity_bytes,
                     impl_->disparity_buffer, impl_->disparity_buffer_bytes,
                     "prime_left_disparity");
        if (process_right) {
            ensureBuffer(impl_->context, CL_MEM_READ_WRITE, cost_bytes,
                         impl_->right_cost_buffer, impl_->right_cost_buffer_bytes,
                         "prime_right_cost");
            ensureBuffer(impl_->context, CL_MEM_READ_WRITE, cost_bytes,
                         impl_->right_filtered_cost_buffer,
                         impl_->right_filtered_cost_buffer_bytes,
                         "prime_right_filtered_cost");
            ensureBuffer(impl_->context, CL_MEM_WRITE_ONLY, disparity_bytes,
                         impl_->initial_disparity_buffer,
                         impl_->initial_disparity_buffer_bytes,
                         "prime_right_disparity");
        }

        checkCl(clEnqueueWriteBuffer(impl_->queue, impl_->left_buffer, CL_FALSE, 0,
                                     image_bytes, left_contiguous.ptr<uchar>(), 0,
                                     nullptr, nullptr),
                "clEnqueueWriteBuffer(prime left)");
        checkCl(clEnqueueWriteBuffer(impl_->queue, impl_->right_buffer, CL_FALSE, 0,
                                     image_bytes, right_contiguous.ptr<uchar>(), 0,
                                     nullptr, nullptr),
                "clEnqueueWriteBuffer(prime right)");

        int cost_arg = 0;
        checkCl(clSetKernelArg(impl_->prime_cost_kernel, cost_arg++,
                               sizeof(impl_->left_buffer), &impl_->left_buffer),
                "clSetKernelArg(prime cost left)");
        checkCl(clSetKernelArg(impl_->prime_cost_kernel, cost_arg++,
                               sizeof(impl_->right_buffer), &impl_->right_buffer),
                "clSetKernelArg(prime cost right)");
        checkCl(clSetKernelArg(impl_->prime_cost_kernel, cost_arg++,
                               sizeof(impl_->cost_buffer), &impl_->cost_buffer),
                "clSetKernelArg(prime left cost)");
        cl_mem right_cost_arg = process_right ? impl_->right_cost_buffer : impl_->cost_buffer;
        checkCl(clSetKernelArg(impl_->prime_cost_kernel, cost_arg++,
                               sizeof(right_cost_arg), &right_cost_arg),
                "clSetKernelArg(prime right cost)");
        checkCl(clSetKernelArg(impl_->prime_cost_kernel, cost_arg++, sizeof(width), &width),
                "clSetKernelArg(prime cost width)");
        checkCl(clSetKernelArg(impl_->prime_cost_kernel, cost_arg++, sizeof(height), &height),
                "clSetKernelArg(prime cost height)");
        checkCl(clSetKernelArg(impl_->prime_cost_kernel, cost_arg++, sizeof(channels), &channels),
                "clSetKernelArg(prime cost channels)");
        checkCl(clSetKernelArg(impl_->prime_cost_kernel, cost_arg++,
                               sizeof(min_disparity), &min_disparity),
                "clSetKernelArg(prime cost min disparity)");
        checkCl(clSetKernelArg(impl_->prime_cost_kernel, cost_arg++,
                               sizeof(num_disparities), &num_disparities),
                "clSetKernelArg(prime cost num disparities)");
        checkCl(clSetKernelArg(impl_->prime_cost_kernel, cost_arg++,
                               sizeof(block_size), &block_size),
                "clSetKernelArg(prime cost block size)");
        checkCl(clSetKernelArg(impl_->prime_cost_kernel, cost_arg++,
                               sizeof(process_right), &process_right),
                "clSetKernelArg(prime cost process right)");

        const size_t cost_local_size[] = {8, 4, 8};
        const size_t cost_global_size[] = {
            roundUp(static_cast<size_t>(width), cost_local_size[0]),
            roundUp(static_cast<size_t>(height), cost_local_size[1]),
            roundUp(static_cast<size_t>(num_disparities), cost_local_size[2]),
        };
        cl_event cost_event = nullptr;
        const auto cost_wall_start = std::chrono::steady_clock::now();
        cl_int status = clEnqueueNDRangeKernel(impl_->queue, impl_->prime_cost_kernel, 3,
                                               nullptr, cost_global_size, cost_local_size,
                                               0, nullptr, &cost_event);
        checkCl(status, "clEnqueueNDRangeKernel(prime cost)");
        checkCl(clFinish(impl_->queue), "clFinish(prime cost)");
        const auto cost_wall_stop = std::chrono::steady_clock::now();
        const double cost_milliseconds =
            impl_->queue_has_profiling ? eventMilliseconds(cost_event) :
                                         std::chrono::duration<double, std::milli>(
                                             cost_wall_stop - cost_wall_start).count();

        auto run_filter = [&](cl_mem input_cost, cl_mem output_cost,
                              const std::string& label) -> double {
            int filter_arg = 0;
            checkCl(clSetKernelArg(impl_->prime_filter_kernel, filter_arg++,
                                   sizeof(input_cost), &input_cost),
                    "clSetKernelArg(" + label + " input)");
            checkCl(clSetKernelArg(impl_->prime_filter_kernel, filter_arg++,
                                   sizeof(output_cost), &output_cost),
                    "clSetKernelArg(" + label + " output)");
            checkCl(clSetKernelArg(impl_->prime_filter_kernel, filter_arg++,
                                   sizeof(width), &width),
                    "clSetKernelArg(" + label + " width)");
            checkCl(clSetKernelArg(impl_->prime_filter_kernel, filter_arg++,
                                   sizeof(height), &height),
                    "clSetKernelArg(" + label + " height)");
            checkCl(clSetKernelArg(impl_->prime_filter_kernel, filter_arg++,
                                   sizeof(num_disparities), &num_disparities),
                    "clSetKernelArg(" + label + " disparities)");
            checkCl(clSetKernelArg(impl_->prime_filter_kernel, filter_arg++,
                                   sizeof(filter_radius), &filter_radius),
                    "clSetKernelArg(" + label + " radius)");
            cl_event event = nullptr;
            const auto start = std::chrono::steady_clock::now();
            cl_int filter_status =
                clEnqueueNDRangeKernel(impl_->queue, impl_->prime_filter_kernel, 3,
                                       nullptr, cost_global_size, cost_local_size,
                                       0, nullptr, &event);
            checkCl(filter_status, "clEnqueueNDRangeKernel(" + label + ")");
            checkCl(clFinish(impl_->queue), "clFinish(" + label + ")");
            const auto stop = std::chrono::steady_clock::now();
            const double milliseconds =
                impl_->queue_has_profiling ? eventMilliseconds(event) :
                                             std::chrono::duration<double, std::milli>(
                                                 stop - start).count();
            if (event != nullptr) {
                clReleaseEvent(event);
            }
            return milliseconds;
        };

        double filter_milliseconds =
            run_filter(impl_->cost_buffer, impl_->filtered_cost_buffer, "prime filter left");
        if (process_right) {
            filter_milliseconds +=
                run_filter(impl_->right_cost_buffer, impl_->right_filtered_cost_buffer,
                           "prime filter right");
        }

        auto run_select = [&](cl_mem filtered_cost, cl_mem output_disparity, int sign,
                              const std::string& label) -> double {
            int select_arg = 0;
            checkCl(clSetKernelArg(impl_->prime_select_kernel, select_arg++,
                                   sizeof(filtered_cost), &filtered_cost),
                    "clSetKernelArg(" + label + " cost)");
            checkCl(clSetKernelArg(impl_->prime_select_kernel, select_arg++,
                                   sizeof(output_disparity), &output_disparity),
                    "clSetKernelArg(" + label + " disparity)");
            checkCl(clSetKernelArg(impl_->prime_select_kernel, select_arg++,
                                   sizeof(width), &width),
                    "clSetKernelArg(" + label + " width)");
            checkCl(clSetKernelArg(impl_->prime_select_kernel, select_arg++,
                                   sizeof(height), &height),
                    "clSetKernelArg(" + label + " height)");
            checkCl(clSetKernelArg(impl_->prime_select_kernel, select_arg++,
                                   sizeof(min_disparity), &min_disparity),
                    "clSetKernelArg(" + label + " min)");
            checkCl(clSetKernelArg(impl_->prime_select_kernel, select_arg++,
                                   sizeof(num_disparities), &num_disparities),
                    "clSetKernelArg(" + label + " disparities)");
            checkCl(clSetKernelArg(impl_->prime_select_kernel, select_arg++,
                                   sizeof(uniqueness_ratio), &uniqueness_ratio),
                    "clSetKernelArg(" + label + " uniqueness)");
            checkCl(clSetKernelArg(impl_->prime_select_kernel, select_arg++,
                                   sizeof(sign), &sign),
                    "clSetKernelArg(" + label + " sign)");
            checkCl(clSetKernelArg(impl_->prime_select_kernel, select_arg++,
                                   sizeof(enable_subpixel), &enable_subpixel),
                    "clSetKernelArg(" + label + " subpixel)");
            const size_t select_local_size[] = {16, 8};
            const size_t select_global_size[] = {
                roundUp(static_cast<size_t>(width), select_local_size[0]),
                roundUp(static_cast<size_t>(height), select_local_size[1]),
            };
            cl_event event = nullptr;
            const auto start = std::chrono::steady_clock::now();
            cl_int select_status =
                clEnqueueNDRangeKernel(impl_->queue, impl_->prime_select_kernel, 2,
                                       nullptr, select_global_size, select_local_size,
                                       0, nullptr, &event);
            checkCl(select_status, "clEnqueueNDRangeKernel(" + label + ")");
            checkCl(clFinish(impl_->queue), "clFinish(" + label + ")");
            const auto stop = std::chrono::steady_clock::now();
            const double milliseconds =
                impl_->queue_has_profiling ? eventMilliseconds(event) :
                                             std::chrono::duration<double, std::milli>(
                                                 stop - start).count();
            if (event != nullptr) {
                clReleaseEvent(event);
            }
            return milliseconds;
        };

        double select_milliseconds =
            run_select(impl_->filtered_cost_buffer, impl_->disparity_buffer, 1,
                       "prime select left");
        if (process_right) {
            select_milliseconds +=
                run_select(impl_->right_filtered_cost_buffer,
                           impl_->initial_disparity_buffer, -1,
                           "prime select right");
        }

        cv::Mat disparity(height, width, CV_16S);
        status = clEnqueueReadBuffer(impl_->queue, impl_->disparity_buffer, CL_TRUE, 0,
                                     disparity_bytes, disparity.ptr<short>(), 0,
                                     nullptr, nullptr);
        checkCl(status, "clEnqueueReadBuffer(prime disparity)");
        cv::Mat right_disparity;
        if (process_right) {
            right_disparity.create(height, width, CV_16S);
            status = clEnqueueReadBuffer(impl_->queue, impl_->initial_disparity_buffer,
                                         CL_TRUE, 0, disparity_bytes,
                                         right_disparity.ptr<short>(), 0, nullptr, nullptr);
            checkCl(status, "clEnqueueReadBuffer(prime right disparity)");
        }
        checkCl(clFinish(impl_->queue), "clFinish(prime read)");

        double postprocess_milliseconds = 0.0;
        if (impl_->prime.postprocess == "joint_wmf" && impl_->prime.pp_radius > 0) {
            const auto post_start = std::chrono::steady_clock::now();
            disparity = jointWeightedMedianFilter(disparity, left_contiguous,
                                                  impl_->prime.pp_radius,
                                                  min_disparity);
            if (!right_disparity.empty()) {
                right_disparity = jointWeightedMedianFilter(right_disparity, right_contiguous,
                                                            impl_->prime.pp_radius,
                                                            min_disparity);
            }
            const auto post_stop = std::chrono::steady_clock::now();
            postprocess_milliseconds =
                std::chrono::duration<double, std::milli>(post_stop - post_start).count();
        }

        if (cost_event != nullptr) {
            clReleaseEvent(cost_event);
        }
        const double milliseconds =
            cost_milliseconds + filter_milliseconds + select_milliseconds +
            postprocess_milliseconds;
        return {disparity, right_disparity, milliseconds, cost_milliseconds,
                filter_milliseconds, select_milliseconds, postprocess_milliseconds,
                impl_->backend, impl_->selected_device};
#else
        (void)left;
        (void)right;
        throw std::runtime_error("OpenCL support was not available at build time");
#endif
    }

    if (left.type() != CV_8UC1 || right.type() != CV_8UC1) {
        throw std::runtime_error("OpenCL matcher inputs must be CV_8UC1");
    }
    if (left.size() != right.size()) {
        throw std::runtime_error("OpenCL matcher left and right images must have the same size");
    }
    validateSgbmImageGeometry(impl_->parameters, left.size(), "OpenCL matcher");

#ifdef SGBM_APP_HAS_OPENCL
    const cv::Mat left_contiguous = left.isContinuous() ? left : left.clone();
    const cv::Mat right_contiguous = right.isContinuous() ? right : right.clone();
    const size_t image_bytes = left_contiguous.total() * left_contiguous.elemSize();
    const size_t disparity_bytes = left_contiguous.total() * sizeof(short);
    const int width = left.cols;
    const int height = left.rows;
    const int min_disparity = impl_->parameters.min_disparity;
    const int num_disparities = impl_->parameters.num_disparities;
    const int block_size = impl_->parameters.block_size;
    const int uniqueness_ratio = impl_->parameters.uniqueness_ratio;

    struct SadRun {
        cv::Mat disparity;
        cv::Mat confidence;
        double cost_milliseconds = 0.0;
        double select_milliseconds = 0.0;
    };
    auto run_sad_parallel = [&](const cv::Mat& sad_left,
                                const cv::Mat& sad_right,
                                int sad_min_disparity,
                                int sad_num_disparities,
                                int sad_block_size,
                                bool output_confidence) -> SadRun {
        const cv::Mat sad_left_contiguous = sad_left.isContinuous() ? sad_left : sad_left.clone();
        const cv::Mat sad_right_contiguous =
            sad_right.isContinuous() ? sad_right : sad_right.clone();
        const int sad_width = sad_left.cols;
        const int sad_height = sad_left.rows;
        const size_t sad_image_bytes =
            sad_left_contiguous.total() * sad_left_contiguous.elemSize();
        const size_t sad_disparity_bytes =
            sad_left_contiguous.total() * sizeof(short);
        const size_t sad_cost_bytes = sad_left_contiguous.total() *
                                      static_cast<size_t>(sad_num_disparities) *
                                      sizeof(cl_uint);

        ensureBuffer(impl_->context, CL_MEM_READ_ONLY, sad_image_bytes, impl_->left_buffer,
                     impl_->left_buffer_bytes, "left");
        ensureBuffer(impl_->context, CL_MEM_READ_ONLY, sad_image_bytes, impl_->right_buffer,
                     impl_->right_buffer_bytes, "right");
        ensureBuffer(impl_->context, CL_MEM_WRITE_ONLY, sad_disparity_bytes,
                     impl_->disparity_buffer, impl_->disparity_buffer_bytes, "disparity");
        if (output_confidence) {
            ensureBuffer(impl_->context, CL_MEM_WRITE_ONLY, sad_left_contiguous.total(),
                         impl_->confidence_buffer, impl_->confidence_buffer_bytes,
                         "confidence");
        }
        ensureBuffer(impl_->context, CL_MEM_READ_WRITE, sad_cost_bytes,
                     impl_->horizontal_buffer, impl_->horizontal_buffer_bytes,
                     "horizontal_volume");
        ensureBuffer(impl_->context, CL_MEM_READ_WRITE, sad_cost_bytes, impl_->cost_buffer,
                     impl_->cost_buffer_bytes, "cost_volume");

        checkCl(clEnqueueWriteBuffer(impl_->queue, impl_->left_buffer, CL_FALSE, 0,
                                     sad_image_bytes, sad_left_contiguous.ptr<uchar>(), 0,
                                     nullptr, nullptr),
                "clEnqueueWriteBuffer(left)");
        checkCl(clEnqueueWriteBuffer(impl_->queue, impl_->right_buffer, CL_FALSE, 0,
                                     sad_image_bytes, sad_right_contiguous.ptr<uchar>(), 0,
                                     nullptr, nullptr),
                "clEnqueueWriteBuffer(right)");

        int cost_arg = 0;
        checkCl(clSetKernelArg(impl_->cost_kernel, cost_arg++, sizeof(impl_->left_buffer),
                               &impl_->left_buffer),
                "clSetKernelArg(cost left)");
        checkCl(clSetKernelArg(impl_->cost_kernel, cost_arg++, sizeof(impl_->right_buffer),
                               &impl_->right_buffer),
                "clSetKernelArg(cost right)");
        checkCl(clSetKernelArg(impl_->cost_kernel, cost_arg++, sizeof(impl_->horizontal_buffer),
                               &impl_->horizontal_buffer),
                "clSetKernelArg(horizontal volume)");
        checkCl(clSetKernelArg(impl_->cost_kernel, cost_arg++, sizeof(sad_width), &sad_width),
                "clSetKernelArg(cost width)");
        checkCl(clSetKernelArg(impl_->cost_kernel, cost_arg++, sizeof(sad_height), &sad_height),
                "clSetKernelArg(cost height)");
        checkCl(clSetKernelArg(impl_->cost_kernel, cost_arg++, sizeof(sad_min_disparity),
                               &sad_min_disparity),
                "clSetKernelArg(cost min_disparity)");
        checkCl(clSetKernelArg(impl_->cost_kernel, cost_arg++, sizeof(sad_num_disparities),
                               &sad_num_disparities),
                "clSetKernelArg(cost num_disparities)");
        checkCl(clSetKernelArg(impl_->cost_kernel, cost_arg++, sizeof(sad_block_size),
                               &sad_block_size),
                "clSetKernelArg(cost block_size)");

        const size_t cost_local_size[] = {8, 4, 8};
        const size_t cost_global_size[] = {
            roundUp(static_cast<size_t>(sad_width), cost_local_size[0]),
            roundUp(static_cast<size_t>(sad_height), cost_local_size[1]),
            roundUp(static_cast<size_t>(sad_num_disparities), cost_local_size[2]),
        };
        cl_event cost_event = nullptr;
        const auto cost_wall_start = std::chrono::steady_clock::now();
        cl_int status = clEnqueueNDRangeKernel(impl_->queue, impl_->cost_kernel, 3, nullptr,
                                               cost_global_size, cost_local_size, 0, nullptr,
                                               &cost_event);
        checkCl(status, "clEnqueueNDRangeKernel(cost)");
        checkCl(clFinish(impl_->queue), "clFinish(cost)");
        const auto cost_wall_stop = std::chrono::steady_clock::now();
        const double horizontal_milliseconds =
            impl_->queue_has_profiling ? eventMilliseconds(cost_event) :
                                         std::chrono::duration<double, std::milli>(
                                             cost_wall_stop - cost_wall_start).count();

        int vertical_arg = 0;
        checkCl(clSetKernelArg(impl_->vertical_kernel, vertical_arg++,
                               sizeof(impl_->horizontal_buffer), &impl_->horizontal_buffer),
                "clSetKernelArg(vertical horizontal_volume)");
        checkCl(clSetKernelArg(impl_->vertical_kernel, vertical_arg++,
                               sizeof(impl_->cost_buffer), &impl_->cost_buffer),
                "clSetKernelArg(vertical cost_volume)");
        checkCl(clSetKernelArg(impl_->vertical_kernel, vertical_arg++, sizeof(sad_width),
                               &sad_width),
                "clSetKernelArg(vertical width)");
        checkCl(clSetKernelArg(impl_->vertical_kernel, vertical_arg++, sizeof(sad_height),
                               &sad_height),
                "clSetKernelArg(vertical height)");
        checkCl(clSetKernelArg(impl_->vertical_kernel, vertical_arg++,
                               sizeof(sad_num_disparities), &sad_num_disparities),
                "clSetKernelArg(vertical num_disparities)");
        checkCl(clSetKernelArg(impl_->vertical_kernel, vertical_arg++, sizeof(sad_block_size),
                               &sad_block_size),
                "clSetKernelArg(vertical block_size)");

        cl_event vertical_event = nullptr;
        const auto vertical_wall_start = std::chrono::steady_clock::now();
        status = clEnqueueNDRangeKernel(impl_->queue, impl_->vertical_kernel, 3, nullptr,
                                        cost_global_size, cost_local_size, 0, nullptr,
                                        &vertical_event);
        checkCl(status, "clEnqueueNDRangeKernel(vertical)");
        checkCl(clFinish(impl_->queue), "clFinish(vertical)");
        const auto vertical_wall_stop = std::chrono::steady_clock::now();
        const double vertical_milliseconds =
            impl_->queue_has_profiling ? eventMilliseconds(vertical_event) :
                                         std::chrono::duration<double, std::milli>(
                                             vertical_wall_stop - vertical_wall_start).count();

        cl_kernel active_select =
            output_confidence ? impl_->select_confidence_kernel : impl_->select_kernel;
        const std::string select_label = output_confidence ? "select_confidence" : "select";
        int select_arg = 0;
        checkCl(clSetKernelArg(active_select, select_arg++, sizeof(impl_->cost_buffer),
                               &impl_->cost_buffer),
                "clSetKernelArg(" + select_label + " cost_volume)");
        checkCl(clSetKernelArg(active_select, select_arg++,
                               sizeof(impl_->disparity_buffer), &impl_->disparity_buffer),
                "clSetKernelArg(" + select_label + " disparity)");
        if (output_confidence) {
            checkCl(clSetKernelArg(active_select, select_arg++,
                                   sizeof(impl_->confidence_buffer),
                                   &impl_->confidence_buffer),
                    "clSetKernelArg(select_confidence confidence)");
        }
        checkCl(clSetKernelArg(active_select, select_arg++, sizeof(sad_width),
                               &sad_width),
                "clSetKernelArg(" + select_label + " width)");
        checkCl(clSetKernelArg(active_select, select_arg++, sizeof(sad_height),
                               &sad_height),
                "clSetKernelArg(" + select_label + " height)");
        checkCl(clSetKernelArg(active_select, select_arg++, sizeof(sad_min_disparity),
                               &sad_min_disparity),
                "clSetKernelArg(" + select_label + " min_disparity)");
        checkCl(clSetKernelArg(active_select, select_arg++,
                               sizeof(sad_num_disparities), &sad_num_disparities),
                "clSetKernelArg(" + select_label + " num_disparities)");
        const int select_uniqueness_ratio =
            output_confidence ? std::max(0, uniqueness_ratio / 2) : uniqueness_ratio;
        checkCl(clSetKernelArg(active_select, select_arg++, sizeof(select_uniqueness_ratio),
                               &select_uniqueness_ratio),
                "clSetKernelArg(" + select_label + " uniqueness_ratio)");

        const size_t select_local_size[] = {16, 8};
        const size_t select_global_size[] = {
            roundUp(static_cast<size_t>(sad_width), select_local_size[0]),
            roundUp(static_cast<size_t>(sad_height), select_local_size[1]),
        };
        cl_event select_event = nullptr;
        const auto select_wall_start = std::chrono::steady_clock::now();
        status = clEnqueueNDRangeKernel(impl_->queue, active_select, 2, nullptr,
                                        select_global_size, select_local_size, 0, nullptr,
                                        &select_event);
        checkCl(status, "clEnqueueNDRangeKernel(" + select_label + ")");
        checkCl(clFinish(impl_->queue), "clFinish(" + select_label + ")");
        const auto select_wall_stop = std::chrono::steady_clock::now();
        const double select_ms =
            impl_->queue_has_profiling ? eventMilliseconds(select_event) :
                                         std::chrono::duration<double, std::milli>(
                                             select_wall_stop - select_wall_start).count();

        cv::Mat sad_disparity(sad_height, sad_width, CV_16S);
        status = clEnqueueReadBuffer(impl_->queue, impl_->disparity_buffer, CL_TRUE, 0,
                                     sad_disparity_bytes, sad_disparity.ptr<short>(), 0,
                                     nullptr, nullptr);
        checkCl(status, "clEnqueueReadBuffer");
        cv::Mat sad_confidence;
        if (output_confidence) {
            sad_confidence.create(sad_height, sad_width, CV_8UC1);
            status = clEnqueueReadBuffer(impl_->queue, impl_->confidence_buffer, CL_TRUE, 0,
                                         sad_confidence.total(), sad_confidence.ptr<uchar>(), 0,
                                         nullptr, nullptr);
            checkCl(status, "clEnqueueReadBuffer(confidence)");
        }
        checkCl(clFinish(impl_->queue), "clFinish");

        if (cost_event != nullptr) {
            clReleaseEvent(cost_event);
        }
        if (vertical_event != nullptr) {
            clReleaseEvent(vertical_event);
        }
        if (select_event != nullptr) {
            clReleaseEvent(select_event);
        }
        return {sad_disparity, sad_confidence,
                horizontal_milliseconds + vertical_milliseconds, select_ms};
    };

    if (impl_->backend == "sad-pyramid-roi" ||
        impl_->backend == "sad-pyramid-roi-fallback") {
        cv::Mat half_left;
        cv::Mat half_right;
        cv::resize(left_contiguous, half_left, cv::Size(width / 2, height / 2), 0.0, 0.0,
                   cv::INTER_AREA);
        cv::resize(right_contiguous, half_right, cv::Size(width / 2, height / 2), 0.0, 0.0,
                   cv::INTER_AREA);

        const int coarse_min_disparity = min_disparity / 2;
        const int coarse_num_disparities =
            std::max(16, ((std::max(16, num_disparities) / 4 + 15) / 16) * 16);
        const int coarse_block_size = std::max(3, block_size - 2);
        const bool use_fallback = impl_->backend == "sad-pyramid-roi-fallback";
        SadRun coarse = run_sad_parallel(half_left, half_right, coarse_min_disparity,
                                         coarse_num_disparities, coarse_block_size,
                                         use_fallback);

        cv::Mat initial_disparity;
        cv::resize(coarse.disparity, initial_disparity, left.size(), 0.0, 0.0,
                   cv::INTER_NEAREST);
        cv::Mat full_confidence;
        if (use_fallback) {
            cv::resize(coarse.confidence, full_confidence, left.size(), 0.0, 0.0,
                       cv::INTER_NEAREST);
        }
        const short full_invalid = static_cast<short>((min_disparity - 1) * 16);
        const short coarse_invalid = static_cast<short>((coarse_min_disparity - 1) * 16);
        for (int row = 0; row < initial_disparity.rows; ++row) {
            short* values = initial_disparity.ptr<short>(row);
            for (int col = 0; col < initial_disparity.cols; ++col) {
                values[col] = (values[col] <= coarse_invalid) ?
                    full_invalid : static_cast<short>(values[col] * 2);
            }
        }

        const size_t initial_bytes = initial_disparity.total() * sizeof(short);
        ensureBuffer(impl_->context, CL_MEM_READ_ONLY, image_bytes, impl_->left_buffer,
                     impl_->left_buffer_bytes, "left");
        ensureBuffer(impl_->context, CL_MEM_READ_ONLY, image_bytes, impl_->right_buffer,
                     impl_->right_buffer_bytes, "right");
        ensureBuffer(impl_->context, CL_MEM_READ_ONLY, initial_bytes,
                     impl_->initial_disparity_buffer,
                     impl_->initial_disparity_buffer_bytes, "initial_disparity");
        if (use_fallback) {
            ensureBuffer(impl_->context, CL_MEM_READ_ONLY, full_confidence.total(),
                         impl_->confidence_buffer, impl_->confidence_buffer_bytes,
                         "confidence");
        }
        ensureBuffer(impl_->context, CL_MEM_WRITE_ONLY, disparity_bytes,
                     impl_->disparity_buffer, impl_->disparity_buffer_bytes, "disparity");

        checkCl(clEnqueueWriteBuffer(impl_->queue, impl_->left_buffer, CL_FALSE, 0, image_bytes,
                                     left_contiguous.ptr<uchar>(), 0, nullptr, nullptr),
                "clEnqueueWriteBuffer(left)");
        checkCl(clEnqueueWriteBuffer(impl_->queue, impl_->right_buffer, CL_FALSE, 0, image_bytes,
                                     right_contiguous.ptr<uchar>(), 0, nullptr, nullptr),
                "clEnqueueWriteBuffer(right)");
        checkCl(clEnqueueWriteBuffer(impl_->queue, impl_->initial_disparity_buffer, CL_FALSE,
                                     0, initial_bytes, initial_disparity.ptr<short>(), 0,
                                     nullptr, nullptr),
                "clEnqueueWriteBuffer(initial_disparity)");
        if (use_fallback) {
            checkCl(clEnqueueWriteBuffer(impl_->queue, impl_->confidence_buffer, CL_FALSE,
                                         0, full_confidence.total(),
                                         full_confidence.ptr<uchar>(), 0, nullptr, nullptr),
                    "clEnqueueWriteBuffer(confidence)");
        }

        const int roi_radius = 2;
        cl_kernel refine_kernel =
            use_fallback ? impl_->refine_roi_fallback_kernel : impl_->refine_roi_kernel;
        const std::string refine_label = use_fallback ? "refine_fallback" : "refine";
        int refine_arg = 0;
        checkCl(clSetKernelArg(refine_kernel, refine_arg++,
                               sizeof(impl_->left_buffer), &impl_->left_buffer),
                "clSetKernelArg(" + refine_label + " left)");
        checkCl(clSetKernelArg(refine_kernel, refine_arg++,
                               sizeof(impl_->right_buffer), &impl_->right_buffer),
                "clSetKernelArg(" + refine_label + " right)");
        checkCl(clSetKernelArg(refine_kernel, refine_arg++,
                               sizeof(impl_->initial_disparity_buffer),
                               &impl_->initial_disparity_buffer),
                "clSetKernelArg(" + refine_label + " initial)");
        if (use_fallback) {
            checkCl(clSetKernelArg(refine_kernel, refine_arg++,
                                   sizeof(impl_->confidence_buffer),
                                   &impl_->confidence_buffer),
                    "clSetKernelArg(refine_fallback confidence)");
        }
        checkCl(clSetKernelArg(refine_kernel, refine_arg++,
                               sizeof(impl_->disparity_buffer), &impl_->disparity_buffer),
                "clSetKernelArg(" + refine_label + " disparity)");
        checkCl(clSetKernelArg(refine_kernel, refine_arg++, sizeof(width), &width),
                "clSetKernelArg(" + refine_label + " width)");
        checkCl(clSetKernelArg(refine_kernel, refine_arg++, sizeof(height), &height),
                "clSetKernelArg(" + refine_label + " height)");
        checkCl(clSetKernelArg(refine_kernel, refine_arg++, sizeof(min_disparity),
                               &min_disparity),
                "clSetKernelArg(" + refine_label + " min_disparity)");
        checkCl(clSetKernelArg(refine_kernel, refine_arg++,
                               sizeof(num_disparities), &num_disparities),
                "clSetKernelArg(" + refine_label + " num_disparities)");
        checkCl(clSetKernelArg(refine_kernel, refine_arg++, sizeof(block_size),
                               &block_size),
                "clSetKernelArg(" + refine_label + " block_size)");
        checkCl(clSetKernelArg(refine_kernel, refine_arg++,
                               sizeof(uniqueness_ratio), &uniqueness_ratio),
                "clSetKernelArg(" + refine_label + " uniqueness_ratio)");
        checkCl(clSetKernelArg(refine_kernel, refine_arg++, sizeof(roi_radius),
                               &roi_radius),
                "clSetKernelArg(" + refine_label + " roi_radius)");

        const size_t refine_local_size[] = {16, 8};
        const size_t refine_global_size[] = {
            roundUp(static_cast<size_t>(width), refine_local_size[0]),
            roundUp(static_cast<size_t>(height), refine_local_size[1]),
        };
        cl_event refine_event = nullptr;
        const auto refine_wall_start = std::chrono::steady_clock::now();
        cl_int status = clEnqueueNDRangeKernel(impl_->queue, refine_kernel, 2,
                                               nullptr, refine_global_size,
                                               refine_local_size, 0, nullptr, &refine_event);
        checkCl(status, "clEnqueueNDRangeKernel(" + refine_label + ")");
        checkCl(clFinish(impl_->queue), "clFinish(" + refine_label + ")");
        const auto refine_wall_stop = std::chrono::steady_clock::now();
        const double refine_milliseconds =
            impl_->queue_has_profiling ? eventMilliseconds(refine_event) :
                                         std::chrono::duration<double, std::milli>(
                                             refine_wall_stop - refine_wall_start).count();

        cv::Mat disparity(height, width, CV_16S);
        status = clEnqueueReadBuffer(impl_->queue, impl_->disparity_buffer, CL_TRUE, 0,
                                     disparity_bytes, disparity.ptr<short>(), 0, nullptr,
                                     nullptr);
        checkCl(status, "clEnqueueReadBuffer");
        checkCl(clFinish(impl_->queue), "clFinish");
        if (refine_event != nullptr) {
            clReleaseEvent(refine_event);
        }

        const double cost_milliseconds =
            coarse.cost_milliseconds + coarse.select_milliseconds;
        const double select_milliseconds = refine_milliseconds;
        return {disparity, cv::Mat(), cost_milliseconds + select_milliseconds,
                cost_milliseconds, 0.0, select_milliseconds, 0.0, impl_->backend,
                impl_->selected_device};
    }

    ensureBuffer(impl_->context, CL_MEM_READ_ONLY, image_bytes, impl_->left_buffer,
                 impl_->left_buffer_bytes, "left");
    ensureBuffer(impl_->context, CL_MEM_READ_ONLY, image_bytes, impl_->right_buffer,
                 impl_->right_buffer_bytes, "right");
    ensureBuffer(impl_->context, CL_MEM_WRITE_ONLY, disparity_bytes, impl_->disparity_buffer,
                 impl_->disparity_buffer_bytes, "disparity");

    checkCl(clEnqueueWriteBuffer(impl_->queue, impl_->left_buffer, CL_FALSE, 0, image_bytes,
                                 left_contiguous.ptr<uchar>(), 0, nullptr, nullptr),
            "clEnqueueWriteBuffer(left)");
    checkCl(clEnqueueWriteBuffer(impl_->queue, impl_->right_buffer, CL_FALSE, 0, image_bytes,
                                 right_contiguous.ptr<uchar>(), 0, nullptr, nullptr),
            "clEnqueueWriteBuffer(right)");

    double cost_milliseconds = 0.0;
    double select_milliseconds = 0.0;

    if (impl_->backend == "sad-naive" || impl_->backend == "census-parallel") {
        cl_kernel active_kernel =
            (impl_->backend == "sad-naive") ? impl_->naive_kernel : impl_->census_kernel;
        const std::string kernel_label =
            (impl_->backend == "sad-naive") ? "naive" : "census";
        int arg = 0;
        checkCl(clSetKernelArg(active_kernel, arg++, sizeof(impl_->left_buffer),
                               &impl_->left_buffer),
                "clSetKernelArg(" + kernel_label + " left)");
        checkCl(clSetKernelArg(active_kernel, arg++, sizeof(impl_->right_buffer),
                               &impl_->right_buffer),
                "clSetKernelArg(" + kernel_label + " right)");
        checkCl(clSetKernelArg(active_kernel, arg++, sizeof(impl_->disparity_buffer),
                               &impl_->disparity_buffer),
                "clSetKernelArg(" + kernel_label + " disparity)");
        checkCl(clSetKernelArg(active_kernel, arg++, sizeof(width), &width),
                "clSetKernelArg(" + kernel_label + " width)");
        checkCl(clSetKernelArg(active_kernel, arg++, sizeof(height), &height),
                "clSetKernelArg(" + kernel_label + " height)");
        checkCl(clSetKernelArg(active_kernel, arg++, sizeof(min_disparity),
                               &min_disparity),
                "clSetKernelArg(" + kernel_label + " min_disparity)");
        checkCl(clSetKernelArg(active_kernel, arg++, sizeof(num_disparities),
                               &num_disparities),
                "clSetKernelArg(" + kernel_label + " num_disparities)");
        checkCl(clSetKernelArg(active_kernel, arg++, sizeof(block_size), &block_size),
                "clSetKernelArg(" + kernel_label + " block_size)");
        checkCl(clSetKernelArg(active_kernel, arg++, sizeof(uniqueness_ratio),
                               &uniqueness_ratio),
                "clSetKernelArg(" + kernel_label + " uniqueness_ratio)");

        const size_t local_size[] = {16, 8};
        const size_t global_size[] = {
            roundUp(static_cast<size_t>(width), local_size[0]),
            roundUp(static_cast<size_t>(height), local_size[1]),
        };
        cl_event kernel_event = nullptr;
        const auto wall_start = std::chrono::steady_clock::now();
        cl_int status = clEnqueueNDRangeKernel(impl_->queue, active_kernel, 2, nullptr,
                                               global_size, local_size, 0, nullptr,
                                               &kernel_event);
        checkCl(status, "clEnqueueNDRangeKernel(" + kernel_label + ")");
        checkCl(clFinish(impl_->queue), "clFinish");
        const auto wall_stop = std::chrono::steady_clock::now();
        cost_milliseconds =
            impl_->queue_has_profiling ? eventMilliseconds(kernel_event) :
                                         std::chrono::duration<double, std::milli>(
                                             wall_stop - wall_start).count();
        if (kernel_event != nullptr) {
            clReleaseEvent(kernel_event);
        }
    } else if (impl_->backend == "sad-tile") {
        const size_t cost_bytes = left_contiguous.total() *
                                  static_cast<size_t>(num_disparities) * sizeof(cl_uint);
        ensureBuffer(impl_->context, CL_MEM_READ_WRITE, cost_bytes, impl_->cost_buffer,
                     impl_->cost_buffer_bytes, "cost_volume");

        const size_t tile_local_size[] = {16, 8, 1};
        const int radius = block_size / 2;
        const size_t tile_bytes =
            (tile_local_size[0] + static_cast<size_t>(2 * radius)) *
            (tile_local_size[1] + static_cast<size_t>(2 * radius)) * sizeof(cl_uchar);
        int cost_arg = 0;
        checkCl(clSetKernelArg(impl_->tile_cost_kernel, cost_arg++,
                               sizeof(impl_->left_buffer), &impl_->left_buffer),
                "clSetKernelArg(tile left)");
        checkCl(clSetKernelArg(impl_->tile_cost_kernel, cost_arg++,
                               sizeof(impl_->right_buffer), &impl_->right_buffer),
                "clSetKernelArg(tile right)");
        checkCl(clSetKernelArg(impl_->tile_cost_kernel, cost_arg++,
                               sizeof(impl_->cost_buffer), &impl_->cost_buffer),
                "clSetKernelArg(tile cost_volume)");
        checkCl(clSetKernelArg(impl_->tile_cost_kernel, cost_arg++, tile_bytes, nullptr),
                "clSetKernelArg(tile left_local)");
        checkCl(clSetKernelArg(impl_->tile_cost_kernel, cost_arg++, tile_bytes, nullptr),
                "clSetKernelArg(tile right_local)");
        checkCl(clSetKernelArg(impl_->tile_cost_kernel, cost_arg++, sizeof(width), &width),
                "clSetKernelArg(tile width)");
        checkCl(clSetKernelArg(impl_->tile_cost_kernel, cost_arg++, sizeof(height), &height),
                "clSetKernelArg(tile height)");
        checkCl(clSetKernelArg(impl_->tile_cost_kernel, cost_arg++, sizeof(min_disparity),
                               &min_disparity),
                "clSetKernelArg(tile min_disparity)");
        checkCl(clSetKernelArg(impl_->tile_cost_kernel, cost_arg++, sizeof(num_disparities),
                               &num_disparities),
                "clSetKernelArg(tile num_disparities)");
        checkCl(clSetKernelArg(impl_->tile_cost_kernel, cost_arg++, sizeof(block_size),
                               &block_size),
                "clSetKernelArg(tile block_size)");

        const size_t tile_global_size[] = {
            roundUp(static_cast<size_t>(width), tile_local_size[0]),
            roundUp(static_cast<size_t>(height), tile_local_size[1]),
            static_cast<size_t>(num_disparities),
        };
        cl_event cost_event = nullptr;
        const auto cost_wall_start = std::chrono::steady_clock::now();
        cl_int status = clEnqueueNDRangeKernel(impl_->queue, impl_->tile_cost_kernel, 3,
                                               nullptr, tile_global_size, tile_local_size,
                                               0, nullptr, &cost_event);
        checkCl(status, "clEnqueueNDRangeKernel(tile)");
        checkCl(clFinish(impl_->queue), "clFinish(tile)");
        const auto cost_wall_stop = std::chrono::steady_clock::now();
        cost_milliseconds =
            impl_->queue_has_profiling ? eventMilliseconds(cost_event) :
                                         std::chrono::duration<double, std::milli>(
                                             cost_wall_stop - cost_wall_start).count();

        int select_arg = 0;
        checkCl(clSetKernelArg(impl_->select_kernel, select_arg++, sizeof(impl_->cost_buffer),
                               &impl_->cost_buffer),
                "clSetKernelArg(select cost_volume)");
        checkCl(clSetKernelArg(impl_->select_kernel, select_arg++,
                               sizeof(impl_->disparity_buffer), &impl_->disparity_buffer),
                "clSetKernelArg(select disparity)");
        checkCl(clSetKernelArg(impl_->select_kernel, select_arg++, sizeof(width), &width),
                "clSetKernelArg(select width)");
        checkCl(clSetKernelArg(impl_->select_kernel, select_arg++, sizeof(height), &height),
                "clSetKernelArg(select height)");
        checkCl(clSetKernelArg(impl_->select_kernel, select_arg++, sizeof(min_disparity),
                               &min_disparity),
                "clSetKernelArg(select min_disparity)");
        checkCl(clSetKernelArg(impl_->select_kernel, select_arg++, sizeof(num_disparities),
                               &num_disparities),
                "clSetKernelArg(select num_disparities)");
        checkCl(clSetKernelArg(impl_->select_kernel, select_arg++, sizeof(uniqueness_ratio),
                               &uniqueness_ratio),
                "clSetKernelArg(select uniqueness_ratio)");

        const size_t select_local_size[] = {16, 8};
        const size_t select_global_size[] = {
            roundUp(static_cast<size_t>(width), select_local_size[0]),
            roundUp(static_cast<size_t>(height), select_local_size[1]),
        };
        cl_event select_event = nullptr;
        const auto select_wall_start = std::chrono::steady_clock::now();
        status = clEnqueueNDRangeKernel(impl_->queue, impl_->select_kernel, 2, nullptr,
                                        select_global_size, select_local_size, 0, nullptr,
                                        &select_event);
        checkCl(status, "clEnqueueNDRangeKernel(select)");
        checkCl(clFinish(impl_->queue), "clFinish(select)");
        const auto select_wall_stop = std::chrono::steady_clock::now();
        select_milliseconds =
            impl_->queue_has_profiling ? eventMilliseconds(select_event) :
                                         std::chrono::duration<double, std::milli>(
                                             select_wall_stop - select_wall_start).count();
        if (cost_event != nullptr) {
            clReleaseEvent(cost_event);
        }
        if (select_event != nullptr) {
            clReleaseEvent(select_event);
        }
    } else {
        const size_t cost_bytes = left_contiguous.total() *
                                  static_cast<size_t>(num_disparities) * sizeof(cl_uint);
        ensureBuffer(impl_->context, CL_MEM_READ_WRITE, cost_bytes, impl_->horizontal_buffer,
                     impl_->horizontal_buffer_bytes, "horizontal_volume");
        ensureBuffer(impl_->context, CL_MEM_READ_WRITE, cost_bytes, impl_->cost_buffer,
                     impl_->cost_buffer_bytes, "cost_volume");

        int cost_arg = 0;
        checkCl(clSetKernelArg(impl_->cost_kernel, cost_arg++, sizeof(impl_->left_buffer),
                               &impl_->left_buffer),
                "clSetKernelArg(cost left)");
        checkCl(clSetKernelArg(impl_->cost_kernel, cost_arg++, sizeof(impl_->right_buffer),
                               &impl_->right_buffer),
                "clSetKernelArg(cost right)");
        checkCl(clSetKernelArg(impl_->cost_kernel, cost_arg++, sizeof(impl_->horizontal_buffer),
                               &impl_->horizontal_buffer),
                "clSetKernelArg(horizontal volume)");
        checkCl(clSetKernelArg(impl_->cost_kernel, cost_arg++, sizeof(width), &width),
                "clSetKernelArg(cost width)");
        checkCl(clSetKernelArg(impl_->cost_kernel, cost_arg++, sizeof(height), &height),
                "clSetKernelArg(cost height)");
        checkCl(clSetKernelArg(impl_->cost_kernel, cost_arg++, sizeof(min_disparity),
                               &min_disparity),
                "clSetKernelArg(cost min_disparity)");
        checkCl(clSetKernelArg(impl_->cost_kernel, cost_arg++, sizeof(num_disparities),
                               &num_disparities),
                "clSetKernelArg(cost num_disparities)");
        checkCl(clSetKernelArg(impl_->cost_kernel, cost_arg++, sizeof(block_size),
                               &block_size),
                "clSetKernelArg(cost block_size)");

        const size_t cost_local_size[] = {8, 4, 8};
        const size_t cost_global_size[] = {
            roundUp(static_cast<size_t>(width), cost_local_size[0]),
            roundUp(static_cast<size_t>(height), cost_local_size[1]),
            roundUp(static_cast<size_t>(num_disparities), cost_local_size[2]),
        };
        cl_event cost_event = nullptr;
        const auto cost_wall_start = std::chrono::steady_clock::now();
        cl_int status = clEnqueueNDRangeKernel(impl_->queue, impl_->cost_kernel, 3, nullptr,
                                               cost_global_size, cost_local_size, 0, nullptr,
                                               &cost_event);
        checkCl(status, "clEnqueueNDRangeKernel(cost)");
        checkCl(clFinish(impl_->queue), "clFinish(cost)");
        const auto cost_wall_stop = std::chrono::steady_clock::now();
        const double horizontal_milliseconds =
            impl_->queue_has_profiling ? eventMilliseconds(cost_event) :
                                         std::chrono::duration<double, std::milli>(
                                             cost_wall_stop - cost_wall_start).count();

        int vertical_arg = 0;
        checkCl(clSetKernelArg(impl_->vertical_kernel, vertical_arg++,
                               sizeof(impl_->horizontal_buffer), &impl_->horizontal_buffer),
                "clSetKernelArg(vertical horizontal_volume)");
        checkCl(clSetKernelArg(impl_->vertical_kernel, vertical_arg++,
                               sizeof(impl_->cost_buffer), &impl_->cost_buffer),
                "clSetKernelArg(vertical cost_volume)");
        checkCl(clSetKernelArg(impl_->vertical_kernel, vertical_arg++, sizeof(width), &width),
                "clSetKernelArg(vertical width)");
        checkCl(clSetKernelArg(impl_->vertical_kernel, vertical_arg++, sizeof(height), &height),
                "clSetKernelArg(vertical height)");
        checkCl(clSetKernelArg(impl_->vertical_kernel, vertical_arg++,
                               sizeof(num_disparities), &num_disparities),
                "clSetKernelArg(vertical num_disparities)");
        checkCl(clSetKernelArg(impl_->vertical_kernel, vertical_arg++, sizeof(block_size),
                               &block_size),
                "clSetKernelArg(vertical block_size)");

        cl_event vertical_event = nullptr;
        const auto vertical_wall_start = std::chrono::steady_clock::now();
        status = clEnqueueNDRangeKernel(impl_->queue, impl_->vertical_kernel, 3, nullptr,
                                        cost_global_size, cost_local_size, 0, nullptr,
                                        &vertical_event);
        checkCl(status, "clEnqueueNDRangeKernel(vertical)");
        checkCl(clFinish(impl_->queue), "clFinish(vertical)");
        const auto vertical_wall_stop = std::chrono::steady_clock::now();
        const double vertical_milliseconds =
            impl_->queue_has_profiling ? eventMilliseconds(vertical_event) :
                                         std::chrono::duration<double, std::milli>(
                                             vertical_wall_stop - vertical_wall_start).count();
        cost_milliseconds = horizontal_milliseconds + vertical_milliseconds;

        cl_mem select_cost_buffer = impl_->cost_buffer;
        cl_event sgm2_event = nullptr;
        if (impl_->backend == "sad-sgm2") {
            const int p1 = impl_->parameters.p1.value_or(
                8 * impl_->parameters.block_size * impl_->parameters.block_size);
            const int p2 = impl_->parameters.p2.value_or(
                32 * impl_->parameters.block_size * impl_->parameters.block_size);
            int sgm2_arg = 0;
            checkCl(clSetKernelArg(impl_->sgm2_kernel, sgm2_arg++,
                                   sizeof(impl_->cost_buffer), &impl_->cost_buffer),
                    "clSetKernelArg(sgm2 cost_volume)");
            checkCl(clSetKernelArg(impl_->sgm2_kernel, sgm2_arg++,
                                   sizeof(impl_->horizontal_buffer), &impl_->horizontal_buffer),
                    "clSetKernelArg(sgm2 aggregate_volume)");
            checkCl(clSetKernelArg(impl_->sgm2_kernel, sgm2_arg++, sizeof(width), &width),
                    "clSetKernelArg(sgm2 width)");
            checkCl(clSetKernelArg(impl_->sgm2_kernel, sgm2_arg++, sizeof(height), &height),
                    "clSetKernelArg(sgm2 height)");
            checkCl(clSetKernelArg(impl_->sgm2_kernel, sgm2_arg++,
                                   sizeof(num_disparities), &num_disparities),
                    "clSetKernelArg(sgm2 num_disparities)");
            checkCl(clSetKernelArg(impl_->sgm2_kernel, sgm2_arg++, sizeof(p1), &p1),
                    "clSetKernelArg(sgm2 p1)");
            checkCl(clSetKernelArg(impl_->sgm2_kernel, sgm2_arg++, sizeof(p2), &p2),
                    "clSetKernelArg(sgm2 p2)");

            const size_t sgm2_global_size[] = {static_cast<size_t>(height)};
            const auto sgm2_wall_start = std::chrono::steady_clock::now();
            status = clEnqueueNDRangeKernel(impl_->queue, impl_->sgm2_kernel, 1, nullptr,
                                            sgm2_global_size, nullptr, 0, nullptr,
                                            &sgm2_event);
            checkCl(status, "clEnqueueNDRangeKernel(sgm2)");
            checkCl(clFinish(impl_->queue), "clFinish(sgm2)");
            const auto sgm2_wall_stop = std::chrono::steady_clock::now();
            cost_milliseconds +=
                impl_->queue_has_profiling ? eventMilliseconds(sgm2_event) :
                                             std::chrono::duration<double, std::milli>(
                                                 sgm2_wall_stop - sgm2_wall_start).count();
            select_cost_buffer = impl_->horizontal_buffer;
        }

        int select_arg = 0;
        checkCl(clSetKernelArg(impl_->select_kernel, select_arg++, sizeof(select_cost_buffer),
                               &select_cost_buffer),
                "clSetKernelArg(select cost_volume)");
        checkCl(clSetKernelArg(impl_->select_kernel, select_arg++,
                               sizeof(impl_->disparity_buffer), &impl_->disparity_buffer),
                "clSetKernelArg(select disparity)");
        checkCl(clSetKernelArg(impl_->select_kernel, select_arg++, sizeof(width), &width),
                "clSetKernelArg(select width)");
        checkCl(clSetKernelArg(impl_->select_kernel, select_arg++, sizeof(height), &height),
                "clSetKernelArg(select height)");
        checkCl(clSetKernelArg(impl_->select_kernel, select_arg++, sizeof(min_disparity),
                               &min_disparity),
                "clSetKernelArg(select min_disparity)");
        checkCl(clSetKernelArg(impl_->select_kernel, select_arg++, sizeof(num_disparities),
                               &num_disparities),
                "clSetKernelArg(select num_disparities)");
        checkCl(clSetKernelArg(impl_->select_kernel, select_arg++, sizeof(uniqueness_ratio),
                               &uniqueness_ratio),
                "clSetKernelArg(select uniqueness_ratio)");

        const size_t select_local_size[] = {16, 8};
        const size_t select_global_size[] = {
            roundUp(static_cast<size_t>(width), select_local_size[0]),
            roundUp(static_cast<size_t>(height), select_local_size[1]),
        };
        cl_event select_event = nullptr;
        const auto select_wall_start = std::chrono::steady_clock::now();
        status = clEnqueueNDRangeKernel(impl_->queue, impl_->select_kernel, 2, nullptr,
                                        select_global_size, select_local_size, 0, nullptr,
                                        &select_event);
        checkCl(status, "clEnqueueNDRangeKernel(select)");
        checkCl(clFinish(impl_->queue), "clFinish(select)");
        const auto select_wall_stop = std::chrono::steady_clock::now();
        select_milliseconds =
            impl_->queue_has_profiling ? eventMilliseconds(select_event) :
                                         std::chrono::duration<double, std::milli>(
                                             select_wall_stop - select_wall_start).count();
        if (cost_event != nullptr) {
            clReleaseEvent(cost_event);
        }
        if (vertical_event != nullptr) {
            clReleaseEvent(vertical_event);
        }
        if (sgm2_event != nullptr) {
            clReleaseEvent(sgm2_event);
        }
        if (select_event != nullptr) {
            clReleaseEvent(select_event);
        }
    }

    cv::Mat disparity(height, width, CV_16S);
    cl_int status = clEnqueueReadBuffer(impl_->queue, impl_->disparity_buffer, CL_TRUE, 0,
                                 disparity_bytes,
                                 disparity.ptr<short>(), 0, nullptr, nullptr);
    checkCl(status, "clEnqueueReadBuffer");
    checkCl(clFinish(impl_->queue), "clFinish");

    const double milliseconds = cost_milliseconds + select_milliseconds;
    return {disparity, cv::Mat(), milliseconds, cost_milliseconds, 0.0,
            select_milliseconds, 0.0, impl_->backend, impl_->selected_device};
#else
    (void)left;
    (void)right;
    throw std::runtime_error("OpenCL support was not available at build time");
#endif
}

}  // namespace sgbm_app
