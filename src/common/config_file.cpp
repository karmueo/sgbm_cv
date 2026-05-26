/**
 * @file config_file.cpp
 * @brief YAML 配置文件解析辅助工具实现。
 */

#include "sgbm_app/common/config_file.hpp"

#include <algorithm>
#include <fstream>
#include <ostream>
#include <sstream>
#include <stdexcept>

namespace sgbm_app {
namespace {

bool contains(const std::vector<std::string>& values, const std::string& value) {
    return std::find(values.begin(), values.end(), value) != values.end();
}

std::string configFieldName(const std::string& section_name, const std::string& field_name) {
    return section_name + "." + field_name;
}

std::string readConfigFileText(const std::string& config_path) {
    std::ifstream input(config_path);
    if (!input) {
        throw std::runtime_error("failed to read config: " + config_path);
    }

    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

bool hasOpenCvYamlHeader(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    return first != std::string::npos && text.compare(first, 5, "%YAML") == 0;
}

}  // namespace

cv::FileStorage openConfigStorage(const std::string& config_path) {
    std::string config_text = readConfigFileText(config_path);
    if (!hasOpenCvYamlHeader(config_text)) {
        config_text = "%YAML:1.0\n" + config_text;
    }

    try {
        cv::FileStorage storage(config_text, cv::FileStorage::READ | cv::FileStorage::MEMORY);
        if (!storage.isOpened()) {
            throw std::runtime_error("failed to parse config: " + config_path);
        }
        return storage;
    } catch (const cv::Exception&) {
        throw std::runtime_error("failed to parse config: " + config_path);
    }
}

void rejectUnknownFields(const cv::FileNode& section,
                         const std::string& section_name,
                         const std::vector<std::string>& allowed_fields) {
    if (section.empty()) {
        return;
    }
    if (!section.isMap()) {
        throw std::runtime_error("config section " + section_name + " must be a map");
    }

    for (auto it = section.begin(); it != section.end(); ++it) {
        const std::string field = (*it).name();
        if (!contains(allowed_fields, field)) {
            throw std::runtime_error("unknown config field: " + section_name + "." + field);
        }
    }
}

std::string readConfigString(const cv::FileNode& section,
                             const std::string& section_name,
                             const std::string& field_name) {
    const cv::FileNode field = section[field_name];
    const std::string full_name = configFieldName(section_name, field_name);
    if (!field.isString()) {
        throw std::runtime_error("config field " + full_name + " must be a string");
    }

    std::string value;
    field >> value;
    return value;
}

int readConfigInteger(const cv::FileNode& section,
                      const std::string& section_name,
                      const std::string& field_name) {
    const cv::FileNode field = section[field_name];
    const std::string full_name = configFieldName(section_name, field_name);
    if (!field.isInt()) {
        throw std::runtime_error("config field " + full_name + " must be an integer");
    }
    return static_cast<int>(field);
}

double readConfigDouble(const cv::FileNode& section,
                        const std::string& section_name,
                        const std::string& field_name) {
    const cv::FileNode field = section[field_name];
    const std::string full_name = configFieldName(section_name, field_name);
    if (!field.isInt() && !field.isReal()) {
        throw std::runtime_error("config field " + full_name + " must be numeric");
    }
    return static_cast<double>(field);
}

bool readConfigBool(const cv::FileNode& section,
                    const std::string& section_name,
                    const std::string& field_name) {
    const cv::FileNode field = section[field_name];
    const std::string full_name = configFieldName(section_name, field_name);
    if (field.isInt()) {
        return static_cast<int>(field) != 0;
    }
    if (field.isString()) {
        std::string value;
        field >> value;
        if (value == "true" || value == "1") {
            return true;
        }
        if (value == "false" || value == "0") {
            return false;
        }
    }
    throw std::runtime_error("config field " + full_name + " must be boolean");
}

std::string resolveConfigPath(const std::filesystem::path& config_dir, const std::string& value) {
    if (value.empty()) {
        return value;
    }

    const std::filesystem::path path(value);
    if (path.is_absolute()) {
        return path.string();
    }
    return (config_dir / path).lexically_normal().string();
}

}  // namespace sgbm_app
