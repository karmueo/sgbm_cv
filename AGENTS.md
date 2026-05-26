# Repository Guidelines

## 项目结构与模块组织

本仓库是基于 OpenCV `StereoSGBM` 的 C++17 双目视差项目。核心实现位于 `src/`，公共头文件位于 `include/sgbm_app/`，两者按功能对应，例如命令行解析、camchain 读取、批处理 pipeline、V4L2 实时处理等。测试入口是 `tests/unit_tests.cpp`，测试用 YAML 放在 `tests/fixtures/`。示例图像位于 `Examples/data/<sample>/`，每个样本通常包含 `left.png`、`right.png` 和可选 `ground.png`。根目录 `stereo-camchain.yaml` 是默认双目标定配置。`build/`、`tmp/`、`Examples/stereo` 属于本地生成或数据目录，不应提交。

## 构建、测试与开发命令

- `cmake -S . -B build`：生成 CMake 构建目录。
- `cmake --build build -j`：编译静态库、批处理程序和 V4L2 viewer。
- `ctest --test-dir build --output-on-failure`：运行全部 CTest 测试并显示失败输出。
- `./build/stereo_sgbm_3way --help`：查看离线批处理参数。
- `./build/stereo_sgbm_3way --input Examples/data --output build/disparities-data`：使用内置样本生成视差图。

## 代码风格与命名约定

使用 C++17、4 空格缩进，并保持 `CMAKE_CXX_EXTENSIONS OFF` 兼容性。项目代码放在 `sgbm_app` 命名空间内。函数、变量、文件名和结构体字段使用 `snake_case`；类和结构体使用 PascalCase；命令行参数使用短横线风格，例如 `--num-disparities`。公共头文件保留简洁的 Doxygen 风格注释，说明用途、参数和返回值。

## 测试指南

测试以 CTest 驱动，包含断言式 C++ 单元测试和 `CMakeLists.txt` 中定义的 smoke tests。新增解析逻辑、校验规则、图像处理路径或错误提示时，应在 `tests/unit_tests.cpp` 添加聚焦测试；涉及可执行程序行为时，补充 CTest smoke case。测试函数命名采用 `test...`，错误路径应断言具体错误片段。

## 提交与 Pull Request 指南

现有历史使用简短、祈使式中文提交信息，例如“新增V4L2实时SGBM处理与查看支持”。提交应聚焦单一主题，避免混入本地配置或生成文件。PR 需要包含变更摘要、测试命令及结果；关联 issue 时写明编号；涉及图像输出或 viewer 行为时，附截图、输出路径或设备说明。

## 安全与配置提示

不要提交本机 V4L2 设备路径、私有标定数据、大型数据集、生成的视差图、构建产物或个人 `.vscode` 配置。需要新增样例数据时，优先使用小型、可复现的图像，并在 README 或测试中说明来源和用途。

## 其他说明

在复杂任务，计划规划之前如果有不明确的地方先进行讨论，和我确认之后再做修改。
所有回答用中文。