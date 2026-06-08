# StereoSGBM 双目视差应用

这是一个基于 OpenCV `StereoSGBM` 的 C++ 双目视差项目。仓库包含四个可执行程序：

- `stereo_sgbm_3way`：离线批处理左右图，生成彩色视差图、可选校正图和 PLY 点云。
- `stereo_sgbm_opencl`：OpenCL 加速可行性程序，复用离线批处理输入输出流程，并支持和 OpenCV `StereoSGBM` 做速度、误差对比。
- `v4l2_mjpeg_viewer`：打开 V4L2 MJPEG 摄像头并预览，可选使用 camchain 做实时双目校正。
- `v4l2_sgbm_viewer`：打开 V4L2 MJPEG 双目流，实时校正、计算并显示 SGBM 视差图，可选保存当前帧结果。

默认 SGBM 模式是 OpenCV `MODE_SGBM_3WAY`，适合实时或接近实时场景。

## 数据目录

示例数据放在 `Examples/` 下。`Examples/stereo` 使用单目录多索引布局，每组数据按索引包含一张左目图和一张右目图：

```text
Examples/stereo/left_0000.png
Examples/stereo/right_0000.png
Examples/stereo/left_0001.png
Examples/stereo/right_0001.png
```

`Examples/stereo` 中的图片是原始左右图，分辨率为 `1920x1080`。对应标定参数放在根目录 `stereo-camchain.yaml`。对这组原始图像运行离线 SGBM 时，应传入 `--camchain stereo-camchain.yaml`。

`Examples/data` 使用样本子目录布局，每个子目录包含一组已配对图像：

```text
Examples/data/kitti/left.png
Examples/data/kitti/right.png
Examples/data/kitti/ground.png
Examples/data/teddy/left.png
Examples/data/teddy/right.png
Examples/data/teddy/ground.png
```

离线输入目录支持两种读取方式：

- 单目录多索引：图片文件名为 `left_<index>.<ext>` 或 `right_<index>.<ext>`，例如 `left_0000.png` 和 `right_0000.png`。程序按相同索引配对。
- 样本目录：输入可以是 `Examples/data`，程序读取其一级子目录；也可以直接输入 `Examples/data/kitti`。每个样本目录中读取 `left.<ext>` 和 `right.<ext>`，`ground.<ext>` 会被忽略。

## 编译

依赖：

- CMake
- C++17 编译器
- OpenCV，至少需要 `core`、`imgcodecs`、`imgproc`、`calib3d`
- OpenCL 头文件和 ICD loader，用于构建 `stereo_sgbm_opencl`

如果需要使用 `--wls-filter`，还需要安装 OpenCV contrib 中的 `ximgproc` 模块。Ubuntu / Armbian 可使用：

```bash
sudo apt update
sudo apt install libopencv-contrib-dev
```

安装后可用下面的命令确认当前 OpenCV 是否包含 `ximgproc`：

```bash
pkg-config --libs opencv4 | tr ' ' '\n' | grep ximgproc
```

点云输出不需要额外安装 PCL、Open3D 或其他点云库；程序使用 OpenCV `calib3d` 生成通用 ASCII PLY 文件。若要查看 `point_cloud_<index>.ply`，可使用 CloudCompare、MeshLab 或 Open3D 等外部工具，这些工具不是编译本项目的必需依赖。

在 RK3576 Panfrost/Rusticl 环境中测试 OpenCL GPU 时，需要让 Rusticl 暴露 Panfrost 设备：

```bash
export RUSTICL_ENABLE=panfrost
```

编译命令：

```bash
cmake -S . -B build
cmake --build build -j
```

运行测试：

```bash
ctest --test-dir build --output-on-failure
```

编译完成后会在 `build/` 下生成以下可执行程序：

```text
build/stereo_sgbm_3way
build/stereo_sgbm_opencl
build/v4l2_mjpeg_viewer
build/v4l2_sgbm_viewer
```

## stereo_sgbm_3way

`stereo_sgbm_3way` 是离线批处理视差图程序。它读取左右图像目录，按索引或样本目录配对，批量生成彩色视差图。未传 `--camchain` 时，程序假设输入图像已经完成双目标定和极线校正；传入 `--camchain` 后，会先对原始左右图做去畸变和极线校正。

### 基本运行

对仓库自带的 `Examples/stereo` 原始左右图，推荐带上 camchain：

```bash
./build/stereo_sgbm_3way \
  --input Examples/stereo \
  --camchain stereo-camchain.yaml \
  --output build/disparities
```

如果输入图片已经完成双目标定和极线校正，可以不传 `--camchain`：

```bash
./build/stereo_sgbm_3way \
  --input path/to/rectified_stereo_images \
  --output build/disparities
```

仓库自带的 `Examples/data` 可直接批量运行，不需要 camchain：

```bash
./build/stereo_sgbm_3way \
  --input Examples/data \
  --output build/disparities-data
```

也可以只处理其中一个样本：

```bash
./build/stereo_sgbm_3way \
  --input Examples/data/kitti \
  --output build/disparities-kitti
```

### 使用配置文件

`stereo_sgbm_3way` 也支持通过 YAML 配置文件启动：

```bash
./build/stereo_sgbm_3way --config config/stereo-sgbm-3way.yml
```

仓库提供的默认配置文件是 `config/stereo-sgbm-3way.yml`。配置文件使用 `batch`、`output` 和 `sgbm` 三组字段。配置里的 `batch.input`、`batch.camchain` 和 `output.dir` 如果是相对路径，会按配置文件所在目录解析；命令行参数仍按当前工作目录解析。配置文件和命令行同时设置同一参数时，以命令行参数为准。

```yaml
batch:
  input: ../Examples/stereo
  camchain: ../stereo-camchain.yaml

output:
  dir: ../build/disparities
  save_rectified_pairs: true
  save_point_clouds: false
  point_cloud_min_depth: 0.0
  point_cloud_max_depth: 5.0
  point_cloud_edge_margin: 2
  point_cloud_min_component_area: 64

sgbm:
  mode: 3way
  min_disparity: 0
  num_disparities: 64
  block_size: 5
  p1: 200
  p2: 800
  uniqueness_ratio: 10
  speckle_window_size: 100
  speckle_range: 2
  disp12_max_diff: 1
  pre_filter_cap: 31
  median_blur: 0
  scale: 0.25
  wls_filter:
    enabled: false
    lambda: 8000
    sigma_color: 1.5
```

程序会输出：

- 输入目录和输出目录
- 配对数量
- 输入图像尺寸
- 是否启用校正及 camchain 路径
- SGBM 参数
- 平均耗时、FPS、最小/最大耗时
- 输出目录中的彩色 8-bit 视差图，例如 `disparity_0000.png`
- 若启用 `--save-rectified-pairs`，额外输出 `rectified_pair_<index>.png`
- 若启用 `--save-point-clouds`，额外输出 `point_cloud_<index>.ply`

### 完整示例

```bash
./build/stereo_sgbm_3way \
  --input Examples/stereo \
  --camchain stereo-camchain.yaml \
  --output build/disparities \
  --mode 3way \
  --num-disparities 64 \
  --block-size 5 \
  --p1 200 \
  --p2 800 \
  --uniqueness-ratio 12 \
  --speckle-window-size 100 \
  --speckle-range 2 \
  --disp12-max-diff 1 \
  --median-blur 3 \
  --scale 0.25 \
  --save-rectified-pairs \
  --save-point-clouds \
  --wls-filter \
  --wls-lambda 8000 \
  --wls-sigma-color 1.5 \
  --point-cloud-min-depth 0 \
  --point-cloud-max-depth 5 \
  --point-cloud-edge-margin 2 \
  --point-cloud-min-component-area 64
```

点云调试时可以先保存校正图，检查左右图极线是否对齐，再从下面这组偏保守参数开始调：

```bash
./build/stereo_sgbm_3way \
  --input Examples/new \
  --camchain stereo-camchain.yaml \
  --output build/disparities-clean \
  --mode 3way \
  --scale 0.5 \
  --num-disparities 128 \
  --block-size 7 \
  --uniqueness-ratio 15 \
  --speckle-window-size 200 \
  --speckle-range 1 \
  --disp12-max-diff 1 \
  --median-blur 3 \
  --save-rectified-pairs \
  --save-point-clouds \
  --wls-filter \
  --point-cloud-min-depth 0.2 \
  --point-cloud-max-depth 5 \
  --point-cloud-edge-margin 4 \
  --point-cloud-min-component-area 128
```

如果构建环境没有 OpenCV `ximgproc`，去掉 `--wls-filter` 及 WLS 参数即可；其他点云过滤仍然可用。

### 参数说明

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--config PATH` | 空 | 可选。读取 YAML 配置文件；命令行参数会覆盖配置文件中的同名字段。 |
| `--input PATH` | `Examples/stereo` | 输入图片目录。支持 `left_<index>` / `right_<index>` 单目录多索引布局，也支持 `Examples/data/<sample>/left.png` / `right.png` 样本目录布局。 |
| `--output PATH` | `disparities` | 输出目录。生成 `disparity_<index>.png` 形式的彩色 8-bit 视差图；样本目录布局使用样本名作为 `<index>`。 |
| `--camchain PATH` | 空 | 可选。Kalibr camchain 标定文件路径；传入后先对原始左右图做去畸变和极线校正。当前支持 `pinhole` + `radtan`。 |
| `--mode NAME` | `3way` | SGBM 模式，可选 `sgbm`、`3way`、`hh`、`hh4`。 |
| `--min-disparity N` | `0` | 最小视差。多数校正后的双目图像使用 `0`。 |
| `--num-disparities N` | `64` | 视差搜索范围，必须是 16 的正整数倍。 |
| `--block-size N` | `5` | 匹配窗口大小，必须是大于等于 3 的奇数。 |
| `--p1 N` | `8 * blockSize^2` | 视差小变化的平滑惩罚项。 |
| `--p2 N` | `32 * blockSize^2` | 视差大变化的平滑惩罚项，通常应大于或等于 `P1`。 |
| `--uniqueness-ratio N` | `10` | 唯一性检查阈值，值越大匹配越严格。 |
| `--speckle-window-size N` | `100` | 小连通噪声区域过滤窗口大小，设为 `0` 可关闭。 |
| `--speckle-range N` | `2` | speckle 滤波允许的视差变化范围。 |
| `--disp12-max-diff N` | `1` | 左右一致性检查阈值，越小越严格。 |
| `--pre-filter-cap N` | `31` | 预滤波截断值，影响输入梯度范围。 |
| `--median-blur N` | `0` | 对最终视差图做中值滤波。`0` 关闭；启用时必须是大于等于 3 的奇数。 |
| `--scale FLOAT` | `0.25` | 对参与 SGBM 的左右图做等比缩放。若启用 `--camchain`，缩放发生在校正之后。取值范围为 `> 0` 且 `<= 1.0`。默认会把 `1920x1080` 缩到 `480x270`。 |
| `--save-rectified-pairs` | 关闭 | 保存校正后的左右图拼接结果，文件名为 `rectified_pair_<index>.png`。保存发生在 `--scale` 缩放之前。未启用 `--camchain` 时保存原始左右图拼接结果。 |
| `--save-point-clouds` | 关闭 | 保存 ASCII PLY 点云，文件名为 `point_cloud_<index>.ply`。必须同时传入 `--camchain`，点云基于当前 `--scale` 后的原始 SGBM 视差生成，颜色来自缩放后的左图灰度。 |
| `--wls-filter` | 关闭 | 使用 OpenCV `ximgproc` 的 WLS 滤波优化视差图。构建环境没有 `opencv_contrib` / `ximgproc` 时启用会报错。 |
| `--wls-lambda FLOAT` | `8000` | WLS 平滑强度，值越大越平滑。 |
| `--wls-sigma-color FLOAT` | `1.5` | WLS 颜色边缘保持强度。 |
| `--point-cloud-min-depth FLOAT` | `0.0` | 点云最小保留深度，单位米。小于该深度的近处异常点会被过滤。 |
| `--point-cloud-max-depth FLOAT` | `5.0` | 点云最大保留深度，单位米。超过该深度的点会被过滤，用于去除小视差造成的远距离离群点。 |
| `--point-cloud-edge-margin N` | `2` | 写出 PLY 前丢弃图像边界 `N` 像素，减少校正边缘和匹配搜索边界伪点。 |
| `--point-cloud-min-component-area N` | `64` | 写出 PLY 前丢弃小于 `N` 像素的有效视差连通区域，设为 `0` 可关闭。 |
| `--help` | - | 打印帮助信息。 |

### 输出说明

`--output` 是输出目录，程序会为每个配对索引生成一个归一化后的彩色 8-bit 图像，只适合可视化，不适合直接测距。输出文件名示例：

```text
build/disparities/disparity_0000.png
build/disparities/disparity_0001.png
build/disparities/disparity_kitti.png
```

启用点云输出时，程序会额外生成：

```text
build/disparities/point_cloud_0000.ply
build/disparities/point_cloud_0001.ply
```

颜色含义：

| 颜色 | 视差值 | 距离含义 |
| --- | --- | --- |
| 蓝色 | 小，接近 0 | 视差小，物体距离远 |
| 青色到绿色 | 中低 | 中远距离 |
| 黄色 | 中高 | 中近距离 |
| 红色 | 大，接近最大值 | 视差大，物体距离近 |
| 纯黑色 | 无效值 | 匹配失败或被遮挡区域 |

彩色 PNG 只适合可视化，不能直接用于深度计算。做深度或点云时应使用 OpenCV 原始 `CV_16S` 视差图，并使用除以 16 后的真实视差值：

```text
depth = fx * baseline / disparity
```

其中 `fx` 是左相机焦距，`baseline` 是双目基线长度，`disparity` 必须使用除以 16 后的真实视差值。

生成的 PLY 是 ASCII 文本格式，每个有效点包含 `x y z red green blue`。其中颜色来自缩放后左图灰度值复制到 RGB 三通道；无效视差、非有限坐标、`z <= 0` 以及超过 `--point-cloud-max-depth` 的点不会写入文件。若点云出现远距离离群点，通常是小视差被重投影到极远处，可降低 `--point-cloud-max-depth` 或调高 SGBM 匹配质量。

### 调参建议

提高精度时可以优先尝试：

```bash
--mode hh
--num-disparities 192
--block-size 5
--uniqueness-ratio 12
--speckle-window-size 100
--speckle-range 2
--disp12-max-diff 1
--median-blur 3
```

提高速度时可以优先尝试：

```bash
--mode 3way
--scale 0.25
--num-disparities 64
--block-size 5
--median-blur 0
```

当前默认参数就是这个实时档。在一台 OpenCV 4.6 + TBB 8 线程机器上，`Examples/stereo` 使用 `--camchain stereo-camchain.yaml --scale 0.25 --num-disparities 64 --mode 3way` 的 `StereoSGBM compute timing` 通常高于 20 FPS。这个计时只覆盖每对图片的 SGBM `compute()`，不包含进程启动、读图、校正、缩放、可视化和写 PNG。

常见取舍：

- `scale` 越小，参与计算的像素越少，速度越快，但视差图分辨率和细节会降低。
- `num-disparities` 越大，可搜索的深度范围越大，但速度越慢。
- `block-size` 越小，边缘细节越好，但噪声可能更多。
- `block-size` 越大，视差图越平滑，但细节和边缘可能变差。
- `uniqueness-ratio` 越大，错误匹配更少，但无效区域可能增加。
- `mode=hh` 通常比 `mode=3way` 更慢，但可能获得更细的视差结果。

## stereo_sgbm_opencl

`stereo_sgbm_opencl` 是 OpenCL 加速可行性程序。它复用 `stereo_sgbm_3way` 的批处理、camchain 校正、缩放、输出和点云参数。除 `prime-gif` 外，其他 OpenCL 后端仍不支持 `--wls-filter`；`prime-gif` 会使用 OpenCV ximgproc generic WLS。程序输出彩色 8-bit 视差图，并可通过 `--compare-opencv` 同时运行 OpenCV `StereoSGBM`，报告 OpenCL 与 OpenCV 的耗时、有效像素、平均绝对误差和 bad-pixel 比例。

### 基本运行

在 RK3576 Panfrost/Rusticl 上运行当前速度优先的金字塔/ROI 后端：

```bash
RUSTICL_ENABLE=panfrost ./build/stereo_sgbm_opencl \
  --input Examples/new \
  --camchain stereo-camchain.yaml \
  --scale 0.25 \
  --num-disparities 64 \
  --block-size 5 \
  --mode 3way \
  --opencl-backend sad-pyramid-roi \
  --compare-opencv \
  --output build/disparities-new-opencl-pyramid-roi-fast
```

也可以使用仓库提供的配置文件启动：

```bash
RUSTICL_ENABLE=panfrost ./build/stereo_sgbm_opencl \
  --config config/stereo-sgbm-opencl.yml
```

输出文件示例：

```text
build/disparities-new-opencl-pyramid-roi-fast/disparity_000001.png
build/disparities-new-opencl-pyramid-roi-fast/disparity_000002.png
```

最近一次 `Examples/new` 测试结果：

| 项目 | 结果 |
| --- | --- |
| OpenCL 设备 | `rusticl / Mali-G52 r1 (Panfrost) (GPU)` |
| OpenCL 平均耗时 | `28.459 ms` |
| OpenCV 平均耗时 | `38.368 ms` |
| speedup | `1.348x` |
| pair `000001` | `opencl=41.594 ms`, `opencv=35.496 ms`, `mae=6.347 px`, `bad_pixel_ratio=0.380` |
| pair `000002` | `opencl=15.324 ms`, `opencv=41.240 ms`, `mae=7.391 px`, `bad_pixel_ratio=0.405` |

这个后端当前偏向速度：可以超过 OpenCV CPU 版本，但有效像素数量和精度会下降。它适合验证 RK3576 GPU 加速上限，不适合作为和 OpenCV `StereoSGBM` 同精度替代。

### 使用 Examples/new 生成视差图和点云

下面命令使用 `prime-gif` 后端处理 `Examples/new`，同时输出彩色视差图和 PLY 点云。RK3576 GPU 环境可在命令前加 `RUSTICL_ENABLE=panfrost`；没有可用 GPU 时可保留 `--allow-cpu-opencl` 走 CPU OpenCL fallback。

```bash
./build/stereo_sgbm_opencl \
  --input Examples/new \
  --output build/new-prime-gif-output \
  --camchain stereo-camchain.yaml \
  --opencl-backend prime-gif \
  --allow-cpu-opencl \
  --prime-subsample-rate 4 \
  --prime-postprocess none \
  --num-disparities 64 \
  --scale 0.25 \
  --save-point-clouds \
  --point-cloud-max-depth 5
```

本地最近一次运行生成：

```text
build/new-prime-gif-output/disparity_000001.png
build/new-prime-gif-output/disparity_000002.png
build/new-prime-gif-output/point_cloud_000001.ply
build/new-prime-gif-output/point_cloud_000002.ply
```

输出视差图尺寸为 `480x270`；点云顶点数分别为 `25314` 和 `15075`。这次运行设备为 `Portable Computing Language / cpu--cortex-a53 (CPU)`，平均 OpenCL matcher 耗时约 `2430.501 ms`。

### OpenCL 后端

| 后端 | 说明 | 适用场景 |
| --- | --- | --- |
| `sad-parallel` | OpenCL SAD cost volume + WTA 选择，作为基础并行版本。 | 基准测试。 |
| `sad-naive` | 单 kernel 直接搜索全部视差。 | 对照和调试。 |
| `census-parallel` | Census/Hamming WTA，当前支持 `block-size <= 5`。 | 光照变化鲁棒性实验。 |
| `sad-sgm2` | SAD cost volume + 水平双路径 SGM 式聚合。 | 更接近 SGBM 精度的实验；因为路径递推存在行内串行依赖，当前速度较慢。 |
| `sad-pyramid-roi` | 半分辨率粗匹配预测 ROI，中间视差上采样后在全分辨率小窗口 refine。 | 速度优先实验；当前最快，但精度有明显代价。 |
| `sad-tile` | 使用 workgroup local memory 缓存左右图 tile，并直接生成完整 SAD 代价体。 | GPU tile/local-memory cost aggregation 实验；当前在 RK3576 Panfrost 上慢于 OpenCV。 |
| `sad-pyramid-roi-fallback` | 在 `sad-pyramid-roi` 基础上，对粗层低置信区域在全分辨率 fallback 到全范围搜索。 | 精度补偿实验；当前 fallback 成本较高，速度慢于 OpenCV。 |
| `prime-gif` | 参考 PRiMEStereoMatch 的 GIF OpenCL 流水线：颜色/梯度代价体、代价体滤波、左右 WTA、亚像素细化和可选后处理。 | 需要彩色 guide、左右视差或 `--wls-filter` 的 PRiME/GIF 对齐实验。 |

常用参数：

| 参数 | 含义 |
| --- | --- |
| `--config PATH` | 读取 YAML 配置文件；命令行参数会覆盖配置文件中的同名字段。 |
| `--opencl-platform NAME_OR_INDEX` | 按平台索引或名称子串选择 OpenCL platform。 |
| `--opencl-device NAME_OR_INDEX` | 按设备索引或名称子串选择 OpenCL device。 |
| `--opencl-backend NAME` | 选择后端，默认 `sad-parallel`。 |
| `--allow-cpu-opencl` | 没有 GPU 时允许使用 CPU OpenCL 设备。默认拒绝 CPU fallback。 |
| `--compare-opencv` | 同时运行 OpenCV `StereoSGBM` 并打印速度、误差对比。 |
| `--report PATH` | 将可行性报告写入文本文件。 |
| `--prime-subsample-rate N` | `prime-gif` 代价体滤波下采样倍率，可选 `2`、`4`、`8`，默认 `8`。 |
| `--prime-output-side SIDE` | `prime-gif` 输出侧，`both` 或 `left_only`；开启 `--wls-filter` 时强制 `both`。 |
| `--prime-postprocess MODE` | `prime-gif` 后处理，`joint_wmf` 或 `none`。 |
| `--prime-pp-radius N` | `prime-gif` JointWMF 后处理半径，默认 `9`。 |
| `--prime-no-subpixel` | 禁用 `prime-gif` WTA 后的亚像素细化。 |

`--wls-filter` 只对 `prime-gif` 开放，会使用 OpenCV ximgproc 的 generic WLS，并要求生成右视差图。其他 OpenCL 后端仍会拒绝 `--wls-filter`。

如果运行时报 `no GPU OpenCL device found`，先确认 OpenCL ICD 和 Rusticl/Panfrost 是否可见：

```bash
RUSTICL_ENABLE=panfrost clinfo
```

OpenCL 配置文件使用 `batch`、`output`、`sgbm` 和 `opencl` 四组字段。`batch`、`output`、`sgbm` 和 `stereo_sgbm_3way` 保持一致；`opencl` 组包含 GPU 选择、后端、OpenCV 对照和报告路径。`opencl.prime` 可配置 `prime-gif` 的 `subsample_rate`、`output_side`、`postprocess`、`pp_radius` 和 `subpixel`。配置文件中的相对路径按配置文件所在目录解析。

## v4l2_mjpeg_viewer

`v4l2_mjpeg_viewer` 是 V4L2 MJPEG 摄像头预览程序。它使用 OpenCV GStreamer 后端打开设备并显示视频；当设备输出为左右横向拼接的双目帧时，也可以传入 Kalibr camchain 做实时去畸变和极线校正。

程序内部等价 GStreamer pipeline：

```text
v4l2src device=/dev/video11 ! image/jpeg,width=3840,height=1080,framerate=60/1 ! jpegdec ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false
```

### 基本运行

编译后直接运行：

```bash
./build/v4l2_mjpeg_viewer
```

默认参数对应：

```bash
v4l2-ctl -d /dev/video11 --list-formats-ext

gst-launch-1.0 v4l2src device=/dev/video11 \
  ! image/jpeg,width=3840,height=1080,framerate=60/1 \
  ! jpegdec ! videoconvert ! autovideosink
```

窗口中按 `q` 或 `Esc` 退出。

### 完整示例

指定设备、分辨率和帧率：

```bash
./build/v4l2_mjpeg_viewer \
  --device /dev/video11 \
  --width 3840 \
  --height 1080 \
  --fps 60
```

若设备输出为左右图横向拼接的双目帧，可传入 camchain 做实时校正。程序会把 `3840x1080` 输入拆成左、右两个 `1920x1080` 图像，校正后再拼接显示，便于观察右图 y 坐标是否和左图对齐：

```bash
./build/v4l2_mjpeg_viewer \
  --device /dev/video11 \
  --width 3840 \
  --height 1080 \
  --fps 60 \
  --camchain stereo-camchain.yaml
```

启用 `--camchain` 时，采集宽度必须等于 camchain 单目宽度的 2 倍，高度必须一致。例如 `stereo-camchain.yaml` 的单目分辨率是 `1920x1080`，因此输入必须是 `3840x1080`。

### 参数说明

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--device PATH` | `/dev/video11` | V4L2 设备路径。 |
| `--width N` | `3840` | 采集宽度。若启用 `--camchain`，这里是左右拼接后的总宽度。 |
| `--height N` | `1080` | 采集高度。 |
| `--fps N` | `60` | 采集帧率，写入 GStreamer caps 为 `N/1`。 |
| `--camchain PATH` | 空 | 可选。Kalibr camchain 标定文件路径；传入后对左右拼接帧做去畸变和极线校正。 |
| `--window-name NAME` | `V4L2 MJPEG Viewer` | 显示窗口标题。 |
| `--help` | - | 打印帮助信息。 |

### 排查建议

如果设备打不开，先用 `v4l2-ctl --list-devices` 确认设备节点，再用下面的命令确认该设备支持目标 MJPEG 分辨率和帧率：

```bash
v4l2-ctl -d /dev/video11 --list-formats-ext
```

## v4l2_sgbm_viewer

`v4l2_sgbm_viewer` 将 V4L2 MJPEG 双目视频和 `StereoSGBM` 串成实时视差显示链路。它读取左右横向拼接帧，默认使用 `stereo-camchain.yaml` 做去畸变和极线校正，然后显示彩色视差图。

实时程序内部同样使用 OpenCV GStreamer 后端，采集管线和 `v4l2_mjpeg_viewer` 一致。

### 基本运行

直接运行：

```bash
./build/v4l2_sgbm_viewer
```

默认等价于：

```bash
./build/v4l2_sgbm_viewer \
  --device /dev/video11 \
  --width 3840 \
  --height 1080 \
  --fps 60 \
  --camchain stereo-camchain.yaml
```

窗口中按 `q` 或 `Esc` 退出。传入 `--save-dir` 后，按 `s` 可保存当前帧；未启用保存目录时按 `s` 只会在终端提示保存未启用。未传 `--camchain` 时默认读取 `stereo-camchain.yaml`，采集尺寸必须等于 camchain 单目宽度的 2 倍、高度一致。例如 `stereo-camchain.yaml` 的单目分辨率是 `1920x1080`，因此采集尺寸应为 `3840x1080`。

也可以把启动参数写入 YAML 配置文件，然后只传入配置路径：

```bash
./build/v4l2_sgbm_viewer --config config/v4l2-sgbm-viewer.yml
```

配置文件使用 `capture`、`output` 和 `sgbm` 三组字段。配置里的 `camchain` 和 `save_dir` 如果是相对路径，会按配置文件所在目录解析；命令行参数仍按当前工作目录解析。配置文件和命令行同时设置同一参数时，以命令行参数为准。

```yaml
capture:
  device: /dev/video11
  width: 3840
  height: 1080
  fps: 60
  camchain: ../stereo-camchain.yaml
  window_name: V4L2 SGBM Viewer

output:
  save_dir: ../build/v4l2-captures

sgbm:
  mode: "3way"
  min_disparity: 0
  num_disparities: 64
  block_size: 5
  uniqueness_ratio: 10
  speckle_window_size: 100
  speckle_range: 2
  disp12_max_diff: 1
  pre_filter_cap: 31
  median_blur: 0
  scale: 0.25
  wls_filter:
    enabled: false
    lambda: 8000
    sigma_color: 1.5
```

### 完整示例

```bash
./build/v4l2_sgbm_viewer \
  --device /dev/video11 \
  --width 3840 \
  --height 1080 \
  --fps 60 \
  --camchain stereo-camchain.yaml \
  --save-dir build/v4l2-captures \
  --mode 3way \
  --scale 0.25 \
  --num-disparities 64 \
  --block-size 5 \
  --median-blur 0 \
  --wls-filter \
  --wls-lambda 8000 \
  --wls-sigma-color 1.5
```

内部处理流程为：

```text
V4L2 MJPEG -> BGR 拼接帧 -> 拆分左右图 -> 去畸变/极线校正 -> 灰度化 -> 缩放 -> StereoSGBM -> 可选 WLS -> 彩色视差图
```

启用 `--wls-filter` 后，实时程序会额外计算右目视差，并用 WLS 对左目视差做边缘保持滤波。窗口显示、按 `s` 保存的 `disparity_*.png` 和 `depth_*.png` 都基于滤波后的视差；代价是每帧计算量会增加。若当前 OpenCV 没有 `ximgproc`，去掉 `--wls-filter` 及 WLS 参数即可继续使用普通实时 SGBM。

如果需要确认校正效果，先运行 `v4l2_mjpeg_viewer --camchain stereo-camchain.yaml` 查看校正后的左右拼接图；确认极线对齐后，再运行 `v4l2_sgbm_viewer` 观察实时视差。

### 参数说明

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--config PATH` | 空 | 可选。读取 YAML 配置文件；命令行参数会覆盖配置文件中的同名字段。 |
| `--device PATH` | `/dev/video11` | V4L2 设备路径。 |
| `--width N` | `3840` | 左右拼接后的采集总宽度。 |
| `--height N` | `1080` | 采集高度。 |
| `--fps N` | `60` | 采集帧率，写入 GStreamer caps 为 `N/1`。 |
| `--camchain PATH` | `stereo-camchain.yaml` | Kalibr camchain 标定文件路径，用于去畸变和极线校正。 |
| `--window-name NAME` | `V4L2 SGBM Viewer` | 显示窗口标题。 |
| `--save-dir PATH` | 关闭 | 按 `s` 时保存当前帧输出到该目录。 |
| `--mode NAME` | `3way` | SGBM 模式，可选 `sgbm`、`3way`、`hh`、`hh4`。 |
| `--min-disparity N` | `0` | 最小视差。 |
| `--num-disparities N` | `64` | 视差搜索范围，必须是 16 的正整数倍。 |
| `--block-size N` | `5` | 匹配窗口大小，必须是大于等于 3 的奇数。 |
| `--p1 N` | `8 * blockSize^2` | 视差小变化的平滑惩罚项。 |
| `--p2 N` | `32 * blockSize^2` | 视差大变化的平滑惩罚项，通常应大于或等于 `P1`。 |
| `--uniqueness-ratio N` | `10` | 唯一性检查阈值，值越大匹配越严格。 |
| `--speckle-window-size N` | `100` | 小连通噪声区域过滤窗口大小，设为 `0` 可关闭。 |
| `--speckle-range N` | `2` | speckle 滤波允许的视差变化范围。 |
| `--disp12-max-diff N` | `1` | 左右一致性检查阈值，越小越严格。 |
| `--pre-filter-cap N` | `31` | 预滤波截断值，影响输入梯度范围。 |
| `--median-blur N` | `0` | 对最终视差图做中值滤波。`0` 关闭；启用时必须是大于等于 3 的奇数。 |
| `--scale FLOAT` | `0.25` | 对校正后的左右图做等比缩放再执行 SGBM。取值范围为 `> 0` 且 `<= 1.0`。默认会把单目 `1920x1080` 缩到 `480x270`。 |
| `--wls-filter` | 关闭 | 使用 OpenCV `ximgproc` 的 WLS 滤波优化实时视差图。构建环境没有 `opencv_contrib` / `ximgproc` 时启用会报错。 |
| `--wls-lambda FLOAT` | `8000` | WLS 平滑强度，值越大越平滑。 |
| `--wls-sigma-color FLOAT` | `1.5` | WLS 颜色边缘保持强度。 |
| `--help` | - | 打印帮助信息。 |

### 保存说明

启用 `--save-dir` 后，每次按 `s` 会按递增序号保存当前帧：

| 文件 | 内容 |
| --- | --- |
| `left_000001.png` | 从当前 V4L2 拼接帧直接切分出的左原始 BGR 图，未校正、未缩放。 |
| `right_000001.png` | 从当前 V4L2 拼接帧直接切分出的右原始 BGR 图，未校正、未缩放。 |
| `disparity_000001.png` | 与窗口显示一致的彩色 8-bit 视差图。 |
| `depth_000001.png` | 单通道 16-bit 深度图，像素值单位为毫米，无效深度写为 `0`。 |

保存序号从 `000001` 开始随按键递增。程序启动时会自动创建 `--save-dir` 指定目录；如果路径已存在但不是目录，程序会报错退出。

## SGBM 模式选择

| 模式 | 含义 | 特点 |
| --- | --- | --- |
| `3way` | `cv::StereoSGBM::MODE_SGBM_3WAY` | 默认模式，速度快，适合实时或接近实时场景。 |
| `sgbm` | `cv::StereoSGBM::MODE_SGBM` | 标准 SGBM，速度和效果较均衡。 |
| `hh` | `cv::StereoSGBM::MODE_HH` | 全路径动态规划，通常更精细，但速度慢、内存占用更高。 |
| `hh4` | `cv::StereoSGBM::MODE_HH4` | HH 的 4 路版本，通常介于 `sgbm` 和 `hh` 之间。 |

## 查看帮助

```bash
./build/stereo_sgbm_3way --help
./build/stereo_sgbm_opencl --help
./build/v4l2_mjpeg_viewer --help
./build/v4l2_sgbm_viewer --help
```
