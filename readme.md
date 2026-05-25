# StereoSGBM MODE_3WAY 双目视差应用

这是一个基于 OpenCV `StereoSGBM` 的 C++ 双目视差图生成程序。默认使用 `MODE_SGBM_3WAY`，支持传入双目图片文件夹，按 `left_<index>` / `right_<index>` 文件名配对，也支持 `Examples/data/<sample>/left.png` 和 `right.png` 这类样本目录布局，批量生成彩色视差图。

## 数据目录

示例数据放在 `Examples/` 下。`Examples/stereo` 使用单目录多索引布局，每组数据按索引包含一张左目图和一张右目图：

```text
Examples/stereo/left_0000.png
Examples/stereo/right_0000.png
Examples/stereo/left_0001.png
Examples/stereo/right_0001.png
```

`Examples/stereo` 中的图片是原始左右图，分辨率为 `1920x1080`。对应标定参数放在根目录 `stereo-camchain.yaml`。

`Examples/data` 使用样本子目录布局，每个子目录包含一组已配对图像：

```text
Examples/data/kitti/left.png
Examples/data/kitti/right.png
Examples/data/kitti/ground.png
Examples/data/teddy/left.png
Examples/data/teddy/right.png
Examples/data/teddy/ground.png
```

程序默认读取：

```text
Examples/stereo
```

输入目录支持两种读取方式：

- 单目录多索引：图片文件名为 `left_<index>.<ext>` 或 `right_<index>.<ext>`，例如 `left_0000.png` 和 `right_0000.png`。程序按相同索引配对。
- 样本目录：输入可以是 `Examples/data`，程序读取其一级子目录；也可以直接输入 `Examples/data/kitti`。每个样本目录中读取 `left.<ext>` 和 `right.<ext>`，`ground.<ext>` 会被忽略。

未传 `--camchain` 时，程序假设输入图像已经完成双目标定和极线校正。对 `Examples/stereo` 原始图像，应传入 `--camchain stereo-camchain.yaml`。

## 编译

依赖：

- CMake
- C++17 编译器
- OpenCV，至少需要 `core`、`imgcodecs`、`imgproc`、`calib3d`

如果需要使用 `--wls-filter`，还需要安装 OpenCV contrib 中的 `ximgproc` 模块。Ubuntu / Armbian 可使用：

```bash
sudo apt update
sudo apt install libopencv-contrib-dev
```

安装后可用下面的命令确认当前 OpenCV 是否包含 `ximgproc`：

```bash
pkg-config --libs opencv4 | tr ' ' '\n' | grep ximgproc
```

点云输出不需要额外安装 PCL、Open3D 或其他点云库；程序使用现有 OpenCV `calib3d` 能力生成通用 ASCII PLY 文件。若要查看 `point_cloud_<index>.ply`，可使用 CloudCompare、MeshLab 或 Open3D 等外部工具，这些工具不是编译本项目的必需依赖。

编译命令：

```bash
cmake -S . -B build
cmake --build build -j
```

运行测试：

```bash
ctest --test-dir build --output-on-failure
```

## stereo_sgbm_3way 批处理快速使用

`stereo_sgbm_3way` 是离线批处理视差图程序。对仓库自带的 `Examples/stereo` 原始左右图，推荐带上 camchain 做去畸变和极线校正：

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

输入目录可以使用 `left_0000.png` / `right_0000.png` 这类索引配对，也可以使用 `Examples/data/<sample>/left.png` / `right.png` 这类样本目录。输出目录会生成 `disparity_<index>.png` 彩色视差图；样本目录布局会使用样本名作为索引，例如 `disparity_kitti.png`。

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

完整参数见下面“参数说明”，也可以运行：

```bash
./build/stereo_sgbm_3way --help
```

## V4L2 MJPEG 摄像头预览

仓库也提供一个独立预览程序 `v4l2_mjpeg_viewer`，用于打开 V4L2 MJPEG 设备并显示视频。默认参数对应：

```bash
v4l2-ctl -d /dev/video11 --list-formats-ext

gst-launch-1.0 v4l2src device=/dev/video11 \
  ! image/jpeg,width=3840,height=1080,framerate=60/1 \
  ! jpegdec ! videoconvert ! autovideosink
```

编译后运行：

```bash
./build/v4l2_mjpeg_viewer
```

窗口中按 `q` 或 `Esc` 退出。可通过参数切换设备、分辨率和帧率：

```bash
./build/v4l2_mjpeg_viewer \
  --device /dev/video11 \
  --width 3840 \
  --height 1080 \
  --fps 60
```

若设备输出为左右图横向拼接的双目帧，可传入 Kalibr camchain 做实时去畸变和极线校正。程序会把 `3840x1080` 输入拆成左、右两个 `1920x1080` 图像，校正后再拼接显示，便于观察右图 y 坐标是否和左图对齐：

```bash
./build/v4l2_mjpeg_viewer \
  --device /dev/video11 \
  --width 3840 \
  --height 1080 \
  --fps 60 \
  --camchain stereo-camchain.yaml
```

启用 `--camchain` 时，采集宽度必须等于 camchain 单目宽度的 2 倍，高度必须一致。例如 `stereo-camchain.yaml` 的单目分辨率是 `1920x1080`，因此输入必须是 `3840x1080`。

程序内部使用 OpenCV GStreamer 后端，等价 pipeline 为：

```text
v4l2src device=/dev/video11 ! image/jpeg,width=3840,height=1080,framerate=60/1 ! jpegdec ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false
```

如果设备打不开，先用 `v4l2-ctl --list-devices` 确认设备节点，再用 `v4l2-ctl -d /dev/video11 --list-formats-ext` 确认该设备支持目标 MJPEG 分辨率和帧率。

## V4L2 实时 SGBM 视差显示

`v4l2_sgbm_viewer` 将 V4L2 MJPEG 双目视频和 `StereoSGBM` 串成实时视差显示链路。它读取左右横向拼接帧，默认使用 `stereo-camchain.yaml` 做去畸变和极线校正，然后显示彩色视差图：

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

实时程序内部同样使用 OpenCV GStreamer 后端，采集管线和 `v4l2_mjpeg_viewer` 一致：

```text
v4l2src device=/dev/video11 ! image/jpeg,width=3840,height=1080,framerate=60/1 ! jpegdec ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false
```

实时程序支持采集参数和 SGBM 调参参数，完整选项可通过 `./build/v4l2_sgbm_viewer --help` 查看：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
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
| `--help` | - | 打印帮助信息。 |

常用实时档示例：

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
  --median-blur 0
```

内部处理流程为：

```text
V4L2 MJPEG -> BGR 拼接帧 -> 拆分左右图 -> 去畸变/极线校正 -> 灰度化 -> 缩放 -> StereoSGBM -> 彩色视差图
```

启用 `--save-dir` 后，每次按 `s` 会按递增序号保存当前帧：

| 文件 | 内容 |
| --- | --- |
| `left_000001.png` | 从当前 V4L2 拼接帧直接切分出的左原始 BGR 图，未校正、未缩放。 |
| `right_000001.png` | 从当前 V4L2 拼接帧直接切分出的右原始 BGR 图，未校正、未缩放。 |
| `disparity_000001.png` | 与窗口显示一致的彩色 8-bit 视差图。 |
| `depth_000001.png` | 单通道 16-bit 深度图，像素值单位为毫米，无效深度写为 `0`。 |

保存序号从 `000001` 开始随按键递增。程序启动时会自动创建 `--save-dir` 指定目录；如果路径已存在但不是目录，程序会报错退出。

如果需要确认校正效果，先运行 `v4l2_mjpeg_viewer --camchain stereo-camchain.yaml` 查看校正后的左右拼接图；确认极线对齐后，再运行 `v4l2_sgbm_viewer` 观察实时视差。

## 基本运行

```bash
./build/stereo_sgbm_3way \
  --input Examples/stereo \
  --camchain stereo-camchain.yaml \
  --output build/disparities
```

程序会输出：

- 输入目录和输出目录
- 配对数量
- 输入图像尺寸
- 是否启用校正及 camchain 路径
- SGBM 参数
- 平均耗时
- FPS
- 最小/最大耗时
- 输出目录中的彩色 8-bit 视差图，例如 `disparity_0000.png`
- 若启用 `--save-rectified-pairs`，额外输出 `rectified_pair_<index>.png`，左半边为校正后的左图，右半边为校正后的右图
- 若启用 `--save-point-clouds`，额外输出 `point_cloud_<index>.ply`，格式为 ASCII PLY 点云

## 完整示例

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

## 参数说明

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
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
| `--save-rectified-pairs` | 关闭 | 保存校正后的左右图拼接结果，文件名为 `rectified_pair_<index>.png`，左半边是左图，右半边是右图。保存发生在 `--scale` 缩放之前。未启用 `--camchain` 时保存原始左右图拼接结果。 |
| `--save-point-clouds` | 关闭 | 保存 ASCII PLY 点云，文件名为 `point_cloud_<index>.ply`。必须同时传入 `--camchain`，点云基于当前 `--scale` 后的原始 SGBM 视差生成，颜色来自缩放后的左图灰度。 |
| `--wls-filter` | 关闭 | 使用 OpenCV `ximgproc` 的 WLS 滤波优化视差图。构建环境没有 `opencv_contrib` / `ximgproc` 时启用会报错。 |
| `--wls-lambda FLOAT` | `8000` | WLS 平滑强度，值越大越平滑。 |
| `--wls-sigma-color FLOAT` | `1.5` | WLS 颜色边缘保持强度。 |
| `--point-cloud-min-depth FLOAT` | `0.0` | 点云最小保留深度，单位米。小于该深度的近处异常点会被过滤。 |
| `--point-cloud-max-depth FLOAT` | `5.0` | 点云最大保留深度，单位米。超过该深度的点会被过滤，用于去除小视差造成的远距离射线状离群点。 |
| `--point-cloud-edge-margin N` | `2` | 写出 PLY 前丢弃图像边界 `N` 像素，减少校正边缘和匹配搜索边界伪点。 |
| `--point-cloud-min-component-area N` | `64` | 写出 PLY 前丢弃小于 `N` 像素的有效视差连通区域，设为 `0` 可关闭。 |
| `--help` | - | 打印帮助信息。 |

## SGBM 模式选择

| 模式 | 含义 | 特点 |
| --- | --- | --- |
| `3way` | `cv::StereoSGBM::MODE_SGBM_3WAY` | 默认模式，速度快，适合实时或接近实时场景。 |
| `sgbm` | `cv::StereoSGBM::MODE_SGBM` | 标准 SGBM，速度和效果较均衡。 |
| `hh` | `cv::StereoSGBM::MODE_HH` | 全路径动态规划，通常更精细，但速度慢、内存占用更高。 |
| `hh4` | `cv::StereoSGBM::MODE_HH4` | HH 的 4 路版本，通常介于 `sgbm` 和 `hh` 之间。 |

## 输出说明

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

如果需要直接查看三维结果，可以传入 `--save-point-clouds`。点云使用 SGBM 原始视差除以 16 后的真实视差值和 camchain 生成的重投影矩阵，不会从彩色 PNG 反推深度：

```bash
./build/stereo_sgbm_3way \
  --input Examples/stereo \
  --camchain stereo-camchain.yaml \
  --output build/disparities \
  --scale 0.25 \
  --save-point-clouds \
  --point-cloud-max-depth 5
```

生成的 PLY 是 ASCII 文本格式，每个有效点包含 `x y z red green blue`。其中颜色来自缩放后左图灰度值复制到 RGB 三通道；无效视差、非有限坐标、`z <= 0` 以及超过 `--point-cloud-max-depth` 的点不会写入文件。若点云出现向远处汇聚的射线状离群点，通常是小视差被重投影到极远处，可降低 `--point-cloud-max-depth` 或调高 SGBM 匹配质量。

点云默认还会裁掉图像边界 2 像素，并丢弃小于 64 像素的小连通有效区域。离线实拍图片噪声较大时，建议先保存 `--save-rectified-pairs` 检查左右图极线是否对齐，再从下面这组偏保守参数开始调：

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

## 调参建议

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

- `scale` 越小，参与计算的像素越少，速度越快，但视差图分辨率和细节会降低。当前默认 `0.25` 用于稳定达到 20 FPS 以上；想要更清晰可尝试 `0.3`、`0.35` 或 `0.5`。
- `num-disparities` 越大，可搜索的深度范围越大，但速度越慢。
- `block-size` 越小，边缘细节越好，但噪声可能更多。
- `block-size` 越大，视差图越平滑，但细节和边缘可能变差。
- `uniqueness-ratio` 越大，错误匹配更少，但无效区域可能增加。
- `mode=hh` 通常比 `mode=3way` 更慢，但可能获得更细的视差结果。

## 查看帮助

```bash
./build/stereo_sgbm_3way --help
./build/v4l2_mjpeg_viewer --help
./build/v4l2_sgbm_viewer --help
```
