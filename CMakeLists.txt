cmake_minimum_required(VERSION 3.16)

project(stereo_sgbm_3way_app LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED
    COMPONENTS core imgcodecs imgproc calib3d highgui videoio
    OPTIONAL_COMPONENTS ximgproc
)
find_package(OpenCL QUIET)

add_library(stereo_sgbm_core STATIC
    src/common/camchain.cpp
    src/common/config_file.cpp
    src/common/processing.cpp
    src/stereo_sgbm_opencl/opencl_disparity.cpp
    src/stereo_sgbm_opencl/options.cpp
    src/stereo_sgbm_opencl/pipeline.cpp
    src/stereo_sgbm_3way/options.cpp
    src/stereo_sgbm_3way/pipeline.cpp
    src/stereo_sgbm_3way/point_cloud.cpp
    src/stereo_sgbm_3way/stereo_io.cpp
)

target_include_directories(stereo_sgbm_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(stereo_sgbm_core PUBLIC ${OpenCV_LIBS})

if(OpenCV_ximgproc_FOUND)
    target_compile_definitions(stereo_sgbm_core PUBLIC SGBM_APP_HAS_XIMGPROC=1)
endif()
if(OpenCL_FOUND)
    target_compile_definitions(stereo_sgbm_core PUBLIC SGBM_APP_HAS_OPENCL=1)
    target_link_libraries(stereo_sgbm_core PUBLIC OpenCL::OpenCL)
endif()

add_library(v4l2_viewer_support STATIC
    src/v4l2_common/v4l2_stereo_rectifier.cpp
    src/v4l2_common/v4l2_viewer_options.cpp
    src/v4l2_sgbm_viewer/realtime_sgbm_processor.cpp
    src/v4l2_sgbm_viewer/v4l2_sgbm_viewer_options.cpp
)

target_include_directories(v4l2_viewer_support
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(v4l2_viewer_support PUBLIC stereo_sgbm_core)

add_executable(stereo_sgbm_3way
    src/stereo_sgbm_3way/main.cpp
)

target_link_libraries(stereo_sgbm_3way PRIVATE stereo_sgbm_core)

add_executable(stereo_sgbm_opencl
    src/stereo_sgbm_opencl/main.cpp
)

target_link_libraries(stereo_sgbm_opencl PRIVATE stereo_sgbm_core)

add_executable(v4l2_mjpeg_viewer
    src/v4l2_mjpeg_viewer/main.cpp
)

target_link_libraries(v4l2_mjpeg_viewer PRIVATE v4l2_viewer_support ${OpenCV_LIBS})

add_executable(v4l2_sgbm_viewer
    src/v4l2_sgbm_viewer/main.cpp
)

target_link_libraries(v4l2_sgbm_viewer PRIVATE v4l2_viewer_support ${OpenCV_LIBS})

include(CTest)
if(BUILD_TESTING)
    add_executable(stereo_sgbm_unit_tests
        tests/unit_tests.cpp
    )
    target_link_libraries(stereo_sgbm_unit_tests PRIVATE stereo_sgbm_core v4l2_viewer_support)

    add_test(
        NAME stereo_sgbm_unit_tests
        COMMAND stereo_sgbm_unit_tests
    )
    set_tests_properties(stereo_sgbm_unit_tests PROPERTIES
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )

    add_test(
        NAME v4l2_sgbm_viewer_help_smoke
        COMMAND v4l2_sgbm_viewer --help
    )
    set_tests_properties(v4l2_sgbm_viewer_help_smoke PROPERTIES
        PASS_REGULAR_EXPRESSION "--config PATH"
    )

    add_test(
        NAME stereo_sgbm_help_smoke
        COMMAND stereo_sgbm_3way --help
    )
    set_tests_properties(stereo_sgbm_help_smoke PROPERTIES
        PASS_REGULAR_EXPRESSION "--config PATH"
    )

    add_test(
        NAME stereo_sgbm_opencl_help_smoke
        COMMAND stereo_sgbm_opencl --help
    )
    set_tests_properties(stereo_sgbm_opencl_help_smoke PROPERTIES
        PASS_REGULAR_EXPRESSION "--allow-cpu-opencl"
    )

    add_test(
        NAME stereo_sgbm_opencl_rejects_wls_smoke
        COMMAND /usr/bin/env bash -c
            "output=\"$(${CMAKE_CURRENT_BINARY_DIR}/stereo_sgbm_opencl --wls-filter 2>&1)\"; status=$?; test $status -ne 0 && printf '%s\n' \"$output\" | grep -q -- '--wls-filter is not supported by stereo_sgbm_opencl feasibility backend'"
    )

    add_test(
        NAME v4l2_sgbm_viewer_rejects_empty_camchain
        COMMAND /usr/bin/env bash -c
            "output=\"$(${CMAKE_CURRENT_BINARY_DIR}/v4l2_sgbm_viewer --camchain '' 2>&1)\"; status=$?; test $status -ne 0 && printf '%s\n' \"$output\" | grep -q -- '--camchain must not be empty'"
    )

    add_test(
        NAME v4l2_sgbm_viewer_config_validation_smoke
        COMMAND /usr/bin/env bash -c
            "cfg=\"${CMAKE_CURRENT_BINARY_DIR}/v4l2_sgbm_viewer_invalid.yml\"; printf '%s\n' 'sgbm:' '  num_disparities: 33' > \"$cfg\"; output=\"$(${CMAKE_CURRENT_BINARY_DIR}/v4l2_sgbm_viewer --config \"$cfg\" 2>&1)\"; status=$?; test $status -ne 0 && printf '%s\n' \"$output\" | grep -q -- '--num-disparities must be a positive multiple of 16'"
    )

    add_test(
        NAME stereo_sgbm_config_validation_smoke
        COMMAND /usr/bin/env bash -c
            "cfg=\"${CMAKE_CURRENT_BINARY_DIR}/stereo_sgbm_invalid.yml\"; printf '%s\n' 'sgbm:' '  num_disparities: 33' > \"$cfg\"; output=\"$(${CMAKE_CURRENT_BINARY_DIR}/stereo_sgbm_3way --config \"$cfg\" 2>&1)\"; status=$?; test $status -ne 0 && printf '%s\n' \"$output\" | grep -q -- '--num-disparities must be a positive multiple of 16'"
    )

    add_test(
        NAME stereo_sgbm_batch_defaults_smoke
        COMMAND /usr/bin/env bash -c
            "outdir=\"${CMAKE_CURRENT_BINARY_DIR}/batch_defaults\"; rm -rf \"$outdir\"; output=\"$(${CMAKE_CURRENT_BINARY_DIR}/stereo_sgbm_3way --input ${CMAKE_CURRENT_SOURCE_DIR}/Examples/stereo --camchain ${CMAKE_CURRENT_SOURCE_DIR}/stereo-camchain.yaml --output \"$outdir\" 2>&1)\"; status=$?; test $status -eq 0 && printf '%s\n' \"$output\" | grep -q 'Pairs:       6' && printf '%s\n' \"$output\" | grep -q 'scale=0.25' && printf '%s\n' \"$output\" | grep -q 'numDisparities=64' && test -f \"$outdir/disparity_0000.png\" && test -f \"$outdir/disparity_0005.png\" && python3 - \"$outdir/disparity_0000.png\" <<'PY'\nimport cv2\nimport sys\nimage = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED)\nassert image is not None\nassert image.ndim == 3, image.shape\nassert image.shape[2] == 3, image.shape\nassert (image != 0).any(), 'expected colored valid disparity pixels'\nPY\nfile \"$outdir/disparity_0000.png\" | grep -q '8-bit/color RGB'"
    )

    add_test(
        NAME stereo_sgbm_config_smoke
        COMMAND /usr/bin/env bash -c
            "cfg=\"${CMAKE_CURRENT_BINARY_DIR}/stereo_sgbm_config.yml\"; outdir=\"${CMAKE_CURRENT_BINARY_DIR}/batch_config\"; rm -rf \"$outdir\"; printf '%s\n' 'batch:' '  input: ${CMAKE_CURRENT_SOURCE_DIR}/Examples/data' 'output:' \"  dir: $outdir\" 'sgbm:' '  num_disparities: 64' '  scale: 0.5' > \"$cfg\"; output=\"$(${CMAKE_CURRENT_BINARY_DIR}/stereo_sgbm_3way --config \"$cfg\" --scale 0.25 2>&1)\"; status=$?; test $status -eq 0 && printf '%s\n' \"$output\" | grep -q 'Pairs:       5' && printf '%s\n' \"$output\" | grep -q 'scale=0.25' && test -f \"$outdir/disparity_kitti.png\""
    )

    add_test(
        NAME stereo_sgbm_extended_options_smoke
        COMMAND stereo_sgbm_3way
            --input ${CMAKE_CURRENT_SOURCE_DIR}/Examples/stereo
            --camchain ${CMAKE_CURRENT_SOURCE_DIR}/stereo-camchain.yaml
            --output ${CMAKE_CURRENT_BINARY_DIR}/batch_extended
            --mode hh
            --num-disparities 64
            --p1 200
            --p2 800
            --median-blur 3
            --scale 0.25
    )
    set_tests_properties(stereo_sgbm_extended_options_smoke PROPERTIES
        PASS_REGULAR_EXPRESSION "mode=hh"
    )

    add_test(
        NAME stereo_sgbm_scale_option_smoke
        COMMAND stereo_sgbm_3way
            --input ${CMAKE_CURRENT_SOURCE_DIR}/Examples/stereo
            --camchain ${CMAKE_CURRENT_SOURCE_DIR}/stereo-camchain.yaml
            --output ${CMAKE_CURRENT_BINARY_DIR}/batch_scaled
            --scale 0.5
    )
    set_tests_properties(stereo_sgbm_scale_option_smoke PROPERTIES
        PASS_REGULAR_EXPRESSION "scale=0.5"
    )

    add_test(
        NAME stereo_sgbm_camchain_rectification_smoke
        COMMAND stereo_sgbm_3way
            --input ${CMAKE_CURRENT_SOURCE_DIR}/Examples/stereo
            --camchain ${CMAKE_CURRENT_SOURCE_DIR}/stereo-camchain.yaml
            --output ${CMAKE_CURRENT_BINARY_DIR}/batch_rectified
            --scale 0.25
    )
    set_tests_properties(stereo_sgbm_camchain_rectification_smoke PROPERTIES
        PASS_REGULAR_EXPRESSION "Rectification: enabled"
    )

    add_test(
        NAME stereo_sgbm_save_rectified_pairs_smoke
        COMMAND /usr/bin/env bash -c
            "outdir=\"${CMAKE_CURRENT_BINARY_DIR}/batch_rectified_pairs\"; rm -rf \"$outdir\"; output=\"$(${CMAKE_CURRENT_BINARY_DIR}/stereo_sgbm_3way --input ${CMAKE_CURRENT_SOURCE_DIR}/Examples/stereo --camchain ${CMAKE_CURRENT_SOURCE_DIR}/stereo-camchain.yaml --output \"$outdir\" --scale 0.25 --save-rectified-pairs 2>&1)\"; status=$?; test $status -eq 0 && printf '%s\n' \"$output\" | grep -q 'Rectified pairs: saved' && test -f \"$outdir/rectified_pair_0000.png\" && python3 - \"$outdir/rectified_pair_0000.png\" <<'PY'\nimport cv2\nimport sys\nimage = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED)\nassert image is not None\nassert image.ndim == 2, image.shape\nassert image.shape == (1080, 3840), image.shape\nPY"
    )

    add_test(
        NAME stereo_sgbm_save_point_clouds_smoke
        COMMAND /usr/bin/env bash -c
            "indir=\"${CMAKE_CURRENT_BINARY_DIR}/point_cloud_input\"; outdir=\"${CMAKE_CURRENT_BINARY_DIR}/batch_point_clouds\"; rm -rf \"$indir\" \"$outdir\"; mkdir -p \"$indir\"; cp ${CMAKE_CURRENT_SOURCE_DIR}/Examples/stereo/left_0000.png \"$indir/left_0000.png\"; cp ${CMAKE_CURRENT_SOURCE_DIR}/Examples/stereo/right_0000.png \"$indir/right_0000.png\"; output=\"$(${CMAKE_CURRENT_BINARY_DIR}/stereo_sgbm_3way --input \"$indir\" --camchain ${CMAKE_CURRENT_SOURCE_DIR}/stereo-camchain.yaml --output \"$outdir\" --scale 0.25 --save-point-clouds --point-cloud-max-depth 5 2>&1)\"; status=$?; test $status -eq 0 && printf '%s\n' \"$output\" | grep -q 'Point clouds: saved' && printf '%s\n' \"$output\" | grep -q 'Point cloud max depth: 5' && test -f \"$outdir/point_cloud_0000.ply\" && python3 - \"$outdir/point_cloud_0000.ply\" <<'PY'\nimport sys\npath = sys.argv[1]\nwith open(path, 'r', encoding='utf-8') as f:\n    header = []\n    for line in f:\n        header.append(line)\n        if line == 'end_header\\n':\n            break\n    assert header[0] == 'ply\\n'\n    assert header[1] == 'format ascii 1.0\\n'\n    vertex_line = next(line for line in header if line.startswith('element vertex '))\n    vertex_count = int(vertex_line.split()[-1])\n    assert vertex_count > 0\n    assert 'property uchar red\\n' in header\n    seen = 0\n    for line in f:\n        z = float(line.split()[2])\n        assert 0.0 < z <= 5.0, z\n        seen += 1\n    assert seen == vertex_count\nPY"
    )

    if(OpenCV_ximgproc_FOUND)
        add_test(
            NAME stereo_sgbm_wls_point_clouds_smoke
            COMMAND /usr/bin/env bash -c
                "indir=\"${CMAKE_CURRENT_BINARY_DIR}/wls_point_cloud_input\"; outdir=\"${CMAKE_CURRENT_BINARY_DIR}/batch_wls_point_clouds\"; rm -rf \"$indir\" \"$outdir\"; mkdir -p \"$indir\"; cp ${CMAKE_CURRENT_SOURCE_DIR}/Examples/stereo/left_0000.png \"$indir/left_0000.png\"; cp ${CMAKE_CURRENT_SOURCE_DIR}/Examples/stereo/right_0000.png \"$indir/right_0000.png\"; output=\"$(${CMAKE_CURRENT_BINARY_DIR}/stereo_sgbm_3way --input \"$indir\" --camchain ${CMAKE_CURRENT_SOURCE_DIR}/stereo-camchain.yaml --output \"$outdir\" --scale 0.25 --save-point-clouds --wls-filter --wls-lambda 8000 --wls-sigma-color 1.5 2>&1)\"; status=$?; test $status -eq 0 && printf '%s\n' \"$output\" | grep -q 'WLS filter:  enabled' && test -f \"$outdir/point_cloud_0000.ply\""
        )
    endif()

    add_test(
        NAME stereo_sgbm_camchain_missing_file_fails
        COMMAND /usr/bin/env bash -c
            "output=\"$(${CMAKE_CURRENT_BINARY_DIR}/stereo_sgbm_3way --input ${CMAKE_CURRENT_SOURCE_DIR}/Examples/stereo --camchain ${CMAKE_CURRENT_SOURCE_DIR}/missing-camchain.yaml --output ${CMAKE_CURRENT_BINARY_DIR}/missing_camchain_batch 2>&1)\"; status=$?; test $status -ne 0 && printf '%s\n' \"$output\" | grep -q 'failed to read camchain'"
    )

    add_test(
        NAME stereo_sgbm_camchain_size_mismatch_fails
        COMMAND /usr/bin/env bash -c
            "output=\"$(${CMAKE_CURRENT_BINARY_DIR}/stereo_sgbm_3way --input ${CMAKE_CURRENT_SOURCE_DIR}/Examples/stereo --camchain ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/mismatched-camchain.yaml --output ${CMAKE_CURRENT_BINARY_DIR}/mismatched_camchain_batch 2>&1)\"; status=$?; test $status -ne 0 && printf '%s\n' \"$output\" | grep -q 'image size .* does not match camchain resolution'"
    )

    add_test(
        NAME stereo_sgbm_missing_input_dir_fails
        COMMAND /usr/bin/env bash -c
            "output=\"$(${CMAKE_CURRENT_BINARY_DIR}/stereo_sgbm_3way --input ${CMAKE_CURRENT_BINARY_DIR}/does-not-exist --output ${CMAKE_CURRENT_BINARY_DIR}/missing_input_batch 2>&1)\"; status=$?; test $status -ne 0 && printf '%s\n' \"$output\" | grep -q 'input path is not a directory'"
    )

    add_test(
        NAME stereo_sgbm_missing_pair_fails
        COMMAND /usr/bin/env bash -c
            "indir=\"${CMAKE_CURRENT_BINARY_DIR}/missing_pair_input\"; rm -rf \"$indir\"; mkdir -p \"$indir\"; cp ${CMAKE_CURRENT_SOURCE_DIR}/Examples/stereo/left_0000.png \"$indir/left_0000.png\"; output=\"$(${CMAKE_CURRENT_BINARY_DIR}/stereo_sgbm_3way --input \"$indir\" --output ${CMAKE_CURRENT_BINARY_DIR}/missing_pair_output 2>&1)\"; status=$?; test $status -ne 0 && printf '%s\n' \"$output\" | grep -q 'missing right image for index 0000'"
    )

    add_test(
        NAME stereo_sgbm_invalid_image_name_fails
        COMMAND /usr/bin/env bash -c
            "indir=\"${CMAKE_CURRENT_BINARY_DIR}/invalid_name_input\"; rm -rf \"$indir\"; mkdir -p \"$indir\"; cp ${CMAKE_CURRENT_SOURCE_DIR}/Examples/stereo/left_0000.png \"$indir/foo.png\"; output=\"$(${CMAKE_CURRENT_BINARY_DIR}/stereo_sgbm_3way --input \"$indir\" --output ${CMAKE_CURRENT_BINARY_DIR}/invalid_name_output 2>&1)\"; status=$?; test $status -ne 0 && printf '%s\n' \"$output\" | grep -q 'image file name must match left_<index> or right_<index>'"
    )

    add_test(
        NAME stereo_sgbm_output_file_fails
        COMMAND /usr/bin/env bash -c
            "outfile=\"${CMAKE_CURRENT_BINARY_DIR}/not_a_directory\"; rm -rf \"$outfile\"; printf 'x' > \"$outfile\"; output=\"$(${CMAKE_CURRENT_BINARY_DIR}/stereo_sgbm_3way --input ${CMAKE_CURRENT_SOURCE_DIR}/Examples/stereo --output \"$outfile\" 2>&1)\"; status=$?; test $status -ne 0 && printf '%s\n' \"$output\" | grep -q 'output path exists and is not a directory'"
    )
endif()
