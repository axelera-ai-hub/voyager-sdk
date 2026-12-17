# Copyright Axelera AI, 2025
cmake_minimum_required(VERSION 3.12)
project(axstreamer LANGUAGES C CXX VERSION 0.8)

find_package(PkgConfig)
pkg_check_modules(opencv4 REQUIRED opencv4)
pkg_check_modules(OpenCL OpenCL)

#  Vulkan compute is optional: the same kernels are also generated as GLSL and
#  run on Vulkan, for targets whose OpenCL is unusable. Without the Vulkan
#  headers the backend is simply absent, and nothing else changes.
find_package(Vulkan QUIET)
pkg_check_modules(axruntime REQUIRED axruntime)

pkg_check_modules(FFMPEG REQUIRED
    libavcodec
    libavformat
    libswscale
    libavutil
)

set(SOURCE_FILES
    src/AxFilterDetections.cpp
    src/AxInference.cpp
    src/AxInferenceAxRuntime.cpp
    src/AxInferenceNet.cpp
    src/AxLog.cpp
    src/AxNms.cpp
    src/AxGlslKernels.cpp
    src/AxGlslang.cpp
    src/AxVulkanFrame.cpp
    src/AxOpenCl.cpp
    src/AxOpenClExtensions.cpp
    src/AxOpenCVRender.cpp
    src/AxOpenCVVideoDecoder.cpp
    src/AxFFMpegVideoDecoder.cpp
    src/AxOpUtils.cpp
    src/AxStreamerUtils.cpp
    src/AxOpenCLAllocator.cpp
    src/AxVideoBuffer.cpp
    src/AxVulkanCompute.cpp
)
add_library(axstreamer SHARED ${SOURCE_FILES})

if(Vulkan_FOUND)
    target_compile_definitions(axstreamer PUBLIC AXSTREAMER_HAS_VULKAN_COMPUTE)
    target_link_libraries(axstreamer PUBLIC Vulkan::Vulkan ${CMAKE_DL_LIBS})
    message(STATUS "axstreamer: Vulkan compute backend enabled")
else()
    message(STATUS "axstreamer: no Vulkan headers, compute backend omitted")
endif()

target_include_directories(axstreamer SYSTEM PUBLIC
    ${opencv4_INCLUDE_DIRS}
)
target_include_directories(axstreamer PUBLIC
    ${OpenCL_INCLUDE_DIRS}
    ${axruntime_INCLUDE_DIRS}/include
)

target_link_libraries(axstreamer PUBLIC
    ${opencv4_LIBRARIES}
    ${OpenCL_LIBRARIES}
    ${axruntime_LIBRARIES}
    ${FFMPEG_LIBRARIES}
)

target_link_directories(axstreamer PUBLIC
    ${opencv4_LIBRARY_DIRS}
    ${OpenCL_LIBRARY_DIRS}
    ${axruntime_LIBRARY_DIRS}
)

# [tracy] Optional Tracy instrumentation, gated by the tree-wide AX_ENABLE_TRACY
# option (see operators/CMakeLists.txt), which resolves Tracy::TracyClient.
#
# Linked PRIVATE: Tracy stays an implementation detail of axstreamer and does
# not appear in its public link interface. The Tracy::TracyClient imported
# target already propagates TRACY_ENABLE, so only AX_ENABLE_TRACY is added here.
if(AX_ENABLE_TRACY)
    target_link_libraries(axstreamer PRIVATE Tracy::TracyClient)
    target_compile_definitions(axstreamer PRIVATE AX_ENABLE_TRACY)
    message(STATUS "axstreamer: Tracy instrumentation ENABLED")
else()
    # [tracy] An earlier build with the option installed the Tracy client into lib/,
    # and an install never removes a file, so without this it would stay next to the
    # libraries of a build that has no Tracy. runtime2 keeps a copy of its own, so
    # removing this one leaves a Tracy runtime2 loadable.
    install(CODE [[
        file(GLOB _ax_tracy_stale
            "${CMAKE_INSTALL_PREFIX}/lib/libTracyClient.so*"
            "${CMAKE_INSTALL_PREFIX}/lib/AxTracyClient.cmake")
        if(_ax_tracy_stale)
            file(REMOVE ${_ax_tracy_stale})
            message(STATUS "Removed Tracy files of an earlier AX_ENABLE_TRACY=ON build: ${_ax_tracy_stale}")
        endif()
    ]])
endif()
# [tracy] Libraries that earlier Tracy builds installed and no build makes any more.
install(CODE [[
    file(GLOB _ax_tracy_retired
        "${CMAKE_INSTALL_PREFIX}/lib/libaxtracyhooks.so"
        "${CMAKE_INSTALL_PREFIX}/lib/libaxtracydrv.so")
    if(_ax_tracy_retired)
        file(REMOVE ${_ax_tracy_retired})
    endif()
]])

target_include_directories(axstreamer PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${axruntime_INCLUDE_DIRS}
)
set_target_properties(axstreamer
    PROPERTIES
    INSTALL_RPATH_USE_LINK_PATH TRUE
    INSTALL_RPATH "$ORIGIN"
)

#  runtime2's libruntime2_core.so builds the same headers (the kernel text, ax_nms),
#  and ax_cl_kernels::utils is GNU-unique, so an exported copy binds to whichever
#  library loaded first. Keeping them local makes this library use its own.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(AXSTREAMER_VERSION_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/axstreamer.map")
    target_link_options(axstreamer PRIVATE "LINKER:--version-script=${AXSTREAMER_VERSION_SCRIPT}")
    set_property(TARGET axstreamer APPEND PROPERTY LINK_DEPENDS "${AXSTREAMER_VERSION_SCRIPT}")
endif()
