cmake_minimum_required(VERSION 3.12)
project(axstreamer LANGUAGES C CXX VERSION 0.8)

find_package(PkgConfig)
pkg_check_modules(GLIB REQUIRED glib-2.0)
pkg_check_modules(GMODULE REQUIRED gmodule-2.0)
pkg_check_modules(GST REQUIRED gstreamer-1.0)
pkg_check_modules(GST_BASE REQUIRED gstreamer-base-1.0)
pkg_check_modules(GST_VIDEO REQUIRED gstreamer-video-1.0)
pkg_check_modules(GST_ALLOCATORS REQUIRED gstreamer-allocators-1.0)
pkg_check_modules(opencv4 REQUIRED opencv4)
pkg_check_modules(opencl opencl)

include_directories(
    ${GLIB_INCLUDE_DIRS}
    ${GMODULE_INCLUDE_DIRS}
    ${GST_INCLUDE_DIRS}
    ${GST_BASE_INCLUDE_DIRS}
    ${GST_VIDEO_INCLUDE_DIRS}
    ${GST_ALLOCATORS_INCLUDE_DIRS}
)
include_directories(SYSTEM ${opencv4_INCLUDE_DIRS})


set(SOURCE_FILES
    src/GstAlignedAllocator.cpp
    src/GstAxDataUtils.cpp
    src/GstAxDecode.cpp
    src/GstAxDistributor.cpp
    src/GstAxFunnel.cpp
    src/GstAxInference.cpp
    src/GstAxInferenceNet.cpp
    src/GstAxInPlace.cpp
    src/GstAxMeta.cpp
    src/GstAxPlugins.cpp
    src/GstAxStreamerUtils.cpp
    src/GstAxTransform.cpp
    src/GstAxOpenCLAllocator.cpp
    src/GstAxBufferPool.cpp
)
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    list(APPEND SOURCE_FILES src/GstAxDmaBufAllocator.cpp)
else()
    list(APPEND SOURCE_FILES src/GstAxNoDmaBufAllocator.cpp)
endif()
add_library(gstaxstreamer SHARED ${SOURCE_FILES})

target_link_libraries(gstaxstreamer PUBLIC
    ${GLIB_LIBRARIES}
    ${GMODULE_LIBRARIES}
    ${GST_LIBRARIES}
    ${GST_BASE_LIBRARIES}
    ${GST_VIDEO_LIBRARIES}
    ${GST_ALLOCATORS_LIBRARIES}
    axstreamer
)

target_link_directories(gstaxstreamer PUBLIC
    ${GLIB_LIBRARY_DIRS}
    ${GMODULE_LIBRARY_DIRS}
    ${GST_LIBRARY_DIRS}
)

target_include_directories(gstaxstreamer PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
set_target_properties(gstaxstreamer
    PROPERTIES
    INSTALL_RPATH_USE_LINK_PATH TRUE
    INSTALL_RPATH "$ORIGIN"
)

# [tracy] Optional Tracy instrumentation, gated by the tree-wide AX_ENABLE_TRACY
# option (see operators/CMakeLists.txt), which resolves Tracy::TracyClient.
#
# This MUST match axstreamer's configuration. AxStreamerUtils.hpp defines the
# Loaded{Transform,InPlace,Decode} wrappers INLINE and this target instantiates
# them (GstAxTransform.cpp, GstAxInPlace.cpp, GstAxDecode.cpp). If only axstreamer
# defined AX_ENABLE_TRACY, the same inline method would be compiled instrumented
# in one target and un-instrumented here: an ODR violation where the linker
# picks one arbitrarily and the zones may silently not fire. This target also has
# its own zones now (the three GstAx* per-frame entry points).
#
# Linked PRIVATE: Tracy stays an implementation detail of gstaxstreamer and does
# not appear in its public link interface. The Tracy::TracyClient imported
# target already propagates TRACY_ENABLE, so only AX_ENABLE_TRACY is added here.
if(AX_ENABLE_TRACY)
    target_link_libraries(gstaxstreamer PRIVATE Tracy::TracyClient)
    target_compile_definitions(gstaxstreamer PRIVATE AX_ENABLE_TRACY)
    message(STATUS "gstaxstreamer: Tracy instrumentation ENABLED")
endif()
