// Copyright Axelera AI, 2024
#include "unittest_ax_common.h"

#include <algorithm>
#include <iostream>
#include <memory>
#include <sstream>

namespace
{
TEST(Conversions, rgb2bgr)
{
  std::unordered_map<std::string, std::string> input = {
    { "format", "bgra" },
  };
  auto xform = Ax::LoadTransform("colorconvert", input);
  auto in_buf = std::vector<uint8_t>{ 0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 0, 9, 10,
    11, 0, 12, 13, 14, 0, 15, 16, 17, 0, 18, 19, 20, 0, 21, 22, 23, 0, 24, 25,
    26, 0, 27, 28, 29, 0, 30, 31, 32, 0, 33, 34, 35, 0, 36, 37, 38, 0, 39, 40,
    41, 0, 42, 43, 44, 0, 45, 46, 47, 0 };

  auto out_buf = std::vector<uint8_t>(in_buf.size());
  auto expected = std::vector<uint8_t>{ 2, 1, 0, 0, 5, 4, 3, 0, 8, 7, 6, 0, 11,
    10, 9, 0, 14, 13, 12, 0, 17, 16, 15, 0, 20, 19, 18, 0, 23, 22, 21, 0, 26,
    25, 24, 0, 29, 28, 27, 0, 32, 31, 30, 0, 35, 34, 33, 0, 38, 37, 36, 0, 41,
    40, 39, 0, 44, 43, 42, 0, 47, 46, 45, 0 };

  std::vector<size_t> strides{ 8 * 4 };
  std::vector<size_t> offsets{ 0 };

  auto in = AxVideoInterface{ { 8, 2, int(strides[0]), 0, AxVideoFormat::RGBA },
    in_buf.data(), strides, offsets, -1 };

  auto out = AxVideoInterface{ { 8, 2, 8 * 4, 0, AxVideoFormat::BGRA },
    out_buf.data(), { 8 * 4 }, { 0 }, -1 };
  Ax::MetaMap metadata;
  xform->transform(in, out, 0, 1, metadata);
  ASSERT_EQ(out_buf, expected);
}

TEST(Conversions, bgr2rgb)
{
  std::unordered_map<std::string, std::string> input = {
    { "format", "rgba" },
  };
  auto xform = Ax::LoadTransform("colorconvert", input);
  auto in_buf = std::vector<uint8_t>{ 0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 0, 9, 10,
    11, 0, 12, 13, 14, 0, 15, 16, 17, 0, 18, 19, 20, 0, 21, 22, 23, 0, 24, 25,
    26, 0, 27, 28, 29, 0, 30, 31, 32, 0, 33, 34, 35, 0, 36, 37, 38, 0, 39, 40,
    41, 0, 42, 43, 44, 0, 45, 46, 47, 0 };

  auto out_buf = std::vector<uint8_t>(in_buf.size());
  auto expected = std::vector<uint8_t>{ 2, 1, 0, 0, 5, 4, 3, 0, 8, 7, 6, 0, 11,
    10, 9, 0, 14, 13, 12, 0, 17, 16, 15, 0, 20, 19, 18, 0, 23, 22, 21, 0, 26,
    25, 24, 0, 29, 28, 27, 0, 32, 31, 30, 0, 35, 34, 33, 0, 38, 37, 36, 0, 41,
    40, 39, 0, 44, 43, 42, 0, 47, 46, 45, 0 };

  std::vector<size_t> strides{ 8 * 4 };
  std::vector<size_t> offsets{ 0 };

  auto in = AxVideoInterface{ { 8, 2, int(strides[0]), 0, AxVideoFormat::BGRA },
    in_buf.data(), strides, offsets, -1 };

  auto out = AxVideoInterface{ { 8, 2, 8 * 4, 0, AxVideoFormat::RGBA },
    out_buf.data(), { 8 * 4 }, { 0 }, -1 };
  Ax::MetaMap metadata;
  xform->transform(in, out, 0, 1, metadata);
  ASSERT_EQ(out_buf, expected);
}

TEST(Conversion, yuyv2rgb)
{
  std::unordered_map<std::string, std::string> input = {
    { "format", "rgba" },
  };
  auto xform = Ax::LoadTransform("colorconvert", input);
  auto in_buf = std::vector<uint8_t>{
    // clang-format off
    0x98, 0x3a, 0x98, 0xc9, 0x98, 0x3a, 0x98, 0xc9, 0x98, 0x3a, 0x98, 0xc9,
    0x98, 0x3a, 0x98, 0xc9, 0x98, 0x3a, 0x98, 0xc9, 0x98, 0x3a, 0x98, 0xc9,
    // clang-format on
  };

  auto out_buf = std::vector<uint8_t>(in_buf.size() * 2, 0x99);
  auto expected = std::vector<uint8_t>{
    // clang-format off
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    // clang-format on
  };

  std::vector<size_t> strides{ 12 };
  std::vector<size_t> offsets{ 0 };

  auto in = AxVideoInterface{ { 6, 2, int(strides[0]), 0, AxVideoFormat::YUY2 },
    in_buf.data(), strides, offsets, -1 };

  auto out = AxVideoInterface{ { 6, 2, 6 * 4, 0, AxVideoFormat::RGBA },
    out_buf.data(), { 6 * 4 }, { 0 }, -1 };
  Ax::MetaMap metadata;
  xform->transform(in, out, 0, 1, metadata);
  ASSERT_EQ(out_buf, expected);
}

TEST(Conversion, i4202rgb)
{
  std::unordered_map<std::string, std::string> input = {
    { "format", "rgba" },
  };
  auto xform = Ax::LoadTransform("colorconvert", input);
  auto in_buf = std::vector<uint8_t>{
    // clang-format off
    0x98, 0x98, 0x98, 0x98, 0x98, 0x98,
    0x98, 0x98, 0x98, 0x98, 0x98, 0x98,
    0x3A, 0x3A, 0x3A, 0xC9, 0xC9, 0xC9,
    // clang-format on
  };

  auto out_buf = std::vector<uint8_t>(in_buf.size() / 3 * 2 * 4, 0x99);
  auto expected = std::vector<uint8_t>{
    // clang-format off
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    // clang-format on
  };

  std::vector<size_t> strides{ 6, 3, 3 };
  std::vector<size_t> offsets{ 0, 12, 15 };

  auto in = AxVideoInterface{ { 6, 2, int(strides[0]), 0, AxVideoFormat::I420 },
    in_buf.data(), strides, offsets, -1 };

  auto out = AxVideoInterface{ { 6, 2, 6 * 4, 0, AxVideoFormat::RGBA },
    out_buf.data(), { 6 * 4 }, { 0 }, -1 };
  Ax::MetaMap metadata;
  xform->transform(in, out, 0, 1, metadata);
  ASSERT_EQ(out_buf, expected);
}

TEST(Conversion, i4202rgb_planes_not_contiguous)
{
  std::unordered_map<std::string, std::string> input = {
    { "format", "rgba" },
  };
  auto xform = Ax::LoadTransform("colorconvert", input);
  //  As FFmpeg lays out a frame: padding after the Y and U planes
  auto in_buf = std::vector<uint8_t>{
    // clang-format off
    0x98, 0x98, 0x98, 0x98, 0x98, 0x98,
    0x98, 0x98, 0x98, 0x98, 0x98, 0x98,
    0x00, 0x00, 0x00, 0x00,
    0x3A, 0x3A, 0x3A, 0x00,
    0xC9, 0xC9, 0xC9,
    // clang-format on
  };

  auto out_buf = std::vector<uint8_t>(6 * 2 * 4, 0x99);
  auto expected = std::vector<uint8_t>{
    // clang-format off
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    // clang-format on
  };

  std::vector<size_t> strides{ 6, 3, 3 };
  std::vector<size_t> offsets{ 0, 16, 20 };

  auto in = AxVideoInterface{ { 6, 2, static_cast<int>(strides[0]), 0, AxVideoFormat::I420 },
    in_buf.data(), strides, offsets, -1 };

  auto out = AxVideoInterface{ { 6, 2, 6 * 4, 0, AxVideoFormat::RGBA },
    out_buf.data(), { 6 * 4 }, { 0 }, -1 };
  Ax::MetaMap metadata;
  xform->transform(in, out, 0, 1, metadata);
  ASSERT_EQ(out_buf, expected);
}

TEST(Conversion, i4202rgb_padded_strides_match_packed)
{
  //  6x4 I420 with every row distinct, laid out as FFmpeg does: each plane's
  //  stride wider than its width, and gaps between the planes.
  constexpr int width = 6;
  constexpr int height = 4;
  std::vector<uint8_t> packed;
  for (int row = 0; row != height; ++row) {
    for (int col = 0; col != width; ++col) {
      packed.push_back(static_cast<uint8_t>(40 + 30 * row + 5 * col));
    }
  }
  for (int plane = 0; plane != 2; ++plane) {
    for (int row = 0; row != height / 2; ++row) {
      for (int col = 0; col != width / 2; ++col) {
        packed.push_back(static_cast<uint8_t>(60 + 70 * plane + 40 * row + 9 * col));
      }
    }
  }
  const std::vector<size_t> strides{ 8, 4, 4 };
  const std::vector<size_t> offsets{ 0, 8 * height + 8, 8 * height + 8 + 4 * 2 + 4 };
  std::vector<uint8_t> padded(offsets[2] + strides[2] * (height / 2), 0xEE);
  const uint8_t *src = packed.data();
  for (int plane = 0; plane != 3; ++plane) {
    const int plane_width = plane == 0 ? width : width / 2;
    const int plane_height = plane == 0 ? height : height / 2;
    for (int row = 0; row != plane_height; ++row) {
      std::copy_n(src, plane_width, padded.begin() + offsets[plane] + row * strides[plane]);
      src += plane_width;
    }
  }

  auto xform = Ax::LoadTransform("colorconvert", { { "format", "rgba" } });
  auto convert = [&](std::vector<uint8_t> &buf, std::vector<size_t> plane_strides,
                     std::vector<size_t> plane_offsets) {
    std::vector<uint8_t> rgba(size_t{ width } * height * 4);
    auto in = AxVideoInterface{ { width, height, static_cast<int>(plane_strides[0]),
                                    0, AxVideoFormat::I420 },
      buf.data(), std::move(plane_strides), std::move(plane_offsets), -1 };
    auto out = AxVideoInterface{ { width, height, width * 4, 0, AxVideoFormat::RGBA },
      rgba.data(), { size_t{ width } * 4 }, { 0 }, -1 };
    Ax::MetaMap metadata;
    xform->transform(in, out, 0, 1, metadata);
    return rgba;
  };
  const auto from_packed = convert(packed, { width, width / 2, width / 2 },
      { 0, size_t{ width } * height, size_t{ width } * height * 5 / 4 });
  ASSERT_EQ(convert(padded, strides, offsets), from_packed);
}

TEST(Conversion, planes_not_contiguous_warns_once_per_format)
{
  static Ax::Logger logger(Ax::Severity::warning);
  auto plugin = Ax::load_plugin(logger, "transform_colorconvert", "format:rgba");
  auto *xform = dynamic_cast<Ax::Transform *>(plugin.get());
  ASSERT_NE(xform, nullptr);
  //  A gap after the Y plane makes both frames non-contiguous
  auto i420_buf = std::vector<uint8_t>(6 * 2 + 4 + 4 + 3, 0x80);
  auto i420 = AxVideoInterface{ { 6, 2, 6, 0, AxVideoFormat::I420 },
    i420_buf.data(), { 6, 3, 3 }, { 0, 16, 20 }, -1 };
  auto nv12_buf = std::vector<uint8_t>(6 * 2 + 4 + 6, 0x80);
  auto nv12 = AxVideoInterface{ { 6, 2, 6, 0, AxVideoFormat::NV12 },
    nv12_buf.data(), { 6, 6 }, { 0, 16 }, -1 };
  auto out_buf = std::vector<uint8_t>(size_t{ 6 } * 2 * 4);
  auto out = AxVideoInterface{ { 6, 2, 6 * 4, 0, AxVideoFormat::RGBA },
    out_buf.data(), { size_t{ 6 } * 4 }, { 0 }, -1 };
  Ax::MetaMap metadata;

  //  Capture std::clog itself: once a GStreamer element has been made in this
  //  process, std::clog no longer writes to stderr. Restore it even if
  //  transform throws, or later tests log to a dead stream.
  std::stringstream captured;
  {
    const std::unique_ptr<std::streambuf, void (*)(std::streambuf *)> restore(
        std::clog.rdbuf(captured.rdbuf()),
        [](std::streambuf *previous) { std::clog.rdbuf(previous); });
    for (const auto &in : { nv12, nv12, i420, i420 }) {
      xform->transform(in, out, 0, 1, metadata);
    }
  }
  const auto log = captured.str();

  auto count = [&log](const std::string &warning) {
    int n = 0;
    for (auto pos = log.find(warning); pos != std::string::npos;
         pos = log.find(warning, pos + 1)) {
      ++n;
    }
    return n;
  };
  EXPECT_EQ(count("non contiguous NV12 planes"), 1) << log;
  EXPECT_EQ(count("non contiguous I420 planes"), 1) << log;
}

TEST(Conversion, y42b2rgb)
{
  std::unordered_map<std::string, std::string> input = {
    { "format", "rgba" },
  };
  auto xform = Ax::LoadTransform("colorconvert", input);
  auto in_buf = std::vector<uint8_t>{
    // clang-format off
    // Y plane: 6x2 = 12 bytes
    0x98, 0x98, 0x98, 0x98, 0x98, 0x98,
    0x98, 0x98, 0x98, 0x98, 0x98, 0x98,
    // U plane: 3x2 = 6 bytes (half horizontal resolution, full vertical)
    0x3A, 0x3A, 0x3A,
    0x3A, 0x3A, 0x3A,
    // V plane: 3x2 = 6 bytes
    0xC9, 0xC9, 0xC9,
    0xC9, 0xC9, 0xC9,
    // clang-format on
  };

  auto out_buf = std::vector<uint8_t>(6 * 2 * 4, 0x99);
  auto expected = std::vector<uint8_t>{
    // clang-format off
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    // clang-format on
  };

  std::vector<size_t> strides{ 6, 3, 3 };
  std::vector<size_t> offsets{ 0, 12, 18 };

  auto in = AxVideoInterface{ { 6, 2, int(strides[0]), 0, AxVideoFormat::Y42B },
    in_buf.data(), strides, offsets, -1 };

  auto out = AxVideoInterface{ { 6, 2, 6 * 4, 0, AxVideoFormat::RGBA },
    out_buf.data(), { 6 * 4 }, { 0 }, -1 };
  Ax::MetaMap metadata;
  xform->transform(in, out, 0, 1, metadata);
  ASSERT_EQ(out_buf, expected);
}

TEST(Conversion, y4442rgb)
{
  std::unordered_map<std::string, std::string> input = {
    { "format", "rgba" },
  };
  auto xform = Ax::LoadTransform("colorconvert", input);
  auto in_buf = std::vector<uint8_t>{
    // clang-format off
    // Y plane: 6x2 = 12 bytes
    0x98, 0x98, 0x98, 0x98, 0x98, 0x98,
    0x98, 0x98, 0x98, 0x98, 0x98, 0x98,
    // U plane: 6x2 = 12 bytes (full resolution, no subsampling)
    0x3A, 0x3A, 0x3A, 0x3A, 0x3A, 0x3A,
    0x3A, 0x3A, 0x3A, 0x3A, 0x3A, 0x3A,
    // V plane: 6x2 = 12 bytes
    0xC9, 0xC9, 0xC9, 0xC9, 0xC9, 0xC9,
    0xC9, 0xC9, 0xC9, 0xC9, 0xC9, 0xC9,
    // clang-format on
  };

  auto out_buf = std::vector<uint8_t>(6 * 2 * 4, 0x99);
  // NOTE: unlike i4202rgb/nv12torgb/y42b2rgb/yuyv2rgb (which all produce
  // 0x7F,0xFE,0x91 for this same Y/U/V input), Y444 goes through
  // merge_y444_to_bgr -> cv::COLOR_YUV2BGR, which is OpenCV's generic
  // *full-range* YUV formula rather than the *video-range* (BT.601 limited
  // range) formula the _NV12/_I420/_YUY2-suffixed codes use. This CPU
  // fallback path (only hit with --disable-opencl --disable-vaapi) is
  // therefore not colour-exact with the OpenCL colorconvert_cl path for
  // Y444; matching that would need a hand-rolled video-range conversion.
  auto expected = std::vector<uint8_t>{
    // clang-format off
    0xEB, 0x89, 0x0A, 0xFF, 0xEB, 0x89, 0x0A, 0xFF, 0xEB, 0x89, 0x0A, 0xFF,
    0xEB, 0x89, 0x0A, 0xFF, 0xEB, 0x89, 0x0A, 0xFF, 0xEB, 0x89, 0x0A, 0xFF,
    0xEB, 0x89, 0x0A, 0xFF, 0xEB, 0x89, 0x0A, 0xFF, 0xEB, 0x89, 0x0A, 0xFF,
    0xEB, 0x89, 0x0A, 0xFF, 0xEB, 0x89, 0x0A, 0xFF, 0xEB, 0x89, 0x0A, 0xFF,
    // clang-format on
  };

  std::vector<size_t> strides{ 6, 6, 6 };
  std::vector<size_t> offsets{ 0, 12, 24 };

  auto in = AxVideoInterface{ { 6, 2, int(strides[0]), 0, AxVideoFormat::Y444 },
    in_buf.data(), strides, offsets, -1 };

  auto out = AxVideoInterface{ { 6, 2, 6 * 4, 0, AxVideoFormat::RGBA },
    out_buf.data(), { 6 * 4 }, { 0 }, -1 };
  Ax::MetaMap metadata;
  xform->transform(in, out, 0, 1, metadata);
  ASSERT_EQ(out_buf, expected);
}

TEST(Conversion, y4442bgr)
{
  std::unordered_map<std::string, std::string> input = {
    { "format", "bgr" },
  };
  auto xform = Ax::LoadTransform("colorconvert", input);
  auto in_buf = std::vector<uint8_t>{
    // clang-format off
    0x98, 0x98, 0x98, 0x98, 0x98, 0x98,
    0x98, 0x98, 0x98, 0x98, 0x98, 0x98,
    0x3A, 0x3A, 0x3A, 0x3A, 0x3A, 0x3A,
    0x3A, 0x3A, 0x3A, 0x3A, 0x3A, 0x3A,
    0xC9, 0xC9, 0xC9, 0xC9, 0xC9, 0xC9,
    0xC9, 0xC9, 0xC9, 0xC9, 0xC9, 0xC9,
    // clang-format on
  };

  // Exercises the in_format == out_format (BGR) edge case introduced by
  // merge_y444_to_bgr's override, which bypasses cv::cvtColor entirely.
  // See the NOTE in y4442rgb: this CPU path uses OpenCV's generic full-range
  // YUV formula, so the values here are BGR, not the reverse of y4442rgb's
  // RGB bytes (as they would be for i4202rgb-style video-range conversions).
  auto out_buf = std::vector<uint8_t>(6 * 2 * 3, 0x99);
  auto expected = std::vector<uint8_t>{
    // clang-format off
    0x0A, 0x89, 0xEB, 0x0A, 0x89, 0xEB, 0x0A, 0x89, 0xEB, 0x0A, 0x89, 0xEB, 0x0A, 0x89, 0xEB, 0x0A, 0x89, 0xEB,
    0x0A, 0x89, 0xEB, 0x0A, 0x89, 0xEB, 0x0A, 0x89, 0xEB, 0x0A, 0x89, 0xEB, 0x0A, 0x89, 0xEB, 0x0A, 0x89, 0xEB,
    // clang-format on
  };

  std::vector<size_t> strides{ 6, 6, 6 };
  std::vector<size_t> offsets{ 0, 12, 24 };

  auto in = AxVideoInterface{ { 6, 2, int(strides[0]), 0, AxVideoFormat::Y444 },
    in_buf.data(), strides, offsets, -1 };

  auto out = AxVideoInterface{ { 6, 2, 6 * 3, 0, AxVideoFormat::BGR },
    out_buf.data(), { 6 * 3 }, { 0 }, -1 };
  Ax::MetaMap metadata;
  xform->transform(in, out, 0, 1, metadata);
  ASSERT_EQ(out_buf, expected);
}

TEST(Conversion, nv12torgb)
{
  std::unordered_map<std::string, std::string> input = {
    { "format", "rgba" },
  };
  auto xform = Ax::LoadTransform("colorconvert", input);
  auto in_buf = std::vector<uint8_t>{
    // clang-format off
    0x98, 0x98, 0x98, 0x98, 0x98, 0x98,
    0x98, 0x98, 0x98, 0x98, 0x98, 0x98,
    0x3A, 0xc9, 0x3A, 0xc9, 0x3A, 0xc9,
    // clang-format on
  };

  auto out_buf = std::vector<uint8_t>(in_buf.size() / 3 * 2 * 4, 0x99);
  auto expected = std::vector<uint8_t>{
    // clang-format off
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF, 0xFF, 0x7E, 0x11, 0xFF,
    // clang-format on
  };

  std::vector<size_t> strides{ 6, 6 };
  std::vector<size_t> offsets{ 0, 12 };

  auto in = AxVideoInterface{ { 6, 2, int(strides[0]), 0, AxVideoFormat::NV12 },
    in_buf.data(), strides, offsets, -1 };

  auto out = AxVideoInterface{ { 6, 2, 6 * 4, 0, AxVideoFormat::RGBA },
    out_buf.data(), { 6 * 4 }, { 0 }, -1 };
  Ax::MetaMap metadata;
  xform->transform(in, out, 0, 1, metadata);
  ASSERT_EQ(out_buf, expected);
}

// Test for RGB to GRAY conversion
TEST(Conversion, rgb2gray)
{
  std::unordered_map<std::string, std::string> input = {
    { "format", "gray" },
  };
  auto xform = Ax::LoadTransform("colorconvert", input);
  auto in_buf = std::vector<uint8_t>{
    255, 0, 0, // Red
    0, 255, 0, // Green
    0, 0, 255, // Blue
    255, 255, 255 // White
  };

  // Gray output should be 1 byte per pixel
  auto out_buf = std::vector<uint8_t>(4, 0);
  auto expected = std::vector<uint8_t>{
    76, // Red (0.299*255 = 76)
    150, // Green (0.587*255 = 149.7 -> 150, different to OpenCL)
    29, // Blue (0.114*255 = 29)
    255 // White (0.299*255 + 0.587*255 + 0.114*255 = 255)
  };

  auto in = AxVideoInterface{ { 1, 4, 3, 0, AxVideoFormat::RGB }, in_buf.data(),
    { 3 }, { 0 }, -1 };

  auto out = AxVideoInterface{ { 1, 4, 1, 0, AxVideoFormat::GRAY8 },
    out_buf.data(), { 1 }, { 0 }, -1 };

  Ax::MetaMap metadata;
  xform->transform(in, out, 0, 1, metadata);
  ASSERT_EQ(out_buf, expected);
}

// Test for BGRA to GRAY conversion
TEST(Conversion, bgra2gray)
{
  std::unordered_map<std::string, std::string> input = {
    { "format", "gray" },
  };
  auto xform = Ax::LoadTransform("colorconvert", input);
  auto in_buf = std::vector<uint8_t>{ 255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255,
    255, 255, 255, 255, 255 };

  // Gray output should be 1 byte per pixel
  auto out_buf = std::vector<uint8_t>(4, 0);
  auto expected = std::vector<uint8_t>{
    29, // Blue (0.114*255 = 29)
    150, // Green (0.587*255 = 149.7 -> 150, different to OpenCL)
    76, // Red (0.299*255 = 76)
    255 // White (0.114*255 + 0.587*255 + 0.299*255 = 255)
  };

  std::vector<size_t> strides{ 16 }; // 4 pixels * 4 bytes
  std::vector<size_t> offsets{ 0 };

  auto in = AxVideoInterface{ { 4, 1, int(strides[0]), 0, AxVideoFormat::BGRA },
    in_buf.data(), strides, offsets, -1 };

  auto out = AxVideoInterface{ { 4, 1, 4, 0, AxVideoFormat::GRAY8 },
    out_buf.data(), { 4 }, { 0 }, -1 };

  Ax::MetaMap metadata;

  xform->transform(in, out, 0, 1, metadata);
  ASSERT_EQ(out_buf, expected);
}

// Test for YUY2 to GRAY conversion
TEST(Conversion, yuyv2gray)
{
  std::unordered_map<std::string, std::string> input = {
    { "format", "gray" },
  };
  auto xform = Ax::LoadTransform("colorconvert", input);

  // YUYV format: Y0 U0 Y1 V0
  auto in_buf = std::vector<uint8_t>{
    // Y0  U0  Y1  V0
    100, 128, 150, 128, // First macropixel
    200, 128, 250, 128 // Second macropixel
  };

  // Gray output should extract just the Y values
  auto out_buf = std::vector<uint8_t>(4, 0);
  auto expected = std::vector<uint8_t>{
    100, 150, 200, 250 // The 4 Y values from the YUYV input
  };

  std::vector<size_t> strides{ 8 }; // 2 macropixels * 4 bytes
  std::vector<size_t> offsets{ 0 };

  auto in = AxVideoInterface{ { 4, 1, int(strides[0]), 0, AxVideoFormat::YUY2 },
    in_buf.data(), strides, offsets, -1 };

  auto out = AxVideoInterface{ { 4, 1, 4, 0, AxVideoFormat::GRAY8 },
    out_buf.data(), { 4 }, { 0 }, -1 };

  Ax::MetaMap metadata;

  xform->transform(in, out, 0, 1, metadata);
  ASSERT_EQ(out_buf, expected);
}

// Test that NV16 input is rejected with clear error message
TEST(Conversion, nv16_rejected)
{
  std::unordered_map<std::string, std::string> input = {
    { "format", "rgba" },
  };
  auto xform = Ax::LoadTransform("colorconvert", input);

  auto in_buf = std::vector<uint8_t>(640 * 480 * 2); // NV16 size
  auto out_buf = std::vector<uint8_t>(640 * 480 * 4, 0);

  std::vector<size_t> strides{ 640, 640 };
  std::vector<size_t> offsets{ 0, 640 * 480 };

  auto in = AxVideoInterface{ { 640, 480, int(strides[0]), 0, AxVideoFormat::NV16 },
    in_buf.data(), strides, offsets, -1 };

  auto out = AxVideoInterface{ { 640, 480, 640 * 4, 0, AxVideoFormat::RGBA },
    out_buf.data(), { 640 * 4 }, { 0 }, -1 };

  Ax::MetaMap metadata;

  // Should throw an exception indicating NV16 is not supported
  ASSERT_THROW(
      {
        try {
          xform->transform(in, out, 0, 1, metadata);
        } catch (const std::runtime_error &e) {
          // Verify the error message mentions NV16 and suggests OpenCL
          EXPECT_TRUE(std::string(e.what()).find("NV16") != std::string::npos);
          EXPECT_TRUE(std::string(e.what()).find("colorconvert_cl") != std::string::npos);
          throw;
        }
      },
      std::runtime_error);
}
} // namespace
