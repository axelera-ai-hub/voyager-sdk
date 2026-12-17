// Copyright Axelera AI, 2024
#include "unittest_ax_common.h"

namespace
{
class ColorFormatFixture : public ::testing::TestWithParam<FormatParam>
{
};

INSTANTIATE_TEST_SUITE_P(PerspectiveTestSuite, ColorFormatFixture,
    ::testing::Values(
        FormatParam{ AxVideoFormat::RGB, 3 }, FormatParam{ AxVideoFormat::BGR, 4 },
        FormatParam{ AxVideoFormat::RGB, 5 }, FormatParam{ AxVideoFormat::GRAY8, 5 }/*,
        FormatParam{ AxVideoFormat::I420, 0 }, FormatParam{ AxVideoFormat::YUY2, 0 }*/ ));

TEST_P(ColorFormatFixture, color_fusing_test)
{
  FormatParam format = GetParam();
  if (!have_backend_for_cl_operators()) {
    GTEST_SKIP();
  }
  std::unordered_map<std::string, std::string> input = {
    { "matrix", "1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0" },
    { "format", std::to_string(format.out_format) },
  };

  auto xform = Ax::LoadTransform("perspective_cl", input);

  auto out_bbp = (format.out_format == 5) ? 1 : 3;
  auto in_bbp = (format.format == AxVideoFormat::GRAY8) ? 1 : 3;
  std::vector<int8_t> in_buf(1920 * 1080 * in_bbp, 0);
  std::vector<int8_t> out_buf(1920 * 1080 * out_bbp, 0);
  std::iota(in_buf.begin(), in_buf.end(), 1);

  std::vector<size_t> strides;
  std::vector<size_t> offsets;
  if (format.format == AxVideoFormat::NV12) {
    strides = { 1920, 1920 };
    offsets = { 0, 1920 * 1080 };
  } else if (format.format == AxVideoFormat::I420) {
    strides = { 1920, 1920 / 2, 1920 / 2 };
    offsets = { 0, 1920 * 1080, 1920 * 1080 * 5 / 4 };
  } else if (format.format == AxVideoFormat::YUY2) {
    strides = { 1920 * 2 };
    offsets = { 0 };
  } else if (format.format == AxVideoFormat::RGB || format.format == AxVideoFormat::BGR) {
    strides = { 1920 * 3 };
    offsets = { 0 };
  } else if (format.format == AxVideoFormat::GRAY8) {
    strides = { 1920 };
    offsets = { 0 };
  } else {
    strides = { 1920 * 4 };
    offsets = { 0 };
  }

  auto in = AxVideoInterface{ { 1920, 1080, int(strides[0]), 0, format.format },
    in_buf.data(), strides, offsets, -1 };

  auto out = AxVideoInterface{ { 1920, 1080, 1920 * out_bbp, 0,
                                   format.out_format == 4 ? AxVideoFormat::BGR :
                                   format.out_format == 5 ? AxVideoFormat::GRAY8 :
                                                            AxVideoFormat::RGB },
    out_buf.data(), { 1920 * static_cast<size_t>(out_bbp) }, { 0 }, -1 };

  Ax::MetaMap metadata;
  EXPECT_NO_THROW({ xform->transform(in, out, 0, 1, metadata); });
  if (format.format == AxVideoFormat::RGB && format.out_format == 3) {
    EXPECT_EQ(in_buf, out_buf);
  } else if (format.format == AxVideoFormat::BGR && format.out_format == 4) {
    EXPECT_EQ(in_buf, out_buf);
  } else if (format.format == AxVideoFormat::GRAY8 && format.out_format == 5) {
    EXPECT_EQ(in_buf, out_buf);
  } else {
    EXPECT_NE(in_buf, out_buf);
  }
}

TEST(perspective_cl, identity_test)
{
  if (!have_backend_for_cl_operators()) {
    GTEST_SKIP();
  }
  std::unordered_map<std::string, std::string> input = {
    { "matrix", "1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0" },
  };

  auto xform = Ax::LoadTransform("perspective_cl", input);
  std::vector<int8_t> in_buf(16 * 16 * 3);
  std::iota(in_buf.begin(), in_buf.end(), 1);
  std::vector<int8_t> out_buf(16 * 16 * 3, 0);

  auto in = AxVideoInterface{ { 16, 16, 16 * 3, 0, AxVideoFormat::RGB }, in_buf.data() };
  auto out
      = AxVideoInterface{ { 16, 16, 16 * 3, 0, AxVideoFormat::RGB }, out_buf.data() };
  Ax::MetaMap metadata;
  EXPECT_NO_THROW({ xform->transform(in, out, 0, 1, metadata); });

  EXPECT_TRUE(in_buf == out_buf);
}

//  GRAY written as RGBA is opaque grey, fill included, on OpenCL as on Vulkan:
//  the sampler used to widen a lone grey byte to all four channels, alpha too.
TEST(perspective_cl, gray_to_rgba_is_opaque)
{
  if (!have_backend_for_cl_operators()) {
    GTEST_SKIP();
  }
  std::unordered_map<std::string, std::string> input = {
    { "matrix", "1.0,0.0,-2.0,0.0,1.0,-2.0,0.0,0.0,1.0" },
  };

  auto xform = Ax::LoadTransform("perspective_cl", input);
  std::vector<uint8_t> in_buf(4 * 4);
  std::iota(in_buf.begin(), in_buf.end(), 1);
  std::vector<uint8_t> out_buf(4 * 4 * 4, 0);

  auto in = AxVideoInterface{ { 4, 4, 4, 0, AxVideoFormat::GRAY8 }, in_buf.data() };
  auto out = AxVideoInterface{ { 4, 4, 4 * 4, 0, AxVideoFormat::RGBA }, out_buf.data() };
  Ax::MetaMap metadata;
  EXPECT_NO_THROW({ xform->transform(in, out, 0, 1, metadata); });

  std::vector<uint8_t> expected;
  for (int row = 0; row < 4; ++row) {
    for (int col = 0; col < 4; ++col) {
      uint8_t gray = (row >= 2 && col >= 2) ? in_buf[(row - 2) * 4 + col - 2] : 0;
      expected.insert(expected.end(), { gray, gray, gray, 255 });
    }
  }
  EXPECT_EQ(out_buf, expected);
}

TEST(perspective_cl, translation_test)
{
  if (!have_backend_for_cl_operators()) {
    GTEST_SKIP();
  }
  std::unordered_map<std::string, std::string> input = {
    { "matrix", "1.0,0.0,-2.0,0.0,1.0,-2.0,0.0,0.0,1.0" },
  };

  auto xform = Ax::LoadTransform("perspective_cl", input);
  std::vector<uint8_t> in_buf(4 * 4 * 3);
  std::iota(in_buf.begin(), in_buf.end(), 1);
  std::vector<uint8_t> out_buf(4 * 4 * 3, 0);

  auto in = AxVideoInterface{ { 4, 4, 4 * 3, 0, AxVideoFormat::RGB }, in_buf.data() };
  auto out = AxVideoInterface{ { 4, 4, 4 * 3, 0, AxVideoFormat::RGB }, out_buf.data() };
  Ax::MetaMap metadata;
  EXPECT_NO_THROW({ xform->transform(in, out, 0, 1, metadata); });

  auto expected = std::vector<uint8_t>{
    // clang-format off
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  1,  2,  3,  4,  5,  6,
     0,  0,  0,  0,  0,  0, 13, 14, 15, 16, 17, 18,
    // clang-format on
  };
  EXPECT_EQ(out_buf, expected);
}

TEST(perspective_cl, happy_path_test)
{
  if (!have_backend_for_cl_operators()) {
    GTEST_SKIP();
  }
  std::unordered_map<std::string, std::string> input = {
    { "matrix", "2.0,0.0,-860,0.0,2.0,-540,0.0,0.0,1.0" },
  };

  auto xform = Ax::LoadTransform("perspective_cl", input);
  std::vector<int8_t> in_buf(16 * 16 * 3);
  std::iota(in_buf.begin(), in_buf.end(), 1);
  std::vector<int8_t> out_buf(16 * 16 * 3, 0);

  auto in = AxVideoInterface{ { 16, 16, 16 * 3, 0, AxVideoFormat::RGB }, in_buf.data() };
  auto out
      = AxVideoInterface{ { 16, 16, 16 * 3, 0, AxVideoFormat::RGB }, out_buf.data() };
  Ax::MetaMap metadata;
  EXPECT_NO_THROW({ xform->transform(in, out, 0, 1, metadata); });

  EXPECT_TRUE(in_buf != out_buf);
}

// Regression test: Y444 input used to be rejected by perspective_cl's own
// valid_formats list; it is now accepted via the shared
// ax_utils::require_opencl_input_format() list.
TEST(perspective_cl, y444_input_test)
{
  if (!have_backend_for_cl_operators()) {
    GTEST_SKIP();
  }
  std::unordered_map<std::string, std::string> input = {
    { "matrix", "1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0" },
  };

  auto xform = Ax::LoadTransform("perspective_cl", input);
  std::vector<uint8_t> in_buf(16 * 16 * 3); // 3 full-size planes: Y, U, V
  std::iota(in_buf.begin(), in_buf.end(), 1);
  std::vector<uint8_t> out_buf(16 * 16 * 3, 0);

  std::vector<size_t> strides{ 16, 16, 16 };
  std::vector<size_t> offsets{ 0, 16 * 16, 16 * 16 * 2 };
  auto in = AxVideoInterface{ { 16, 16, int(strides[0]), 0, AxVideoFormat::Y444 },
    in_buf.data(), strides, offsets, -1 };
  auto out
      = AxVideoInterface{ { 16, 16, 16 * 3, 0, AxVideoFormat::RGB }, out_buf.data() };
  Ax::MetaMap metadata;
  EXPECT_NO_THROW({ xform->transform(in, out, 0, 1, metadata); });

  EXPECT_FALSE(std::all_of(
      out_buf.begin(), out_buf.end(), [](uint8_t value) { return value == 0; }));
}

TEST(perspective_cl, invalid_matrix_test)
{
  if (!have_backend_for_cl_operators()) {
    GTEST_SKIP();
  }
  std::unordered_map<std::string, std::string> input = {
    { "matrix", "1.0,0.0,0.0,0.0,0.0,1.0" },
  };

  EXPECT_THROW(Ax::LoadTransform("perspective_cl", input), std::runtime_error);
}

} // namespace
