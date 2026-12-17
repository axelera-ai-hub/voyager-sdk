// Copyright Axelera AI, 2024
#include "unittest_ax_common.h"

namespace
{
class BCColorFormatFixture : public ::testing::TestWithParam<FormatParam>
{
};

INSTANTIATE_TEST_SUITE_P(BarrelCorrectTestSuite, BCColorFormatFixture,
    ::testing::Values(FormatParam{ AxVideoFormat::RGB, 0 },
        FormatParam{ AxVideoFormat::RGB, 3 }, FormatParam{ AxVideoFormat::BGR, 4 },
        FormatParam{ AxVideoFormat::BGR, 4 }, FormatParam{ AxVideoFormat::NV12, 3 },
        FormatParam{ AxVideoFormat::I420, 3 }, FormatParam{ AxVideoFormat::YUY2, 3 },
        FormatParam{ AxVideoFormat::GRAY8, 5 })); // Added GRAY8 format with GRAY output

TEST_P(BCColorFormatFixture, happy_path)
{
  FormatParam format = GetParam();
  if (!have_backend_for_cl_operators()) {
    GTEST_SKIP();
  }
  std::unordered_map<std::string, std::string> input = {
    { "camera_props", "1180.74606734,1179.14890352,938.45253964,527.68112542" },
    { "distort_coefs", "-0.37793616,0.11966818,-0.00115868,-0.00067655,0" },
    { "format", std::to_string(format.out_format) },
  };

  auto xform = Ax::LoadTransform("barrelcorrect_cl", input);

  // Choose buffer size and stride based on format
  int pixel_size
      = (format.format == AxVideoFormat::GRAY8) ?
            1 :
            ((format.format == AxVideoFormat::RGB || format.format == AxVideoFormat::BGR) ?
                    3 :
                    (format.format == AxVideoFormat::YUY2 ? 2 : 3));

  std::vector<int8_t> in_buf(1920 * 1080 * pixel_size);

  // Choose output size based on output format
  int out_pixel_size = (format.out_format == 5) ? 1 : 3; // GRAY=1, RGB/BGR=3
  std::vector<int8_t> out_buf(1920 * 1080 * out_pixel_size);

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
  } else if (format.format == AxVideoFormat::GRAY8) {
    strides = { 1920 };
    offsets = { 0 };
  } else if (format.format == AxVideoFormat::RGB || format.format == AxVideoFormat::BGR) {
    strides = { 1920 * 3 };
    offsets = { 0 };
  } else {
    strides = { 1920 * 4 };
    offsets = { 0 };
  }
  auto in = AxVideoInterface{ { 1920, 1080, int(strides[0]), 0, format.format },
    in_buf.data(), strides, offsets, -1 };

  AxVideoFormat out_format;
  if (format.out_format == 3) {
    out_format = AxVideoFormat::RGB;
  } else if (format.out_format == 4) {
    out_format = AxVideoFormat::BGR;
  } else if (format.out_format == 5) {
    out_format = AxVideoFormat::GRAY8;
  } else {
    out_format = AxVideoFormat::RGB; // Default
  }

  auto out = AxVideoInterface{ { 1920, 1080, 1920 * out_pixel_size, 0, out_format },
    out_buf.data(), { static_cast<size_t>(1920 * out_pixel_size) }, { 0 }, -1 };
  Ax::MetaMap metadata;
  EXPECT_NO_THROW({ xform->transform(in, out, 0, 1, metadata); });
}

TEST(barrel_correction, invalid_camera_prams)
{
  if (!have_backend_for_cl_operators()) {
    GTEST_SKIP();
  }
  std::unordered_map<std::string, std::string> input = {
    { "camera_props", "1180.74606734,1179.14890352,938.45253964" },
    { "distort_coefs", "-0.37793616,0.11966818,-0.00115868,-0.00067655,0" },
  };

  EXPECT_THROW(Ax::LoadTransform("barrelcorrect_cl", input), std::runtime_error);
}

TEST(barrel_correction, invalid_camera_coefs)
{
  if (!have_backend_for_cl_operators()) {
    GTEST_SKIP();
  }
  std::unordered_map<std::string, std::string> input = {
    { "camera_props", "1180.74606734,1179.14890352,938.45253964,527.68112542" },
    { "distort_coefs", "-0.37793616,0.11966818,-0.00115868,-0.00067655,0,7.6" },
  };

  EXPECT_THROW(Ax::LoadTransform("barrelcorrect_cl", input), std::runtime_error);
}

// Test RGB to GRAY8 output format conversion
TEST(barrel_correction, rgb_to_gray8_conversion)
{
  if (!have_backend_for_cl_operators()) {
    GTEST_SKIP();
  }
  std::unordered_map<std::string, std::string> input = {
    { "camera_props", "1180.74606734,1179.14890352,938.45253964,527.68112542" },
    { "distort_coefs", "-0.37793616,0.11966818,-0.00067655,0.0,-0.00115868" },
    { "normalized_properties", "0" }, { "format", "5" }, // GRAY output
  };

  auto xform = Ax::LoadTransform("barrelcorrect_cl", input);

  auto in_buf = std::vector<uint8_t>(1920 * 1080 * 3); // RGB input with all pixels set to white
  std::iota(in_buf.begin(), in_buf.end(), 0); // Fill with increasing values for testing
  auto out_buf = std::vector<uint8_t>(1920 * 1080, 0); // Grayscale output

  std::vector<size_t> strides{ 1920 * 3 }; // 4 pixels * 3 bytes
  std::vector<size_t> offsets{ 0 };

  auto in = AxVideoInterface{ { 1920, 1080, int(strides[0]), 0, AxVideoFormat::RGB },
    in_buf.data(), strides, offsets, -1 };
  auto out = AxVideoInterface{ { 1920, 1080, 1920, 0, AxVideoFormat::GRAY8 },
    out_buf.data(), { 1920 }, { 0 }, -1 };

  Ax::MetaMap metadata;
  ASSERT_NO_THROW(xform->transform(in, out, 0, 1, metadata));

  EXPECT_FALSE(std::all_of(
      out_buf.begin(), out_buf.end(), [](uint8_t value) { return value == 0; }));
}

TEST(barrel_correction, gray8_to_gray8_conversion)
{
  if (!have_backend_for_cl_operators()) {
    GTEST_SKIP();
  }
  std::unordered_map<std::string, std::string> input = {
    { "camera_props", "1180.74606734,1179.14890352,938.45253964,527.68112542" },
    { "distort_coefs", "-0.37793616,0.11966818,-0.00067655,0.0,-0.00115868" },
    { "normalized_properties", "0" }, { "format", "5" }, // GRAY output
  };

  auto xform = Ax::LoadTransform("barrelcorrect_cl", input);

  // Simple grayscale input with recognizable values
  auto in_buf = std::vector<uint8_t>(1920 * 1080); // All pixels set to 100
  std::iota(in_buf.begin(), in_buf.end(), 0); // Fill with increasing values for testing
  auto out_buf = std::vector<uint8_t>(1920 * 1080, 0); // Grayscale output

  std::vector<size_t> strides{ 1920 };
  std::vector<size_t> offsets{ 0 };

  auto in = AxVideoInterface{ { 1920, 1080, int(strides[0]), 0, AxVideoFormat::GRAY8 },
    in_buf.data(), strides, offsets, -1 };
  auto out = AxVideoInterface{ { 1920, 1080, 1920, 0, AxVideoFormat::GRAY8 },
    out_buf.data(), { 1920 }, { 0 }, -1 };

  Ax::MetaMap metadata;
  xform->transform(in, out, 0, 1, metadata);

  EXPECT_FALSE(std::all_of(
      out_buf.begin(), out_buf.end(), [](uint8_t value) { return value == 0; }));
}

// Test YUV (NV12) to GRAY8 conversion
TEST(barrel_correction, nv12_to_gray8_conversion)
{
  if (!have_backend_for_cl_operators()) {
    GTEST_SKIP();
  }
  std::unordered_map<std::string, std::string> input = {
    { "camera_props", "1180.74606734,1179.14890352,938.45253964,527.68112542" },
    { "distort_coefs", "-0.37793616,0.11966818,-0.00067655,0.0,-0.00115868" },
    { "normalized_properties", "0" }, { "format", "5" }, // GRAY output
  };

  auto xform = Ax::LoadTransform("barrelcorrect_cl", input);

  auto in_buf = std::vector<uint8_t>(1920 * 1080 * 3 / 2); // All pixels set to 100
  std::iota(in_buf.begin(), in_buf.end(), 0); // Fill with increasing values for testing
  auto out_buf = std::vector<uint8_t>(1920 * 1080, 0); // Grayscale output

  std::vector<size_t> strides{ 1920, 1920 };
  std::vector<size_t> offsets{ 0, 1920 * 1080 };

  auto in = AxVideoInterface{ { 1920, 1080, int(strides[0]), 0, AxVideoFormat::NV12 },
    in_buf.data(), strides, offsets, -1 };
  auto out = AxVideoInterface{ { 1920, 1080, 1920, 0, AxVideoFormat::GRAY8 },
    out_buf.data(), { 1920 }, { 0 }, -1 };

  Ax::MetaMap metadata;
  xform->transform(in, out, 0, 1, metadata);

  EXPECT_FALSE(std::all_of(
      out_buf.begin(), out_buf.end(), [](uint8_t value) { return value == 0; }));
}

TEST(barrel_correction, nv16_to_gray8_conversion)
{
  if (!have_backend_for_cl_operators()) {
    GTEST_SKIP();
  }
  std::unordered_map<std::string, std::string> input = {
    { "camera_props", "1180.74606734,1179.14890352,938.45253964,527.68112542" },
    { "distort_coefs", "-0.37793616,0.11966818,-0.00067655,0.0,-0.00115868" },
    { "normalized_properties", "0" }, { "format", "gray8" }, // GRAY output
  };

  auto xform = Ax::LoadTransform("barrelcorrect_cl", input);

  auto in_buf = std::vector<uint8_t>(1920 * 1080 * 2);
  std::iota(in_buf.begin(), in_buf.end(), 0); // Fill with increasing values for testing
  auto out_buf = std::vector<uint8_t>(1920 * 1080, 0); // Grayscale output

  std::vector<size_t> strides{ 1920, 1920 };
  std::vector<size_t> offsets{ 0, 1920 * 1080 };

  auto in = AxVideoInterface{ { 1920, 1080, int(strides[0]), 0, AxVideoFormat::NV16 },
    in_buf.data(), strides, offsets, -1 };
  auto out = AxVideoInterface{ { 1920, 1080, 1920, 0, AxVideoFormat::GRAY8 },
    out_buf.data(), { 1920 }, { 0 }, -1 };

  Ax::MetaMap metadata;
  xform->transform(in, out, 0, 1, metadata);

  EXPECT_FALSE(std::all_of(
      out_buf.begin(), out_buf.end(), [](uint8_t value) { return value == 0; }));
}

// Regression test: Y444 input used to be rejected by barrelcorrect_cl's own
// valid_formats list; it is now accepted via the shared
// ax_utils::require_opencl_input_format() list.
TEST(barrel_correction, y444_to_gray8_conversion)
{
  if (!have_backend_for_cl_operators()) {
    GTEST_SKIP();
  }
  std::unordered_map<std::string, std::string> input = {
    { "camera_props", "1180.74606734,1179.14890352,938.45253964,527.68112542" },
    { "distort_coefs", "-0.37793616,0.11966818,-0.00067655,0.0,-0.00115868" },
    { "normalized_properties", "0" }, { "format", "gray8" }, // GRAY output
  };

  auto xform = Ax::LoadTransform("barrelcorrect_cl", input);

  auto in_buf = std::vector<uint8_t>(1920 * 1080 * 3); // 3 full-size planes: Y, U, V
  std::iota(in_buf.begin(), in_buf.end(), 0); // Fill with increasing values for testing
  auto out_buf = std::vector<uint8_t>(1920 * 1080, 0); // Grayscale output

  std::vector<size_t> strides{ 1920, 1920, 1920 };
  std::vector<size_t> offsets{ 0, 1920 * 1080, 1920 * 1080 * 2 };

  auto in = AxVideoInterface{ { 1920, 1080, int(strides[0]), 0, AxVideoFormat::Y444 },
    in_buf.data(), strides, offsets, -1 };
  auto out = AxVideoInterface{ { 1920, 1080, 1920, 0, AxVideoFormat::GRAY8 },
    out_buf.data(), { 1920 }, { 0 }, -1 };

  Ax::MetaMap metadata;
  xform->transform(in, out, 0, 1, metadata);

  EXPECT_FALSE(std::all_of(
      out_buf.begin(), out_buf.end(), [](uint8_t value) { return value == 0; }));
}

TEST(barrel_correction, i420_to_gray8_conversion)
{
  if (!have_backend_for_cl_operators()) {
    GTEST_SKIP();
  }
  std::unordered_map<std::string, std::string> input = {
    { "camera_props", "1180.74606734,1179.14890352,938.45253964,527.68112542" },
    { "distort_coefs", "-0.37793616,0.11966818,-0.00067655,0.0,-0.00115868" },
    { "normalized_properties", "0" }, { "format", "gray8" }, // GRAY output
  };

  auto xform = Ax::LoadTransform("barrelcorrect_cl", input);

  auto in_buf = std::vector<uint8_t>(1920 * 1080 * 3 / 2); // All pixels set to 100
  std::iota(in_buf.begin(), in_buf.end(), 0); // Fill with increasing values for testing
  auto out_buf = std::vector<uint8_t>(1920 * 1080, 0); // Grayscale output

  std::vector<size_t> strides{ 1920, 960, 960 };
  std::vector<size_t> offsets{ 0, 1920 * 1080, 1920 * 1080 + 960 * 540 };

  auto in = AxVideoInterface{ { 1920, 1080, int(strides[0]), 0, AxVideoFormat::I420 },
    in_buf.data(), strides, offsets, -1 };
  auto out = AxVideoInterface{ { 1920, 1080, 1920, 0, AxVideoFormat::GRAY8 },
    out_buf.data(), { 1920 }, { 0 }, -1 };

  Ax::MetaMap metadata;
  xform->transform(in, out, 0, 1, metadata);

  EXPECT_FALSE(std::all_of(
      out_buf.begin(), out_buf.end(), [](uint8_t value) { return value == 0; }));
}

//  Over a ramp in x, then in y, each output pixel holds the coordinate it
//  sampled. Distinct coefficients, all large enough to move it, so a wrong
//  order or a dropped one shows against Brown-Conrady computed here.
TEST(barrel_correction, samples_at_the_brown_conrady_coordinate)
{
  if (!have_backend_for_cl_operators()) {
    GTEST_SKIP();
  }
  constexpr int width = 200, height = 150;
  constexpr float f = 100.0F, cx = 100.0F, cy = 75.0F;
  constexpr float k1 = -0.1F, k2 = 0.02F, p1 = 0.03F, p2 = -0.05F, k3 = 0.05F;
  std::unordered_map<std::string, std::string> input = {
    { "camera_props", "100,100,100,75" },
    { "distort_coefs", "-0.1,0.02,0.03,-0.05,0.05" },
    { "normalized_properties", "0" },
    { "format", "5" },
  };
  auto xform = Ax::LoadTransform("barrelcorrect_cl", input);

  std::vector<uint8_t> x_ramp(width * height), y_ramp(width * height);
  for (int row = 0; row < height; ++row) {
    for (int col = 0; col < width; ++col) {
      x_ramp[row * width + col] = col;
      y_ramp[row * width + col] = row;
    }
  }
  std::vector<uint8_t> out_x(width * height), out_y(width * height);
  auto run = [&](std::vector<uint8_t> &in_buf, std::vector<uint8_t> &out_buf) {
    auto in = AxVideoInterface{ { width, height, width, 0, AxVideoFormat::GRAY8 },
      in_buf.data(), { size_t(width) }, { 0 }, -1 };
    auto out = AxVideoInterface{ { width, height, width, 0, AxVideoFormat::GRAY8 },
      out_buf.data(), { size_t(width) }, { 0 }, -1 };
    Ax::MetaMap metadata;
    xform->transform(in, out, 0, 1, metadata);
  };
  run(x_ramp, out_x);
  run(y_ramp, out_y);

  int checked = 0;
  for (int row = 0; row < height; row += 5) {
    for (int col = 0; col < width; col += 5) {
      const float xn = (col + 0.5F - cx) / f, yn = (row + 0.5F - cy) / f;
      const float r2 = xn * xn + yn * yn;
      const float radial = 1.0F + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
      const float x
          = f * (radial * xn + 2.0F * p1 * xn * yn + p2 * (r2 + 2.0F * xn * xn)) + cx;
      const float y
          = f * (radial * yn + p1 * (r2 + 2.0F * yn * yn) + 2.0F * p2 * xn * yn) + cy;
      if (x < 1.0F || x > width - 2.0F || y < 1.0F || y > height - 2.0F) {
        continue;
      }
      ++checked;
      EXPECT_NEAR(out_x[row * width + col], x, 1.0F) << "at " << col << "," << row;
      EXPECT_NEAR(out_y[row * width + col], y, 1.0F) << "at " << col << "," << row;
    }
  }
  EXPECT_GT(checked, 500);
}

} // namespace
