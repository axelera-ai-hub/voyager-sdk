// Copyright Axelera AI, 2026
#include <numeric>
#include "unittest_ax_common.h"

namespace
{
TEST(transform_tomodelinput, requires_tensor_input)
{
  auto xform = Ax::LoadTransform("tomodelinput", {});
  AxVideoInterface video{ {}, nullptr };
  EXPECT_THROW(xform->set_output_interface(video), std::runtime_error);
}

TEST(transform_tomodelinput, output_has_the_input_shape)
{
  auto xform = Ax::LoadTransform("tomodelinput", {});
  AxTensorsInterface in{ { { 1, 644, 656, 4 }, 1, nullptr } };
  auto out = std::get<AxTensorsInterface>(xform->set_output_interface(in));
  ASSERT_EQ(out.size(), 1);
  EXPECT_EQ(out[0].sizes, in[0].sizes);
  EXPECT_EQ(out[0].bytes, 1);
}

TEST(transform_tomodelinput, passes_anything_on_when_the_model_takes_no_dmabuf)
{
  auto xform = Ax::LoadTransform("tomodelinput", {});
  xform->set_dynamic_properties({ { "downstream_supports_dmabuf", "0" } });
  std::vector<uint8_t> data(16);
  AxTensorsInterface host{ { { 1, 16 }, 1, data.data() } };
  EXPECT_TRUE(xform->can_passthrough(host, host));
}

TEST(transform_tomodelinput, passes_a_dmabuf_on_and_copies_host_memory_when_the_model_takes_dmabuf)
{
  auto xform = Ax::LoadTransform("tomodelinput", {});
  xform->set_dynamic_properties({ { "downstream_supports_dmabuf", "1" } });
  std::vector<uint8_t> data(16);
  AxTensorsInterface host{ { { 1, 16 }, 1, data.data() } };
  EXPECT_FALSE(xform->can_passthrough(host, host));
  AxTensorsInterface dmabuf{ { { 1, 16 }, 1, nullptr } };
  dmabuf[0].fd = 7;
  EXPECT_TRUE(xform->can_passthrough(dmabuf, dmabuf));
}

TEST(transform_tomodelinput, copies_every_tensor)
{
  auto xform = Ax::LoadTransform("tomodelinput", {});
  std::vector<uint8_t> a(24), b(8);
  std::iota(a.begin(), a.end(), uint8_t{ 1 });
  std::iota(b.begin(), b.end(), uint8_t{ 100 });
  std::vector<uint8_t> out_a(a.size()), out_b(b.size());
  AxTensorsInterface in{ { { 1, 2, 3, 4 }, 1, a.data() }, { { 1, 8 }, 1, b.data() } };
  AxTensorsInterface out{ { { 1, 2, 3, 4 }, 1, out_a.data() },
    { { 1, 8 }, 1, out_b.data() } };
  Ax::MetaMap metadata;
  xform->transform(in, out, 0, 1, metadata);
  EXPECT_EQ(out_a, a);
  EXPECT_EQ(out_b, b);
}

TEST(transform_tomodelinput, lets_the_op_before_it_write_the_model_input)
{
  auto xform = Ax::LoadTransform("tomodelinput", {});
  EXPECT_TRUE(xform->query_supports(Ax::PluginFeature::dmabuf_passthrough));
  EXPECT_FALSE(xform->query_supports(Ax::PluginFeature::dmabuf_buffers));
}

} // namespace
