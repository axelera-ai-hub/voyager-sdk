// Copyright Axelera AI, 2024
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <gmock/gmock.h>
#include <mutex>
#include <set>
#include <sys/mman.h>
#include <thread>
#include "AxInference.hpp"
#include "AxInferenceNet.hpp"
#include "AxStreamerUtils.hpp"
#include "GstAxInferenceNet.hpp"
#include "GstAxStreamerUtils.hpp"
#include "unittest_ax_common.h"

using namespace std::string_literals;
using namespace std::chrono_literals;


TEST(ax_streamer_utils, output_drop)
{
  Ax::InferenceProperties props{};
  EXPECT_EQ(0, output_drop(props));
  props.num_children = 0;
  props.double_buffer = true;
  EXPECT_EQ(2, output_drop(props));
  props.num_children = 4;
  props.double_buffer = false;
  EXPECT_EQ(0, output_drop(props));
  props.num_children = 4;
  props.double_buffer = true;
  EXPECT_EQ(8, output_drop(props));
}

TEST(ax_streamer_utils, pipeline_pre_fill)
{
  Ax::InferenceProperties props{};
  EXPECT_EQ(1, pipeline_pre_fill(props));
  props.num_children = 0;
  props.double_buffer = true;
  EXPECT_EQ(1, pipeline_pre_fill(props));
  props.num_children = 2;
  props.double_buffer = true;
  EXPECT_EQ(2, pipeline_pre_fill(props));
  props.num_children = 4;
  props.double_buffer = false;
  EXPECT_EQ(4, pipeline_pre_fill(props));
  props.num_children = 4;
  props.double_buffer = true;
  EXPECT_EQ(4, pipeline_pre_fill(props));
}

TEST(ax_streamer_utils, split)
{
  using strings = std::vector<std::string_view>;
  using Ax::Internal::split;
  EXPECT_EQ((strings{}), split("", ','));
  EXPECT_EQ((strings{ "", "" }), split(",", ','));
  EXPECT_EQ((strings{ "a" }), split("a", ','));
  EXPECT_EQ((strings{ "a", "" }), split("a,", ','));
  EXPECT_EQ((strings{ "", "a" }), split(",a", ','));
  EXPECT_EQ((strings{ "", "a", "" }), split(",a,", ','));
  EXPECT_EQ((strings{ "a", "b" }), split("a,b", ','));
  EXPECT_EQ((strings{ "a", "", "b" }), split("a,,b", ','));
  EXPECT_EQ((strings{ "a", "b", "" }), split("a,b,", ','));
  EXPECT_EQ((strings{ "a", "b", "c" }), split("a,b,c", ','));
  EXPECT_EQ((strings{ "", "a", "b", "c" }), split(",a,b,c", ','));
  EXPECT_EQ((strings{ "", "a", "b", "c", "" }), split(",a,b,c,", ','));
}

TEST(ax_streamer_utils, extract_options)
{
  Ax::Logger logger{ Ax::Severity::trace, nullptr, nullptr };
  using opts = std::unordered_map<std::string, std::string>;
  EXPECT_EQ((opts{}), Ax::extract_options(logger, ""));
  EXPECT_EQ((opts{ { "bob", "1" } }), Ax::extract_options(logger, "bob:1"));
  EXPECT_EQ((opts{ { "bob", "1" }, { "jane", "2" } }),
      Ax::extract_options(logger, "bob:1;jane:2"));
}

TEST(ax_streamer_utils, extract_secondary_options)
{
  Ax::Logger logger{ Ax::Severity::trace, nullptr, nullptr };
  using opts = std::unordered_map<std::string, std::string>;
  EXPECT_EQ((opts{}), Ax::extract_secondary_options(logger, ""));
  EXPECT_EQ((opts{ { "bob", "1" } }), Ax::extract_secondary_options(logger, "bob=1"));
  EXPECT_EQ((opts{ { "bob", "1" }, { "jane", "2" } }),
      Ax::extract_secondary_options(logger, "bob=1&jane=2"));
}

TEST(ax_streamer_utils, parse_skip_rate)
{
  EXPECT_EQ((Ax::SkipRate{ 0, 0 }), Ax::parse_skip_rate(""));
  EXPECT_EQ((Ax::SkipRate{ 1, 2 }), Ax::parse_skip_rate("1/2"));

  EXPECT_THROW(Ax::parse_skip_rate("1"), std::invalid_argument);
  EXPECT_THROW(Ax::parse_skip_rate("1/"), std::invalid_argument);
  EXPECT_THROW(Ax::parse_skip_rate("/1"), std::invalid_argument);
  EXPECT_THROW(Ax::parse_skip_rate("1:2"), std::invalid_argument);
  EXPECT_THROW(Ax::parse_skip_rate("1/0"), std::invalid_argument);
  EXPECT_THROW(Ax::parse_skip_rate("4/3"), std::invalid_argument);
}

TEST(ax_streamer_utils, interface_to_string)
{
  EXPECT_EQ("empty", Ax::to_string(AxDataInterface{}));
  EXPECT_EQ("RGB/640x480",
      Ax::to_string(AxVideoInterface{ { 640, 480, 0, 0, AxVideoFormat::RGB } }));
  EXPECT_EQ("empty", Ax::to_string(AxTensorsInterface{}));
  EXPECT_EQ("400,300,3[1 byte]", Ax::to_string(AxTensorsInterface{
                                     AxTensorInterface{ { 400, 300, 3 }, 1, nullptr },
                                 }));
  EXPECT_EQ("tensors/400,300,3[1 byte]",
      Ax::to_string(AxDataInterface{ AxTensorsInterface{
          AxTensorInterface{ { 400, 300, 3 }, 1, nullptr },
      } }));
  EXPECT_EQ("400,300,3[1 byte];600,400,4[4 byte]",
      Ax::to_string(AxTensorsInterface{
          AxTensorInterface{ { 400, 300, 3 }, 1, nullptr },
          AxTensorInterface{ { 600, 400, 4 }, 4, nullptr },
      }));
}

TEST(axinferencenet, heap_allocator_empty)
{
  auto allocator = Ax::create_heap_allocator();
  auto managed = allocator->allocate({});
  EXPECT_EQ("empty", Ax::to_string(managed.data()));
  EXPECT_TRUE(managed.buffers().empty());
  EXPECT_TRUE(managed.fds().empty());
}

TEST(axinferencenet, heap_allocator_video)
{
  auto allocator = Ax::create_heap_allocator();
  auto managed = allocator->allocate(
      AxVideoInterface{ { 640, 480, 0, 0, AxVideoFormat::RGB } });
  EXPECT_EQ("video/RGB/640x480", Ax::to_string(managed.data()));
  ASSERT_EQ(1, managed.buffers().size());
  EXPECT_TRUE(managed.fds().empty());
  auto &video = std::get<AxVideoInterface>(managed.data());
  EXPECT_EQ(video.data, managed.buffers()[0].get());
}

TEST(axinferencenet, heap_allocator_tensors1)
{
  auto allocator = Ax::create_heap_allocator();
  auto managed = allocator->allocate(AxTensorsInterface{
      AxTensorInterface{ { 400, 300, 3 }, 1, nullptr },
  });
  EXPECT_EQ("tensors/400,300,3[1 byte]", Ax::to_string(managed.data()));
  ASSERT_EQ(1, managed.buffers().size());
  EXPECT_TRUE(managed.fds().empty());
  auto &tensors = std::get<AxTensorsInterface>(managed.data());
  ASSERT_EQ(1, tensors.size());
  EXPECT_EQ(tensors[0].data, managed.buffers()[0].get());
}

TEST(axinferencenet, heap_allocator_tensors2)
{
  auto allocator = Ax::create_heap_allocator();
  auto managed = allocator->allocate(AxTensorsInterface{
      AxTensorInterface{ { 400, 300, 3 }, 1, nullptr },
      AxTensorInterface{ { 600, 400, 4 }, 4, nullptr },
  });
  EXPECT_EQ("tensors/400,300,3[1 byte];600,400,4[4 byte]", Ax::to_string(managed.data()));
  ASSERT_EQ(2, managed.buffers().size());
  EXPECT_TRUE(managed.fds().empty());
  auto &tensors = std::get<AxTensorsInterface>(managed.data());
  ASSERT_EQ(2, tensors.size());
  auto align = [](void *p) {
    return reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(p) & ~0x7f);
  };
  EXPECT_EQ(align(tensors[0].data), align(managed.buffers()[0].get()));
  EXPECT_EQ(align(tensors[1].data), align(managed.buffers()[1].get()));
  EXPECT_EQ(align(tensors[0].data), tensors[0].data); // check they are aligned
  EXPECT_EQ(align(tensors[1].data), tensors[1].data); // check they are aligned
}

void
check_dmabuf_mapped_consistency(const Ax::ManagedDataInterface &managed)
{
  EXPECT_EQ(managed.fds().size(), managed.buffers().size());
  if (const auto *video = std::get_if<AxVideoInterface>(&managed.data())) {
    EXPECT_EQ(managed.fds().size(), 1);
    EXPECT_EQ(managed.buffers()[0].get(), video->data);
  } else if (const auto *tensors = std::get_if<AxTensorsInterface>(&managed.data())) {
    EXPECT_EQ(managed.fds().size(), tensors->size());
    size_t n = 0;
    for (const auto &tensor : *tensors) {
      EXPECT_EQ(managed.buffers()[n].get(), tensor.data);
      ++n;
    }
  }
}

void
check_dmabuf_unmapped_consistency(const Ax::ManagedDataInterface &managed)
{
  EXPECT_EQ(0, managed.buffers().size());
  if (const auto *video = std::get_if<AxVideoInterface>(&managed.data())) {
    EXPECT_EQ(managed.fds().size(), 1);
    EXPECT_EQ(nullptr, video->data);
  } else if (const auto *tensors = std::get_if<AxTensorsInterface>(&managed.data())) {
    EXPECT_EQ(managed.fds().size(), tensors->size());
    for (const auto &tensor : *tensors) {
      EXPECT_EQ(nullptr, tensor.data);
    }
  } else {
    EXPECT_TRUE(managed.fds().empty());
  }
}

TEST(axinferencenet, dmabuf_allocator_empty)
{
  if (not has_dma_heap()) {
    GTEST_SKIP() << "Skipping test as dma heap is not available";
  }

  auto allocator = Ax::create_dma_buf_allocator();
  auto managed = allocator->allocate({});
  EXPECT_EQ("empty", Ax::to_string(managed.data()));
  EXPECT_TRUE(managed.buffers().empty());
  EXPECT_TRUE(managed.fds().empty());
  allocator->map(managed, Ax::MAP_READ_WRITE);
  check_dmabuf_mapped_consistency(managed);
  allocator->unmap(managed);
  check_dmabuf_unmapped_consistency(managed);
}

TEST(axinferencenet, dmabuf_allocator_video)
{
  if (not has_dma_heap()) {
    GTEST_SKIP() << "Skipping test as dma heap is not available";
  }

  auto allocator = Ax::create_dma_buf_allocator();
  auto managed = allocator->allocate(
      AxVideoInterface{ { 640, 480, 640 * 3, 0, AxVideoFormat::RGB }, nullptr });

  EXPECT_EQ("video/RGB/640x480", Ax::to_string(managed.data()));
  check_dmabuf_unmapped_consistency(managed);
  for (int n = 0; n != 2; ++n) {
    allocator->map(managed, Ax::MAP_READ_WRITE);
    check_dmabuf_mapped_consistency(managed);
    allocator->unmap(managed);
    check_dmabuf_unmapped_consistency(managed);
  }
}

TEST(axinferencenet, dmabuf_allocator_tensors1)
{
  if (not has_dma_heap()) {
    GTEST_SKIP() << "Skipping test as dma heap is not available";
  }

  auto allocator = Ax::create_dma_buf_allocator();
  auto managed = allocator->allocate(AxTensorsInterface{
      AxTensorInterface{ { 400, 300, 3 }, 1, nullptr },
  });
  EXPECT_EQ("tensors/400,300,3[1 byte]", Ax::to_string(managed.data()));
  check_dmabuf_unmapped_consistency(managed);
  for (int n = 0; n != 2; ++n) {
    allocator->map(managed, Ax::MAP_READ_WRITE);
    check_dmabuf_mapped_consistency(managed);

    allocator->unmap(managed);
    check_dmabuf_unmapped_consistency(managed);
  }
}
TEST(axinferencenet, dmabuf_allocator_tensors2)
{
  if (not has_dma_heap()) {
    GTEST_SKIP() << "Skipping test as dma heap is not available";
  }

  auto allocator = Ax::create_dma_buf_allocator();
  auto managed = allocator->allocate(AxTensorsInterface{
      AxTensorInterface{ { 400, 300, 3 }, 1, nullptr },
      AxTensorInterface{ { 600, 400, 4 }, 4, nullptr },
  });
  EXPECT_EQ("tensors/400,300,3[1 byte];600,400,4[4 byte]", Ax::to_string(managed.data()));
  check_dmabuf_unmapped_consistency(managed);
  for (int n = 0; n != 2; ++n) {
    allocator->map(managed, Ax::MAP_READ_WRITE);
    check_dmabuf_mapped_consistency(managed);
    allocator->unmap(managed);
    check_dmabuf_unmapped_consistency(managed);
  }
}

// Verify that data written through a WRITE_ONLY map is visible after a
// subsequent READ_ONLY map. On ARM write-back caches, this requires that
// unmap issues DMA_BUF_SYNC_END | WRITE to flush CPU cache lines — the bug
// that was present before the fix.
TEST(axinferencenet, dmabuf_sync_write_read_roundtrip)
{
  if (not has_dma_heap()) {
    GTEST_SKIP() << "Skipping test as dma heap is not available";
  }

  constexpr int N = 256;
  auto allocator = Ax::create_dma_buf_allocator();
  auto managed = allocator->allocate(AxTensorsInterface{
      AxTensorInterface{ { N }, sizeof(float), nullptr },
  });

  allocator->map(managed, Ax::MAP_WRITE_ONLY);
  auto *tensors = std::get_if<AxTensorsInterface>(&managed.data());
  auto *data = static_cast<float *>(tensors->at(0).data);
  for (int i = 0; i < N; ++i) {
    data[i] = static_cast<float>(i);
  }
  allocator->unmap(managed); // must issue SYNC_END | WRITE to flush CPU cache

  allocator->map(managed, Ax::MAP_READ_ONLY);
  tensors = std::get_if<AxTensorsInterface>(&managed.data());
  data = static_cast<float *>(tensors->at(0).data);
  for (int i = 0; i < N; ++i) {
    EXPECT_EQ(data[i], static_cast<float>(i)) << "at index " << i;
  }
  allocator->unmap(managed);
}

// Same roundtrip using MAP_READ_WRITE for both map operations.
TEST(axinferencenet, dmabuf_sync_rw_roundtrip)
{
  if (not has_dma_heap()) {
    GTEST_SKIP() << "Skipping test as dma heap is not available";
  }

  constexpr int N = 256;
  auto allocator = Ax::create_dma_buf_allocator();
  auto managed = allocator->allocate(AxTensorsInterface{
      AxTensorInterface{ { N }, sizeof(float), nullptr },
  });

  allocator->map(managed, Ax::MAP_READ_WRITE);
  auto *tensors = std::get_if<AxTensorsInterface>(&managed.data());
  auto *data = static_cast<float *>(tensors->at(0).data);
  for (int i = 0; i < N; ++i) {
    data[i] = static_cast<float>(i * 2);
  }
  allocator->unmap(managed); // must issue SYNC_END | RW

  allocator->map(managed, Ax::MAP_READ_WRITE);
  tensors = std::get_if<AxTensorsInterface>(&managed.data());
  data = static_cast<float *>(tensors->at(0).data);
  for (int i = 0; i < N; ++i) {
    EXPECT_EQ(data[i], static_cast<float>(i * 2)) << "at index " << i;
  }
  allocator->unmap(managed);
}

// Verify the write-read roundtrip across multiple tensors: each tensor must
// independently flush its own fd, so test with two tensors of different sizes.
TEST(axinferencenet, dmabuf_sync_write_read_roundtrip_multi_tensor)
{
  if (not has_dma_heap()) {
    GTEST_SKIP() << "Skipping test as dma heap is not available";
  }

  constexpr int N0 = 100, N1 = 200;
  auto allocator = Ax::create_dma_buf_allocator();
  auto managed = allocator->allocate(AxTensorsInterface{
      AxTensorInterface{ { N0 }, sizeof(int32_t), nullptr },
      AxTensorInterface{ { N1 }, sizeof(int32_t), nullptr },
  });

  allocator->map(managed, Ax::MAP_WRITE_ONLY);
  auto *tensors = std::get_if<AxTensorsInterface>(&managed.data());
  auto *d0 = static_cast<int32_t *>(tensors->at(0).data);
  auto *d1 = static_cast<int32_t *>(tensors->at(1).data);
  for (int i = 0; i < N0; ++i)
    d0[i] = i;
  for (int i = 0; i < N1; ++i)
    d1[i] = -i;
  allocator->unmap(managed);

  allocator->map(managed, Ax::MAP_READ_ONLY);
  tensors = std::get_if<AxTensorsInterface>(&managed.data());
  d0 = static_cast<int32_t *>(tensors->at(0).data);
  d1 = static_cast<int32_t *>(tensors->at(1).data);
  for (int i = 0; i < N0; ++i)
    EXPECT_EQ(d0[i], i) << "tensor 0, index " << i;
  for (int i = 0; i < N1; ++i)
    EXPECT_EQ(d1[i], -i) << "tensor 1, index " << i;
  allocator->unmap(managed);
}

TEST(axinferencenet, batched_buffer_pool)
{
  if (not has_dma_heap()) {
    GTEST_SKIP() << "Skipping test as dma heap is not available";
  }

  auto allocator = Ax::create_dma_buf_allocator();
  const int batch_size = 5; // in case there are any assumptions of 4 in the code
  auto desired = AxTensorsInterface{
    AxTensorInterface{ { 1, 400, 300, 3 }, 1, nullptr },
  };
  Ax::BatchedBufferPool pool(batch_size, desired, *allocator);

  auto batched = pool.new_batched_buffer();
  const auto &managed = batched->get_batched();
  EXPECT_EQ("tensors/5,400,300,3[1 byte]", Ax::to_string(managed.data()));
  check_dmabuf_unmapped_consistency(managed);
  batched->map(Ax::MAP_READ_WRITE);
  check_dmabuf_mapped_consistency(managed);
}

namespace
{
void
init_gvalue(GValue *value, std::string * = nullptr)
{
  g_value_init(value, G_TYPE_STRING);
}

void
set_gvalue(GValue *value, std::string val)
{
  g_value_init(value, G_TYPE_STRING);
  g_value_set_string(value, val.c_str());
}
std::string
get_gvalue(GValue *value, std::string * = nullptr)
{
  EXPECT_TRUE(G_VALUE_HOLDS_STRING(value));
  return g_value_get_string(value);
}

void
init_gvalue(GValue *value, bool * = nullptr)
{
  g_value_init(value, G_TYPE_BOOLEAN);
}

void
set_gvalue(GValue *value, bool val)
{
  g_value_init(value, G_TYPE_BOOLEAN);
  g_value_set_boolean(value, val);
}
bool
get_gvalue(GValue *value, bool * = nullptr)
{
  EXPECT_TRUE(G_VALUE_HOLDS_BOOLEAN(value));
  return g_value_get_boolean(value);
}

void
init_gvalue(GValue *value, int * = nullptr)
{
  g_value_init(value, G_TYPE_INT);
}
void
set_gvalue(GValue *value, int val)
{
  g_value_init(value, G_TYPE_INT);
  g_value_set_int(value, val);
}
int
get_gvalue(GValue *value, int * = nullptr)
{
  EXPECT_TRUE(G_VALUE_HOLDS_INT(value));
  return g_value_get_int(value);
}
} // namespace

template <typename T>
void
test_inference_property(Ax::InferenceProperties &props, int prop_id, T &prop,
    const T &new_value, const T &default_value = {})
{
  GValue old_val{};
  init_gvalue(&old_val, static_cast<T *>(nullptr));
  EXPECT_TRUE(get_inference_property(props, prop_id, &old_val));
  EXPECT_EQ(default_value, get_gvalue(&old_val, static_cast<T *>(nullptr)));

  GValue new_val{};
  set_gvalue(&new_val, new_value);
  EXPECT_TRUE(Ax::set_inference_property(props, prop_id, &new_val));
  EXPECT_EQ(new_value, prop);

  GValue changed_value{};
  init_gvalue(&changed_value, static_cast<T *>(nullptr));
  EXPECT_TRUE(get_inference_property(props, prop_id, &changed_value));
  EXPECT_EQ(new_value, get_gvalue(&changed_value, static_cast<T *>(nullptr)));
}


TEST(axstreamer_utils, set_inference_property)
{
  Ax::InferenceProperties props;
  test_inference_property(props, Ax::AXINFERENCE_PROP_MODEL, props.model, "model"s);
  test_inference_property(props, Ax::AXINFERENCE_PROP_DMABUF_INPUTS,
      props.dmabuf_inputs, true, false);
  test_inference_property(props, Ax::AXINFERENCE_PROP_DMABUF_OUTPUTS,
      props.dmabuf_outputs, true, false);
  test_inference_property(props, Ax::AXINFERENCE_PROP_DOUBLE_BUFFER,
      props.double_buffer, true, false);
  test_inference_property(
      props, Ax::AXINFERENCE_PROP_NUM_CHILDREN, props.num_children, 4, 0);
  auto type_string = static_cast<std::string *>(nullptr);

  GValue skip_old{};
  init_gvalue(&skip_old, type_string);
  Ax::get_inference_property(props, Ax::AXINFERENCE_PROP_INFERENCE_SKIP_RATE, &skip_old);
  EXPECT_EQ("0/1", get_gvalue(&skip_old, type_string));

  GValue skip_new{};
  set_gvalue(&skip_new, "3/5"s);
  EXPECT_TRUE(Ax::set_inference_property(
      props, Ax::AXINFERENCE_PROP_INFERENCE_SKIP_RATE, &skip_new));
  EXPECT_EQ(3, props.skip_count);
  EXPECT_EQ(5, props.skip_stride);

  GValue skip_changed{};
  init_gvalue(&skip_changed, static_cast<std::string *>(nullptr));
  EXPECT_TRUE(get_inference_property(
      props, Ax::AXINFERENCE_PROP_INFERENCE_SKIP_RATE, &skip_changed));
  EXPECT_EQ("3/5"s, get_gvalue(&skip_changed, static_cast<std::string *>(nullptr)));

  GValue val;
  EXPECT_FALSE(Ax::set_inference_property(props, Ax::AXINFERENCE_PROP_NEXT_AVAILABLE, &val));
  EXPECT_FALSE(get_inference_property(props, Ax::AXINFERENCE_PROP_NEXT_AVAILABLE, &val));
}

static GstTensorsConfig
string_to_gst_tensors_config(std::string s)
{
  GstTensorsConfig cfg{};
  for (auto &&t : Ax::Internal::split(s, ',')) {
    auto &tensor = cfg.info.info[cfg.info.num_tensors++];
    int n = 0;
    for (auto &&d : Ax::Internal::split(t, ':')) {
      tensor.dimension[n++] = std::stoi(std::string{ d });
    }
    tensor.type = tensor_type::INT8;
  }
  return cfg;
}

TEST(axstreamer_utils, ensure_input_tensors_compatible_ok_1_tensor)
{
  auto cfg = string_to_gst_tensors_config("1024:1:1:1:1:1:1:1");
  AxTensorInterface ax_tensor = { { 1024 }, 1, nullptr, 0 };
  AxTensorsInterface ax_tensors = { ax_tensor };
  Ax::ensure_input_tensors_compatible(cfg, ax_tensors);
}

TEST(axstreamer_utils, ensure_input_tensors_compatible_ok_2_tensors)
{
  auto cfg = string_to_gst_tensors_config("1024:1:1:1:1:1:1:1,3:640:480:1:1:1:1:1");
  AxTensorInterface ax_tensor0 = { { 1024 }, 1, nullptr, 0 };
  AxTensorInterface ax_tensor1 = { { 480, 640, 3 }, 1, nullptr, 0 };
  AxTensorsInterface ax_tensors = { ax_tensor0, ax_tensor1 };
  Ax::ensure_input_tensors_compatible(cfg, ax_tensors);
}

TEST(axstreamer_utils, ensure_input_tensors_compatible_ok_similar_shape)
{
  auto cfg = string_to_gst_tensors_config("1024:1:1:1:1:1:1:1,3:640:480:1:1:1:1:1");
  AxTensorInterface ax_tensor0 = { { 1, 1024 }, 1, nullptr, 0 }; // extra 1 should be ignored
  AxTensorInterface ax_tensor1 = { { 480, 640, 3 }, 1, nullptr, 0 };
  AxTensorsInterface ax_tensors = { ax_tensor0, ax_tensor1 };
  Ax::ensure_input_tensors_compatible(cfg, ax_tensors);
}


TEST(axstreamer_utils, ensure_input_tensors_compatible_wrong_num)
{
  auto cfg = string_to_gst_tensors_config("1024:1:1:1:1:1:1:1,3:640:480:1:1:1:1:1");
  AxTensorInterface ax_tensor0 = { { 1024 }, 1, nullptr, 0 };
  AxTensorsInterface ax_tensors = { ax_tensor0 };
  try {
    Ax::ensure_input_tensors_compatible(cfg, ax_tensors);
    FAIL() << "Expected std::runtime_error";
  } catch (const std::runtime_error &e) {
    ASSERT_EQ(std::string(e.what()), "Input num tensors 2 != Model num tensors 1");
  }
}

TEST(axstreamer_utils, ensure_input_tensors_compatible_too_many_tensors)
{
  auto cfg = string_to_gst_tensors_config("1024:1:1:1:1:1:1:1");
  AxTensorInterface ax_tensor0 = { {
                                       1,
                                   },
    1, nullptr, 0 };
  AxTensorsInterface ax_tensors(33, ax_tensor0);
  try {
    Ax::ensure_input_tensors_compatible(cfg, ax_tensors);
    FAIL() << "Expected std::runtime_error";
  } catch (const std::runtime_error &e) {
    ASSERT_EQ(std::string(e.what()), "Model has more inputs (33) than supported (32)");
  }
}


TEST(axstreamer_utils, ensure_input_tensors_compatible_too_many_dimensions)
{
  auto cfg = string_to_gst_tensors_config("1024:1:1:1:1:1:1:1");
  AxTensorInterface ax_tensor0 = { { 1, 2, 3, 4, 5, 6, 7, 8, 9 }, 1, nullptr, 0 };
  AxTensorsInterface ax_tensors = { ax_tensor0 };
  try {
    Ax::ensure_input_tensors_compatible(cfg, ax_tensors);
    FAIL() << "Expected std::runtime_error";
  } catch (const std::runtime_error &e) {
    ASSERT_EQ(std::string(e.what()),
        "Model input #0 (1,2,3,4,5,6,7,8,9) has more dimensions than supported (8)");
  }
}

TEST(axstreamer_utils, ensure_input_tensors_compatible_wrong_first_shape)
{
  auto cfg = string_to_gst_tensors_config("1000:1:1:1:1:1:1:1,3:640:480:1:1:1:1:1");
  AxTensorInterface ax_tensor0 = { { 1024 }, 1, nullptr, 0 };
  AxTensorInterface ax_tensor1 = { { 480, 640, 3 }, 1, nullptr, 0 };
  AxTensorsInterface ax_tensors = { ax_tensor0, ax_tensor1 };
  try {
    Ax::ensure_input_tensors_compatible(cfg, ax_tensors);
    FAIL() << "Expected std::runtime_error";
  } catch (const std::runtime_error &e) {
    ASSERT_EQ(std::string(e.what()), "Model input #0 shape (1024) != given input shape (1000)");
  }
}

TEST(axstreamer_utils, ensure_input_tensors_compatible_wrong_second_shape)
{
  auto cfg = string_to_gst_tensors_config("1024:1:1:1:1:1:1:1,3:640:480:1:1:1:1:1");
  AxTensorInterface ax_tensor0 = { { 1024 }, 1, nullptr, 0 };
  AxTensorInterface ax_tensor1 = { { 480 }, 1, nullptr, 0 };
  AxTensorsInterface ax_tensors = { ax_tensor0, ax_tensor1 };
  try {
    Ax::ensure_input_tensors_compatible(cfg, ax_tensors);
    FAIL() << "Expected std::runtime_error";
  } catch (const std::runtime_error &e) {
    ASSERT_EQ(std::string(e.what()),
        "Model input #1 shape (480) != given input shape (480,640,3)");
  }
}

TEST(axstreamer_utils, ensure_input_tensors_compatible_wrong_second_shape2)
{
  auto cfg = string_to_gst_tensors_config("1024:1:1:1:1:1:1:1,640:1:1:1:1:1:1:1");
  AxTensorInterface ax_tensor0 = { { 1024 }, 1, nullptr, 0 };
  AxTensorInterface ax_tensor1 = { { 480, 640, 3 }, 1, nullptr, 0 };
  AxTensorsInterface ax_tensors = { ax_tensor0, ax_tensor1 };
  try {
    Ax::ensure_input_tensors_compatible(cfg, ax_tensors);
    FAIL() << "Expected std::runtime_error";
  } catch (const std::runtime_error &e) {
    ASSERT_EQ(std::string(e.what()),
        "Model input #1 shape (480,640,3) != given input shape (1,1,640)");
  }
}

TEST(slice_overlay, perfect_fit_no_overlap)
{
  auto [num_slices, overlap] = Ax::determine_overlap(100, 100, 0);
  EXPECT_EQ(1, num_slices);
  EXPECT_EQ(0, overlap);
}

TEST(slice_overlay, perfect_fit_with_overlap)
{
  auto [num_slices, overlap] = Ax::determine_overlap(100, 100, 10);
  EXPECT_EQ(1, num_slices);
  EXPECT_EQ(0, overlap);
}

TEST(slice_overlay, no_fit_with_overlap)
{
  auto [num_slices, overlap] = Ax::determine_overlap(110, 100, 10);
  EXPECT_EQ(2, num_slices);
  EXPECT_EQ(90, overlap);
}

TEST(slice_overlay, hd_with_overlap)
{
  auto [num_slices, overlap] = Ax::determine_overlap(1920, 640, 10);
  EXPECT_EQ(4, num_slices);
  EXPECT_EQ(213, overlap);
}

TEST(slice_overlay, hd_with_large_overlap)
{
  auto [num_slices, overlap] = Ax::determine_overlap(1080, 640, 25);
  EXPECT_EQ(3, num_slices);
  EXPECT_EQ(420, overlap);
}

TEST(axinferencenet, read_inferencenet_properties)
{
  Ax::Logger logger{ Ax::Severity::trace, nullptr, nullptr };
  std::istringstream f(
      "model=build/ces2025-ls/yolov8sseg-coco-onnx/1/model.json\n"
      "devices=metis-0:3:0\n"
      "double_buffer=True\n"
      "dmabuf_inputs=1\n"
      "dmabuf_outputs=true\n"
      "num_children=3\n"
      "max_inflight=4\n"
      "max_pending=8\n"
      "options=blahblah\n"
      "meta=master_detections\n"
      "preprocess0_lib=libtransform_roicrop.so\n"
      "preprocess0_options=meta_key:master_detections\n"
      "preprocess1_lib=libtransform_resize_cl.so\n"
      "preprocess1_options=width:640;height:640;blah\n"
      "preprocess1_batch=1\n"
      "postprocess0_lib=libdecode_yolov8seg.so\n"
      "postprocess0_options=meta_key:segmentations;\n"
      "postprocess0_mode=read\n"
      "postprocess1_lib=libinplace_nms.so\n"
      "postprocess1_options=nms_threshold:0.45;class_agnostic:0;location:CPU;\n");
  auto props = Ax::read_inferencenet_properties(f, logger);
  EXPECT_EQ(props.model, "build/ces2025-ls/yolov8sseg-coco-onnx/1/model.json");
  EXPECT_EQ(props.devices, "metis-0:3:0");
  EXPECT_EQ(props.double_buffer, true);
  EXPECT_EQ(props.dmabuf_inputs, true);
  EXPECT_EQ(props.dmabuf_outputs, true);
  EXPECT_EQ(props.skip_stride, 1);
  EXPECT_EQ(props.skip_count, 0);
  EXPECT_EQ(props.num_children, 3);
  EXPECT_EQ(props.max_inflight, 4);
  EXPECT_EQ(props.max_pending, 8);
  EXPECT_EQ(props.options, "blahblah");
  EXPECT_EQ(props.meta, "master_detections");
  EXPECT_EQ(props.preproc[0].lib, "libtransform_roicrop.so");
  EXPECT_EQ(props.preproc[0].options, "meta_key:master_detections");
  EXPECT_EQ(props.preproc[0].mode, "");
  EXPECT_EQ(props.preproc[1].lib, "libtransform_resize_cl.so");
  EXPECT_EQ(props.preproc[1].options, "width:640;height:640;blah");
  EXPECT_EQ(props.preproc[1].batch, "1");
  EXPECT_EQ(props.postproc[0].lib, "libdecode_yolov8seg.so");
  EXPECT_EQ(props.postproc[0].options, "meta_key:segmentations;");
  EXPECT_EQ(props.postproc[0].mode, "read");
  EXPECT_EQ(props.postproc[1].lib, "libinplace_nms.so");
  EXPECT_EQ(props.postproc[1].options, "nms_threshold:0.45;class_agnostic:0;location:CPU;");
}

TEST(axinferencenet, read_inferencenet_properties_reads_margin)
{
  Ax::Logger logger{ Ax::Severity::trace, nullptr, nullptr };
  std::istringstream f("margin=0.25\n");
  auto props = Ax::read_inferencenet_properties(f, logger);
  EXPECT_FLOAT_EQ(props.margin, 0.25f);
}

TEST(axinferencenet, read_inferencenet_properties_rejects_margin_outside_0_to_1)
{
  Ax::Logger logger{ Ax::Severity::trace, nullptr, nullptr };
  for (const auto *bad : { "-0.6", "1.5", "nan", "inf", "-inf" }) {
    std::istringstream f("margin="s + bad + "\n");
    auto props = Ax::read_inferencenet_properties(f, logger);
    EXPECT_FLOAT_EQ(props.margin, 0.0f) << "margin=" << bad;
  }
  std::istringstream edges("margin=1\n");
  EXPECT_FLOAT_EQ(Ax::read_inferencenet_properties(edges, logger).margin, 1.0f);
}

TEST(axinferencenet, read_inferencenet_properties_ignores_bad_operator_index)
{
  Ax::Logger logger{ Ax::Severity::trace, nullptr, nullptr };
  // postproc[-1] would alias preproc[MAX_OPERATORS - 1] in memory.
  std::istringstream f("postprocess-1_lib=libnegative.so\n"
                       "preprocess1x_lib=libsuffix.so\n"
                       "preprocess_lib=libnoindex.so\n"
                       "preprocess8_lib=libtoobig.so\n");
  auto props = Ax::read_inferencenet_properties(f, logger);
  for (const auto &op : props.preproc) {
    EXPECT_EQ(op.lib, "");
  }
  for (const auto &op : props.postproc) {
    EXPECT_EQ(op.lib, "");
  }
}

TEST(axinferencenet, load_inferencenet_plugins_refuses_a_gap_in_the_stages)
{
  Ax::Logger logger{ Ax::Severity::trace, nullptr, nullptr };
  Ax::InferenceNetProperties props;
  props.preproc[1].lib = "libtransform_resize.so";
  EXPECT_THROW(Ax::load_inferencenet_plugins(props, logger, nullptr), std::runtime_error);

  Ax::InferenceNetProperties post_gap;
  post_gap.postproc[2].lib = "libinplace_nms.so";
  EXPECT_THROW(Ax::load_inferencenet_plugins(post_gap, logger, nullptr), std::runtime_error);
}

TEST(axinferencenet, load_inferencenet_plugins_accepts_no_stages)
{
  Ax::Logger logger{ Ax::Severity::trace, nullptr, nullptr };
  Ax::InferenceNetProperties props;
  auto loaded = Ax::load_inferencenet_plugins(props, logger, nullptr);
  EXPECT_TRUE(loaded.preproc.empty());
  EXPECT_TRUE(loaded.postproc.empty());
}

TEST(axinferencenet, read_inferencenet_properties_does_not_exist)
{
  Ax::Logger logger{ Ax::Severity::trace };
  ASSERT_THROW(Ax::read_inferencenet_properties("does_not_exist.axnet", logger),
      std::runtime_error);
}

TEST(axinferencenet, next_frame_events_leave_later_frames_events_queued)
{
  gst_init(nullptr, nullptr);
  //  Only compared, never dereferenced
  auto *pad = reinterpret_cast<GstPad *>(0x1);
  event_queue events;
  auto *first = gst_event_new_tag(gst_tag_list_new_empty());
  auto *second = gst_event_new_tag(gst_tag_list_new_empty());
  events.queue.push({ pad, Ax::as_handle(first) });
  events.queue.push({});
  events.queue.push({ pad, Ax::as_handle(second) });
  events.queue.push({});

  auto taken = take_next_frame_events(events);
  ASSERT_EQ(1u, taken.size());
  EXPECT_EQ(first, taken.front().event.get());

  taken = take_next_frame_events(events);
  ASSERT_EQ(1u, taken.size());
  EXPECT_EQ(second, taken.front().event.get());
  EXPECT_TRUE(events.queue.empty());
}

//  The file of the plugin that provides axinferencenet, or empty if none does.
static std::string
axinferencenet_plugin_file()
{
  auto *factory = gst_element_factory_find("axinferencenet");
  if (!factory) {
    return {};
  }
  std::string file;
  if (auto *plugin = gst_plugin_feature_get_plugin(GST_PLUGIN_FEATURE(factory))) {
    if (const auto *name = gst_plugin_get_filename(plugin)) {
      file = name;
    }
    gst_object_unref(plugin);
  }
  gst_object_unref(factory);
  return file;
}

//  unittest_ax links the axstreamer plugin library, so when no GST_PLUGIN_PATH
//  names it (as under ctest), load that same file as the plugin. The tests cast
//  the element to this build's GstAxInferenceNet, so an axinferencenet from any
//  other file, such as an installed or older build, fails here.
static void
ensure_axstreamer_plugin()
{
  auto *symbol = &take_next_frame_events;
  Dl_info info{};
  ASSERT_TRUE(dladdr(reinterpret_cast<void *>(symbol), &info));
  auto file = axinferencenet_plugin_file();
  if (file.empty()) {
    GError *error = nullptr;
    GstPlugin *plugin = gst_plugin_load_file(info.dli_fname, &error);
    ASSERT_NE(plugin, nullptr) << info.dli_fname << ": " << (error ? error->message : "");
    gst_object_unref(plugin);
    file = axinferencenet_plugin_file();
  }
  std::error_code ec;
  ASSERT_TRUE(std::filesystem::equivalent(file, info.dli_fname, ec))
      << "axinferencenet comes from " << (file.empty() ? "no file" : file)
      << ", not from the plugin this test links, " << info.dli_fname;
}

// axinferencenet with loop=true, fed by two test-owned src pads that answer the
// loop seek. The inference is a mock with fixed shapes, so no model file or device is needed.
class axinferencenet_loop : public ::testing::Test
{
  protected:
  GstElement *pipeline = nullptr;
  GstElement *inf = nullptr;
  GstPad *src[2] = {};
  GstPad *sinkpad[2] = {};
  int refs = 0;
  std::atomic<int> seeks = 0;
  std::atomic<bool> seek_result = true;
  std::function<void()> on_first_seek;

  static gboolean src_event(GstPad *pad, GstObject *, GstEvent *event)
  {
    auto *self = static_cast<axinferencenet_loop *>(gst_pad_get_element_private(pad));
    const bool seek = GST_EVENT_TYPE(event) == GST_EVENT_SEEK;
    gst_event_unref(event);
    if (seek && pad == self->src[0]) {
      if (++self->seeks == 1 && self->on_first_seek) {
        self->on_first_seek();
      }
    }
    return seek ? self->seek_result.load() : TRUE;
  }

  virtual GstElement *new_parent()
  {
    return gst_pipeline_new(nullptr);
  }

  void SetUp() override
  {
    gst_init(nullptr, nullptr);
    ASSERT_NO_FATAL_FAILURE(ensure_axstreamer_plugin());
    pipeline = new_parent();
    inf = gst_element_factory_make("axinferencenet", nullptr);
    ASSERT_NE(inf, nullptr);
    auto *sink = gst_element_factory_make("fakesink", nullptr);
    g_object_set(sink, "async", FALSE, "sync", FALSE, nullptr);
    g_object_set(inf, "model", "mock-model.json", "options",
        "mock-load:1;mock-shapes:1x640x480x4,1x224x224x64", "loop", TRUE, nullptr);
    gst_bin_add_many(GST_BIN(pipeline), inf, sink, nullptr);
    ASSERT_TRUE(gst_element_link(inf, sink));
    for (int n = 0; n != 2; ++n) {
      sinkpad[n] = gst_element_request_pad_simple(inf, "sink_%u");
      src[n] = gst_pad_new(nullptr, GST_PAD_SRC);
      gst_pad_set_element_private(src[n], this);
      gst_pad_set_event_function(src[n], src_event);
      gst_pad_set_active(src[n], TRUE);
      ASSERT_EQ(gst_pad_link_full(src[n], sinkpad[n], GST_PAD_LINK_CHECK_NOTHING),
          GST_PAD_LINK_OK);
    }
    ASSERT_EQ(gst_element_set_state(pipeline, GST_STATE_PAUSED), GST_STATE_CHANGE_SUCCESS);
    refs = GST_OBJECT_REFCOUNT_VALUE(inf);
  }

  void TearDown() override
  {
    if (pipeline) {
      gst_element_set_state(pipeline, GST_STATE_NULL);
    }
    for (int n = 0; n != 2; ++n) {
      if (src[n]) {
        gst_object_unref(src[n]);
      }
      if (sinkpad[n]) {
        gst_element_release_request_pad(inf, sinkpad[n]);
        gst_object_unref(sinkpad[n]);
      }
    }
    if (pipeline) {
      gst_object_unref(pipeline);
    }
  }

  void flush(int n)
  {
    gst_pad_push_event(src[n], gst_event_new_flush_start());
    gst_pad_push_event(src[n], gst_event_new_flush_stop(TRUE));
  }

  template <typename Pred> static bool wait_for(Pred pred)
  {
    for (int n = 0; n != 200 && !pred(); ++n) {
      g_usleep(10000);
    }
    return pred();
  }

  //  Each queued loop seek holds a ref on inf until it has run, so this returns
  //  once every seek queued so far has finished.
  bool wait_for_queued_seeks()
  {
    return wait_for([this] { return GST_OBJECT_REFCOUNT_VALUE(inf) == refs; });
  }
};

TEST_F(axinferencenet_loop, eos_on_second_pad_during_rewind_does_not_seek_again)
{
  //  Pad 0's flush completes before pad 1's EOS arrives, as the sources race in a
  //  real flushing seek. Pad 1's EOS belongs to the old segment and must not rewind again.
  on_first_seek = [this] {
    flush(0);
    gst_pad_push_event(src[1], gst_event_new_eos());
    flush(1);
  };
  gst_pad_push_event(src[0], gst_event_new_eos());
  ASSERT_TRUE(wait_for_queued_seeks());
  EXPECT_EQ(seeks, 1);
}

TEST_F(axinferencenet_loop, failed_seek_ends_the_stream)
{
  //  No flush follows a failed seek, so the pad would stay flushing forever. Once the net
  //  has run a frame, at_eos ends the stream; this net never runs, so check the state.
  seek_result = false;
  gst_pad_push_event(src[0], gst_event_new_eos());
  ASSERT_TRUE(wait_for_queued_seeks());
  auto *net = reinterpret_cast<GstAxInferenceNet *>(inf);
  EXPECT_TRUE(net->at_eos);
  std::lock_guard<std::mutex> lock(*net->flushing_mutex);
  EXPECT_TRUE(net->flushing_pads->empty());
}

TEST_F(axinferencenet_loop, eos_after_failed_seek_does_not_seek_again)
{
  seek_result = false;
  gst_pad_push_event(src[0], gst_event_new_eos());
  ASSERT_TRUE(wait_for_queued_seeks());
  gst_pad_push_event(src[1], gst_event_new_eos());
  ASSERT_TRUE(wait_for_queued_seeks());
  EXPECT_EQ(seeks, 1);
}

TEST_F(axinferencenet_loop, eos_of_a_rewound_pad_during_the_seek_rewinds_again)
{
  //  Pad 0's source restarts and its short clip ends while the seek is still reaching
  //  pad 1's source. That EOS ends pad 0's new segment, so the loop rewinds again;
  //  otherwise pad 0 stays flushing and no later EOS can start a rewind.
  on_first_seek = [this] {
    flush(0);
    gst_pad_push_event(src[0], gst_event_new_eos());
    flush(1);
  };
  gst_pad_push_event(src[0], gst_event_new_eos());
  ASSERT_TRUE(wait_for_queued_seeks());
  EXPECT_EQ(seeks, 2);
  EXPECT_FALSE(reinterpret_cast<GstAxInferenceNet *>(inf)->loop_seeking);
}

// The same element in a plain bin, so there is no pipeline to send the rewind seek to.
class axinferencenet_loop_no_pipeline : public axinferencenet_loop
{
  protected:
  GstElement *new_parent() override
  {
    return gst_bin_new(nullptr);
  }
};

TEST_F(axinferencenet_loop_no_pipeline, eos_ends_the_stream)
{
  gst_pad_push_event(src[0], gst_event_new_eos());
  auto *net = reinterpret_cast<GstAxInferenceNet *>(inf);
  EXPECT_TRUE(net->at_eos);
  std::lock_guard<std::mutex> lock(*net->flushing_mutex);
  EXPECT_TRUE(net->flushing_pads->empty());
}

// AxInferenceNet's async path with a fake batch-4 inference that completes only
// when the test says, in any order. Each frame is one RGBA pixel whose first byte
// is the frame number; the preproc copies it into the frame's batch slot, the fake
// copies input to output, and the decode records what it read from its slot.
namespace
{
constexpr int fake_batch = 4;

class FakeBatchedInference : public Ax::Inference
{
  public:
  FakeBatchedInference(Ax::InferenceReadyCallback callback, bool low_latency)
      : callback(std::move(callback)),
        low_latency(low_latency)
  {
  }
  bool is_low_latency() const override
  {
    return low_latency;
  }
  int batch_size() const override
  {
    return fake_batch;
  }
  const AxTensorsInterface &input_shapes() const override
  {
    return shapes;
  }
  const AxTensorsInterface &output_shapes() const override
  {
    return shapes;
  }
  void dispatch(Ax::InferenceParams params) override
  {
    {
      std::lock_guard lock(mutex);
      dispatched.push_back(std::move(params));
    }
    cv.notify_all();
  }
  //  The synchronous path collects each batch in dispatch order.
  void collect() override
  {
    if (!low_latency) {
      copy_output(collected++);
    }
  }

  bool wait_for_dispatches(size_t n)
  {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, 5s, [&] { return dispatched.size() >= n; });
  }

  size_t num_dispatched()
  {
    std::lock_guard lock(mutex);
    return dispatched.size();
  }

  void complete(size_t n, bool ok = true)
  {
    callback(copy_output(n), ok);
  }

  //  So that stop() is not left waiting on a batch a failed test never completed.
  void complete_rest()
  {
    //  The synchronous path collects its batches and never waits on the callback.
    if (!low_latency) {
      return;
    }
    for (size_t n = 0; n != num_dispatched(); ++n) {
      std::unique_lock lock(mutex);
      if (completed.contains(n)) {
        continue;
      }
      lock.unlock();
      complete(n);
    }
  }

  private:
  uint64_t copy_output(size_t n)
  {
    std::shared_ptr<void> input;
    std::shared_ptr<void> output;
    Ax::SharedFD input_fd;
    uint64_t idx;
    {
      std::lock_guard lock(mutex);
      const auto &params = dispatched.at(n);
      if (!params.input_ptrs.empty()) {
        input = params.input_ptrs[0];
      }
      if (!params.input_fds.empty()) {
        input_fd = params.input_fds[0];
      }
      output = params.output_ptrs[0];
      idx = params.frame_id;
      completed.insert(n);
    }
    const auto size = shapes[0].total_bytes();
    if (input) {
      std::memcpy(output.get(), input.get(), size);
    } else {
      //  A dma_buf input reaches the device as its fd alone, so read it from there.
      auto *mapped = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, input_fd->fd, 0);
      if (mapped == MAP_FAILED) {
        ADD_FAILURE() << "cannot map the dma_buf input";
      } else {
        std::memcpy(output.get(), mapped, size);
        ::munmap(mapped, size);
      }
    }
    return idx;
  }

  Ax::InferenceReadyCallback callback;
  bool low_latency;
  size_t collected = 0;
  std::set<size_t> completed;
  AxTensorsInterface shapes{ { { fake_batch, 1, 1, 4 }, 1 } };
  std::mutex mutex;
  std::condition_variable cv;
  std::deque<Ax::InferenceParams> dispatched;
};

//  The net destroys its inference inside stop(), so it gets this forwarder and
//  the fixture keeps the fake alive for TearDown's completion loop.
class ForwardingInference : public Ax::Inference
{
  public:
  explicit ForwardingInference(std::shared_ptr<FakeBatchedInference> fake)
      : fake(std::move(fake))
  {
  }
  bool is_low_latency() const override
  {
    return fake->is_low_latency();
  }
  int batch_size() const override
  {
    return fake->batch_size();
  }
  const AxTensorsInterface &input_shapes() const override
  {
    return fake->input_shapes();
  }
  const AxTensorsInterface &output_shapes() const override
  {
    return fake->output_shapes();
  }
  void dispatch(Ax::InferenceParams params) override
  {
    fake->dispatch(std::move(params));
  }
  void collect() override
  {
    fake->collect();
  }

  private:
  std::shared_ptr<FakeBatchedInference> fake;
};

class PixelToTensor : public Ax::Transform
{
  public:
  std::string name() const override
  {
    return "pixel_to_tensor";
  }
  std::string mode() const override
  {
    return "";
  }
  const Ax::StringSet &allowed_properties() const override
  {
    static const Ax::StringSet none;
    return none;
  }
  void set_dynamic_properties(const Ax::StringMap &) override
  {
  }
  bool has_transform() const override
  {
    return true;
  }
  bool has_set_output_interface() const override
  {
    return true;
  }
  bool has_set_output_interface_from_meta() const override
  {
    return false;
  }
  void transform(const AxDataInterface &input, const AxDataInterface &output,
      unsigned int, unsigned int, Ax::MetaMap &) override
  {
    std::memcpy(std::get<AxTensorsInterface>(output)[0].data,
        std::get<AxVideoInterface>(input).data, 4);
  }
  AxDataInterface set_output_interface(const AxDataInterface &) override
  {
    return AxTensorsInterface{ { { 1, 1, 1, 4 }, 1 } };
  }
  AxDataInterface set_output_interface_from_meta(const AxDataInterface &input,
      unsigned int, unsigned int, Ax::MetaMap &) override
  {
    return input;
  }
  bool can_passthrough(const AxDataInterface &, const AxDataInterface &) const override
  {
    return false;
  }
  bool query_supports(Ax::PluginFeature) const override
  {
    return false;
  }
};

class RecordDecode : public Ax::Decode
{
  public:
  explicit RecordDecode(std::vector<int> &decoded)
      : decoded(decoded)
  {
  }
  std::string name() const override
  {
    return "record_decode";
  }
  std::string mode() const override
  {
    return "";
  }
  const Ax::StringSet &allowed_properties() const override
  {
    static const Ax::StringSet none;
    return none;
  }
  void set_dynamic_properties(const Ax::StringMap &) override
  {
  }
  void decode_to_meta(const AxTensorsInterface &tensors, unsigned int,
      unsigned int, Ax::MetaMap &, const AxDataInterface &) override
  {
    decoded.push_back(*static_cast<const uint8_t *>(tensors[0].data));
  }

  private:
  std::vector<int> &decoded;
};

struct Done {
  uint64_t frame_id;
  bool end_of_input;
  bool inference_failed;
};

class axinferencenet_batched : public ::testing::Test
{
  protected:
  Ax::Logger logger{ Ax::Severity::warning };
  std::shared_ptr<FakeBatchedInference> fake;
  std::unique_ptr<Ax::InferenceNet> net;
  std::vector<int> decoded; //  only written by the decode thread, read after EOS
  std::mutex mutex;
  std::condition_variable cv;
  std::vector<Done> done;
  std::array<std::array<uint8_t, 4>, 16> pixels{};
  std::array<Ax::MetaMap, 16> metas;
  bool dmabuf_inputs = false;
  bool low_latency = true;

  void SetUp() override
  {
    Ax::LoadedInferenceNetProperties props;
    props.dmabuf_inputs = dmabuf_inputs;
    props.preproc.push_back(std::make_unique<PixelToTensor>());
    props.postproc.push_back(std::make_unique<RecordDecode>(decoded));
    net = Ax::create_inference_net(
        std::move(props), logger,
        [this](Ax::CompletedFrame &frame) {
          {
            std::lock_guard lock(mutex);
            done.push_back({ frame.frame_id, frame.end_of_input, frame.inference_failed });
          }
          cv.notify_all();
        },
        {}, nullptr,
        [this](Ax::InferenceReadyCallback callback) {
          fake = std::make_shared<FakeBatchedInference>(std::move(callback), low_latency);
          return std::make_unique<ForwardingInference>(fake);
        });
  }

  void TearDown() override
  {
    //  A failed test can leave a batch to be dispatched while stop() runs, so
    //  keep completing batches until stop() returns.
    std::atomic<bool> stopped{ false };
    std::thread stopper([&] {
      net->stop();
      stopped = true;
    });
    while (!stopped) {
      fake->complete_rest();
      std::this_thread::sleep_for(1ms);
    }
    stopper.join();
  }

  void push_frames(int n)
  {
    for (int i = 0; i != n; ++i) {
      pixels[i][0] = uint8_t(i + 1);
      AxVideoInterface video{ { 1, 1, 4, 0, AxVideoFormat::RGBA },
        pixels[i].data(), { 4 } };
      net->push_new_frame({}, video, metas[i], 0);
    }
    net->end_of_input();
  }

  bool wait_for_eos()
  {
    std::unique_lock lock(mutex);
    return cv.wait_for(
        lock, 5s, [&] { return !done.empty() && done.back().end_of_input; });
  }

  size_t num_done()
  {
    std::lock_guard lock(mutex);
    return done.size();
  }

  std::vector<uint64_t> done_frame_ids()
  {
    std::vector<uint64_t> ids;
    for (auto &d : done) {
      if (!d.end_of_input) {
        ids.push_back(d.frame_id);
      }
    }
    return ids;
  }
};

//  The model input in a dma_buf, as on Metis: unmapping it nulls its data,
//  which the heap allocator's does not.
class axinferencenet_batched_dmabuf : public axinferencenet_batched
{
  protected:
  void SetUp() override
  {
    if (!has_dma_heap()) {
      GTEST_SKIP() << "Skipping test as dma heap is not available";
    }
    dmabuf_inputs = true;
    axinferencenet_batched::SetUp();
  }

  void TearDown() override
  {
    if (net) {
      axinferencenet_batched::TearDown();
    }
  }
};

class axinferencenet_batched_sync : public axinferencenet_batched
{
  protected:
  void SetUp() override
  {
    low_latency = false;
    axinferencenet_batched::SetUp();
  }
};
} // namespace

TEST_F(axinferencenet_batched, partial_batch_at_end_of_input_is_dispatched)
{
  push_frames(6);
  ASSERT_TRUE(fake->wait_for_dispatches(2));
  fake->complete(0);
  fake->complete(1);
  ASSERT_TRUE(wait_for_eos());
  EXPECT_EQ(fake->num_dispatched(), 2u);
  EXPECT_EQ(done_frame_ids(), (std::vector<uint64_t>{ 0, 1, 2, 3, 4, 5 }));
  EXPECT_EQ(decoded, (std::vector<int>{ 1, 2, 3, 4, 5, 6 }));
}

TEST_F(axinferencenet_batched, full_batch_at_end_of_input_dispatches_once)
{
  push_frames(4);
  ASSERT_TRUE(fake->wait_for_dispatches(1));
  fake->complete(0);
  ASSERT_TRUE(wait_for_eos());
  EXPECT_EQ(fake->num_dispatched(), 1u);
  EXPECT_EQ(done.size(), 5u);
  EXPECT_EQ(decoded, (std::vector<int>{ 1, 2, 3, 4 }));
}

TEST_F(axinferencenet_batched, later_batch_completing_first_keeps_frame_order)
{
  push_frames(8);
  ASSERT_TRUE(fake->wait_for_dispatches(2));
  fake->complete(1);
  std::this_thread::sleep_for(50ms);
  EXPECT_EQ(num_done(), 0u);
  fake->complete(0);
  ASSERT_TRUE(wait_for_eos());
  EXPECT_EQ(done_frame_ids(), (std::vector<uint64_t>{ 0, 1, 2, 3, 4, 5, 6, 7 }));
  EXPECT_EQ(decoded, (std::vector<int>{ 1, 2, 3, 4, 5, 6, 7, 8 }));
}

TEST_F(axinferencenet_batched_dmabuf, frames_after_end_of_input_mid_batch_get_a_mapped_buffer)
{
  //  The shortest of four streams ends the input in the second batch, while
  //  each other stream still has a frame on its way in, so those three follow
  //  the end of input. They are not inferred.
  push_frames(6);
  for (int i = 6; i != 9; ++i) {
    pixels[i][0] = uint8_t(i + 1);
    AxVideoInterface video{ { 1, 1, 4, 0, AxVideoFormat::RGBA }, pixels[i].data(), { 4 } };
    net->push_new_frame({}, video, metas[i], i - 5);
  }
  ASSERT_TRUE(fake->wait_for_dispatches(2));
  fake->complete(0);
  fake->complete(1);
  ASSERT_TRUE(wait_for_eos());
  EXPECT_EQ(fake->num_dispatched(), 2u);
  EXPECT_EQ(decoded, (std::vector<int>{ 1, 2, 3, 4, 5, 6 }));
}

TEST_F(axinferencenet_batched_sync, frames_after_end_of_input_mid_batch_start_their_own_batch)
{
  //  The synchronous path infers frames that follow the end of input, so
  //  each must start a new batch and decode to its own pixels. It forwards
  //  only frames with a buffer handle, and a batch only once the next is
  //  dispatched, so frames 11-14 push frames 7-10 out.
  auto push = [&](int i) {
    pixels[i][0] = uint8_t(i + 1);
    AxVideoInterface video{ { 1, 1, 4, 0, AxVideoFormat::RGBA }, pixels[i].data(), { 4 } };
    net->push_new_frame(std::make_shared<int>(i), video, metas[i], 0);
  };
  for (int i = 0; i != 6; ++i) {
    push(i);
  }
  net->end_of_input();
  for (int i = 6; i != 14; ++i) {
    push(i);
  }
  {
    std::unique_lock lock(mutex);
    ASSERT_TRUE(cv.wait_for(lock, 5s, [&] { return done.size() == 11; }));
  }
  EXPECT_EQ(decoded, (std::vector<int>{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }));
}

TEST_F(axinferencenet_batched, failed_batch_marks_every_frame_failed)
{
  push_frames(8);
  ASSERT_TRUE(fake->wait_for_dispatches(2));
  fake->complete(0, false);
  fake->complete(1);
  ASSERT_TRUE(wait_for_eos());
  ASSERT_EQ(done.size(), 9u);
  for (int i = 0; i != 8; ++i) {
    EXPECT_EQ(done[i].inference_failed, i < 4) << "frame " << i;
  }
}
