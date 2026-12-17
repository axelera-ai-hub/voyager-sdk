// Copyright Axelera AI, 2024
#include "AxInferenceNet.hpp"
#include "AxDataInterface.h"
#include "AxInference.hpp"
#include "AxLog.hpp"
#include "AxMeta.hpp"
#include "AxMetaMargin.hpp"
#include "AxMetaObjectDetection.hpp"
#include "AxMetaStreamId.hpp"
#include "AxOpenCl.hpp"
#include "AxStreamerUtils.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <unordered_map>
#include <vector>
#include "AxTracy.hpp" // [tracy] no-op unless AX_ENABLE_TRACY


namespace Ax
{

struct Frame : public CompletedFrame {
  SharedBatchBufferView op_input;
  bool skip_inference = false;
  int stream_id;
  int subframe_index = 0;
  int number_of_subframes = 1;
  time_point timestamp;
  time_point latency_start;
  time_point inference_start;

  // these are used in the low latency inference mode only
  uint64_t global_frame_idx{ 0 };
  int batch_slot{ 0 };
  bool inference_ready{ false };
  std::shared_ptr<BatchedBuffer> inf_batched_input;
  std::shared_ptr<BatchedBuffer> inf_batched_output;
};

using Buffers = std::list<ManagedDataInterface>;

class Operator
{
  public:
  Operator(Ax::Logger &logger, std::unique_ptr<Ax::Plugin> &&pplugin)
      : logger(logger),
        pplugin(std::move(pplugin))
  {
  }

  std::string name() const
  {
    return pplugin->name();
  }

  //  Note: input will be consumed by the operator
  //  It might be returned in the output if the operator is in-place
  virtual SharedBatchBufferView execute(const AxVideoInterface &video,
      SharedBatchBufferView input, unsigned int subframe_index,
      unsigned int number_of_subframes, MetaMap &meta_map)
      = 0;

  virtual AxDataInterface allocate_output(const AxDataInterface &input) = 0;

  virtual void set_allocator(int batch_size, DataInterfaceAllocator &) = 0;

  virtual bool supports_crop() const = 0;

  virtual void downstream_supports_crop(bool) = 0;

  virtual bool supports_opencl() const = 0;

  virtual void downstream_supports_opencl(bool) = 0;

  virtual bool consumes_frames() const = 0;

  virtual bool supports_dmabuf() const = 0;

  virtual bool passes_dmabuf_through() const = 0;

  virtual void downstream_supports_dmabuf(bool) = 0;

  virtual ~Operator() = default;

  Ax::Logger &logger;

  protected:
  std::unique_ptr<Ax::Plugin> pplugin;
};

class OperatorList
{
  public:
  // [tracy] `phase` is "pre" or "post". Exactly two OperatorList instances exist
  // (pre_ops / post_ops), so the phase is already implicit in which one you are
  // looking at - this just makes it visible in a trace, on the thread label.
  explicit OperatorList(Logger &logger, LatencyCallback log_latency,
      Ax::DataInterfaceAllocator &default_alloc, Ax::DataInterfaceAllocator &null_alloc,
      std::vector<std::unique_ptr<Ax::Plugin>> &&plugins, const char *phase);

  AxDataInterface compile(const AxDataInterface &input, int batch_size,
      std::function<void(std::unique_ptr<Ax::Frame>)> release_frame);

  void set_last_allocator(int batch_size, DataInterfaceAllocator &allocator, bool dmabuf_downstream)
  {
    operators.back()->set_allocator(batch_size, allocator);
    operators.back()->downstream_supports_dmabuf(dmabuf_downstream);
    //  A last op that hands a dma_buf on unchanged lets the op before it write
    //  the model input itself, when that op can write a dma_buf.
    if (dmabuf_downstream && batch_size == 1 && operators.size() > 1
        && operators.back()->passes_dmabuf_through()) {
      auto &before = operators[operators.size() - 2];
      if (before->supports_dmabuf()) {
        before->set_allocator(batch_size, allocator);
      }
    }
  }

  BlockingQueue<std::unique_ptr<Ax::Frame>> &input_queue()
  {
    return links.front();
  }

  BlockingQueue<std::unique_ptr<Ax::Frame>> &output_queue()
  {
    return links.back();
  }

  void stop()
  {
    for (auto &q : links) {
      q.stop();
    }
    // With the queues stopped each thread returns after its current execute(), so a
    // stopped list leaves nothing running that uses the logger or the frame pool.
    threads.clear();
  }

  bool supports_opencl_buffers()
  {
    return !operators.empty() && operators.front()->supports_opencl();
  }

  bool supports_dmabuf()
  {
    return !operators.empty() && operators.front()->supports_dmabuf();
  }

  private:
  void log_throughput(const std::string &op, time_point throughput_start,
      time_point latency_start);

  void operator_thread(int which, std::function<void(std::unique_ptr<Ax::Frame>)> release_frame);

  Logger &logger;
  LatencyCallback log_latency;
  Ax::DataInterfaceAllocator &default_alloc;
  Ax::DataInterfaceAllocator &null_alloc;
  // [tracy] "pre" or "post"; only used to label threads. [[maybe_unused]]
  // because with Tracy disabled AX_TRACY_THREAD_NAME discards its arguments,
  // leaving this member written but never read - which clang's -Wall reports as
  // -Wunused-private-field and this tree compiles with -Werror. GCC has no such
  // warning, so a GCC-only check would not catch it. The attribute is clang-only
  // in turn: GCC 11 ignores it on a data member and warns (-Werror=attributes).
#if defined(__clang__)
  [[maybe_unused]]
#endif
  const char *phase_;
  std::deque<BlockingQueue<std::unique_ptr<Ax::Frame>>> links;
  std::vector<std::unique_ptr<Operator>> operators;
  struct OpCallParams {
    Operator *op;
  };
  std::vector<std::jthread> threads;
};

struct supported_features {
  bool opencl_buffers = false;
  bool dmabuffers = false;
};

supported_features
get_supported_features(Ax::Operator &op)
{
  return supported_features{
    .opencl_buffers = op.supports_opencl(),
    .dmabuffers = op.supports_dmabuf(),
  };
}

bool
is_opencl_buffer(std::shared_ptr<Ax::BatchedBuffer> input)
{
  return input->is_opencl();
}

bool
is_dmabuf_buffer(std::shared_ptr<Ax::BatchedBuffer> &input)
{
  return input->is_dmabuf();
}

bool
map(std::shared_ptr<Ax::BatchedBuffer> &input, supported_features supports, Ax::MapType type)
{
  if (supports.opencl_buffers && is_opencl_buffer(input)) {
    //  If the input is an opencl buffer then we do not need to map it
    //  We can use it directly in the plugin
    return false;
  }
  if (supports.dmabuffers && is_dmabuf_buffer(input)) {
    //  If the input is a dmabuf then we do not need to map it
    //  We can use it directly in the plugin
    return false;
  }
  //  The plugin uses system memory so let's map to the CPU
  input->map(type);
  return true;
}

bool
unmap(std::shared_ptr<Ax::BatchedBuffer> &input, supported_features supports)
{
  if (supports.opencl_buffers && is_opencl_buffer(input)) {
    //  If the input is an opencl buffer then we do not need to map it
    //  We can use it directly in the plugin
    return false;
  }
  if (supports.dmabuffers && is_dmabuf_buffer(input)) {
    //  If the input is a dmabuf then we do not need to map it
    //  We can use it directly in the plugin
    return false;
  }
  //  The plugin uses system memory so let's map to the CPU
  input->unmap();
  return true;
}

class AxInferenceNet : public InferenceNet
{
  public:
  AxInferenceNet(Ax::LoadedInferenceNetProperties &&properties,
      AxAllocationContext *context, Ax::Logger &logger, InferenceDoneCallback done_callback,
      LatencyCallback latency_callback, InferenceFactory make_inference);

  void push_new_frame(std::shared_ptr<void> &&buffer,
      const AxVideoInterface &video, MetaMap &axmetamap, int stream_id) override;
  void stop() override;
  void end_of_input() override;
  void cascade_frame(CompletedFrame &frame) override;
  bool supports_opencl_buffers(const AxVideoInterface &video) override;
  bool supports_dmabuf() override;
  int frames_required_for_inference() const override;

  void distributor_thread();

  private:
  void release_frame(std::unique_ptr<Ax::Frame> frame);
  void init_frame(Ax::Frame &frame);
  std::unique_ptr<Ax::Frame> build_eos_frame(
      Frame *last_frame, int batch, std::shared_ptr<BatchedBuffer> batched);
  bool unbatch(std::queue<std::unique_ptr<Ax::Frame>> &pending_frames,
      std::shared_ptr<BatchedBuffer> out, int batch_size, int current_batch,
      const ManagedDataInterface &output);
  std::unique_ptr<Ax::Frame> next_frame(
      bool at_eos, const SharedBatchBufferView &last_good_input);

  struct Stream {
    std::atomic_uint64_t frame_id{ 0 };
  };

  void inference_thread(const int batch_size);
  void inference_thread_low_latency();
  void inference_low_latency_ready(uint64_t idx, bool ok);
  void drain_reorder_queue();
  std::unique_ptr<Frame> new_frame();
  void initialise_pipeline(const AxVideoInterface &video);
  void update_stream_latency(int which, std::chrono::microseconds latency);
  void update_frame_latency(Frame &frame, const char *label);
  void log_latency(const std::string &op, std::chrono::high_resolution_clock::time_point start);
  void finalize_thread();

  const InferenceProperties properties;
  AxAllocationContextHandle context_;
  Logger &logger;
  std::vector<std::unique_ptr<Frame>> frame_pool;
  std::mutex frame_pool_mutex;

  // note the order of destruction is really important here. will need to tidy
  // this up but the queues must be destroyed before the pools
  std::unique_ptr<DataInterfaceAllocator> inf_input_allocator;
  std::unique_ptr<DataInterfaceAllocator> inf_output_allocator;
  std::unique_ptr<DataInterfaceAllocator> allocator;
  std::unique_ptr<NullDataInterfaceAllocator> null_allocator;
  std::unique_ptr<BatchedBufferPool> inf_input_pool;
  std::unique_ptr<BatchedBufferPool> inf_output_pool;
  std::unordered_map<int, Stream> streams;
  std::mutex streams_mutex;
  std::once_flag compile_once_flag;
  InferenceDoneCallback done_callback;
  LatencyCallback latency_callback;
  int num_to_flush = 0;

  OperatorList pre_ops;
  std::unique_ptr<Inference> inference;
  OperatorList post_ops;

  BlockingQueue<std::unique_ptr<Ax::Frame>> distributor_queue;

  std::vector<std::jthread> threads;
  std::jthread distributor;
  std::jthread push_thread;
  // used in low-latency inference mode only
  std::atomic_uint64_t global_frame_idx{ 0 };
  std::mutex reorder_mutex;
  std::condition_variable reorder_cv;
  std::deque<std::unique_ptr<Ax::Frame>> reorder_queue;
  // Frames popped from reorder_queue but not yet pushed to post_ops; guarded
  // by reorder_mutex. See inference_low_latency_ready()/drain_reorder_queue().
  size_t pending_forward_count = 0;
  // Serializes the "pop consecutive ready frames from the front of
  // reorder_queue, then forward them to post_ops" sequence in
  // inference_low_latency_ready() across concurrent completion callbacks
  // (async_mode's completions arrive on whatever thread axruntime calls back
  // on, so this function can run concurrently on multiple threads). Without
  // it, two threads can each correctly pop a different ready frame under
  // reorder_mutex, then race to call post_ops.input_queue().push() with no
  // ordering guarantee between them -- silently re-reordering frames that
  // reorder_queue had already put back in order. Deliberately a separate
  // mutex from reorder_mutex: the dispatch thread (inference_thread_low_latency)
  // never needs forward_mutex, so it's never blocked by the potentially-slow
  // (and potentially queue-blocking) forwarding work this guards.
  std::mutex forward_mutex;
};

class TransformOp : public Ax::Operator
{
  public:
  TransformOp(Ax::Logger &logger, std::unique_ptr<Ax::Plugin> pplugin_,
      Ax::DataInterfaceAllocator &alloc)
      : Operator(logger, std::move(pplugin_)),
        plugin(static_cast<Ax::Transform &>(*pplugin)),
        allocator(&alloc),
        pool{ std::make_unique<Ax::BatchedBufferPool>(1, AxDataInterface{}, *allocator) },
        batch{ 1 }
  {
  }

  Ax::SharedBatchBufferView batch_output(std::shared_ptr<Ax::BatchedBuffer> output_buffer)
  {
    if (++current_batch != batch) {
      out_buf = std::move(output_buffer);
      return get_shared_view_of_batch_buffer(out_buf, 0);
    }
    current_batch = 0;
    out_buf.reset();
    unmap(output_buffer, supported_features{
                             .opencl_buffers = supports_opencl(),
                             .dmabuffers = supports_dmabuf(),
                         });
    return get_shared_view_of_batch_buffer(output_buffer, 0);
  }


  //  Should only be called if passthrough is possible
  AxDataInterface assign_input_buffers_to_output_buffers(
      const AxDataInterface &input, const AxDataInterface &out)
  {
    auto output = out;
    if (std::holds_alternative<AxVideoInterface>(input)) {
      auto *data = std::get<AxVideoInterface>(input).data;
      if (std::holds_alternative<AxVideoInterface>(output)) {
        auto &out_video = std::get<AxVideoInterface>(output);
        out_video.data = data;
      } else if (std::holds_alternative<AxTensorsInterface>(output)) {
        auto &out_tensors = std::get<AxTensorsInterface>(output);
        out_tensors[0].data = data;
      }
      return output;
    }
    if (std::holds_alternative<AxVideoInterface>(output)) {
      auto &out_video = std::get<AxVideoInterface>(output);
      out_video.data = std::get<AxTensorsInterface>(input)[0].data;
    } else if (std::holds_alternative<AxTensorsInterface>(output)) {
      auto &out_tensors = std::get<AxTensorsInterface>(output);
      auto &in_tensors = std::get<AxTensorsInterface>(input);
      for (size_t i = 0; i < in_tensors.size(); ++i) {
        out_tensors[i].data = in_tensors[i].data;
      }
    }
    return output;
  }

  std::shared_ptr<Ax::BatchedBuffer> allocate_batched_buffer(const AxDataInterface &input)
  {
    if (out_buf) {
      return out_buf;
    }
    auto interface = input;
    if (auto *p = std::get_if<AxVideoInterface>(&interface)) {
      p->info.stride = p->info.width * AxVideoFormatNumChannels(p->info.format);
      p->strides = { size_t(p->info.stride) };
      p->vaapi = nullptr;
      p->offsets = {};
    }
    auto buffer = pool->new_batched_buffer(interface);
    map(buffer,
        supported_features{
            .opencl_buffers = supports_opencl(),
            .dmabuffers = supports_dmabuf(),
        },
        Ax::MAP_WRITE_ONLY);
    return buffer;
  }

  Ax::SharedBatchBufferView execute(const AxVideoInterface &video,
      Ax::SharedBatchBufferView input, unsigned int subframe_index,
      unsigned int number_of_subframes, Ax::MetaMap &meta_map) override
  {
    (void) video;
    if (!input) {
      if (out_buf) {
        //  We have an output buffer from a previous batched operation
        //  We need to unmap it.
        unmap(out_buf, supported_features{
                           .opencl_buffers = supports_opencl(),
                           .dmabuffers = supports_dmabuf(),
                       });
        //  A frame after the end of input starts a new batch: this one is
        //  unmapped, and a dma_buf's views are null once it is.
        out_buf.reset();
        current_batch = 0;
      }
      return input;
    }

    auto out = plugin.set_output_interface(*input);
    if (number_of_subframes == 0) {
      if (plugin.has_set_output_interface_from_meta()) {
        out = plugin.set_output_interface_from_meta(
            *input, subframe_index, number_of_subframes, meta_map);
      }
      ax_utils::remove_cropinfo(out);
      auto output_buffer = out_buf ? out_buf : allocate_batched_buffer(out);
      auto output = get_shared_view_of_batch_buffer(output_buffer, current_batch);
      return batch_output(output.underlying());
    }
    if (plugin.has_set_output_interface_from_meta()) {
      out = plugin.set_output_interface_from_meta(
          *input, subframe_index, number_of_subframes, meta_map);
      if (std::holds_alternative<AxVideoInterface>(out)) {
        auto &out_video = std::get<AxVideoInterface>(out);
        if (downstream_supports_cropmeta && out_video.info.cropped) {
          auto in = input.underlying();
          in->set_iface(out);
          //  We either always add crop metadata or we don't
          //  In which case we do not need to worry about double buffering
          return input;
        }
      }
      ax_utils::remove_cropinfo(out);
    }

    if (batch == 1 && plugin.can_passthrough(*input, out)) {
      //  If we get here we can passthrough the input to the output with just moidified caps
      out = assign_input_buffers_to_output_buffers(*input, out);
      auto in = input.underlying();
      in->set_iface(out);
      auto output = input;
      return output;
    }

    //  Here we check if output comes from meta and if so get the output
    //  interface Otherwise it comes from set_output_interface
    if (std::holds_alternative<AxVideoInterface>(out)) {
      auto &out_video = std::get<AxVideoInterface>(out);
      if (downstream_supports_cropmeta && out_video.info.cropped) {
        auto in = input.underlying();
        in->set_iface(out);
        //  We either always add crop metadata or we don't
        //  In which case we do not need to worry about double buffering
        return input;
      }
      //  Remove cropping metadata if we need to physically crop here.
      ax_utils::remove_cropinfo(out);
    }
    //  Here we might need to create a new output buffer, if so we either need
    //  to create one from the pool or an OpenCL buffer if the plugin supports OpenCL
    auto input_base = input.underlying();
    map(input_base, get_supported_features(*this), Ax::MAP_READ_ONLY);
    auto output_buffer = allocate_batched_buffer(out);
    auto output = get_shared_view_of_batch_buffer(output_buffer, current_batch);
    plugin.transform(*input, *output, subframe_index, number_of_subframes, meta_map);
    return batch_output(std::move(output_buffer));
  }

  AxDataInterface allocate_output(const AxDataInterface &input) override
  {
    auto output = plugin.set_output_interface(input);
    if (batch != 1) {
      if (!std::holds_alternative<AxTensorsInterface>(output)) {
        throw std::runtime_error("Batched output must be tensor");
      }
      auto &tensors = std::get<AxTensorsInterface>(output);
      tensors[0].sizes[0] = batch;
    }
    return output;
  }

  void set_allocator(int batch_size, Ax::DataInterfaceAllocator &alloc) override
  {
    allocator = &alloc;
    batch = batch_size;
    pool = std::make_unique<Ax::BatchedBufferPool>(batch_size, AxDataInterface{}, *allocator);
  }

  bool supports_opencl() const
  {
    return plugin.query_supports(PluginFeature::opencl_buffers);
  }

  bool supports_dmabuf() const
  {
    return plugin.query_supports(PluginFeature::dmabuf_buffers);
  }

  bool supports_crop() const override
  {
    return plugin.query_supports(PluginFeature::crop_meta);
  }

  void downstream_supports_crop(bool supports) override
  {
    downstream_supports_cropmeta = supports;
  }

  virtual void downstream_supports_opencl(bool supports) override
  {
    plugin.set_dynamic_properties(
        { { "downstream_supports_opencl", supports ? "1" : "0" } });
  }

  bool passes_dmabuf_through() const override
  {
    return plugin.query_supports(PluginFeature::dmabuf_passthrough);
  }

  void downstream_supports_dmabuf(bool supports) override
  {
    plugin.set_dynamic_properties(
        { { "downstream_supports_dmabuf", supports ? "1" : "0" } });
  }

  bool consumes_frames() const override
  {
    return false;
  }

  private:
  Ax::Transform &plugin;
  Ax::DataInterfaceAllocator *allocator;
  std::unique_ptr<Ax::BatchedBufferPool> pool;
  bool downstream_supports_cropmeta = false;
  bool downstream_supports_opencl_buffers = false;
  std::shared_ptr<Ax::BatchedBuffer> out_buf;
  int batch = 1;
  int current_batch = 0;
};


class InPlaceOp : public Ax::Operator
{
  public:
  InPlaceOp(Ax::Logger &logger, std::unique_ptr<Ax::Plugin> pplugin_)
      : Operator(logger, std::move(pplugin_)),
        plugin(static_cast<Ax::InPlace &>(*pplugin))
  {
  }

  Ax::SharedBatchBufferView execute(const AxVideoInterface &video,
      Ax::SharedBatchBufferView input, unsigned int subframe_index,
      unsigned int number_of_subframes, Ax::MetaMap &meta_map) override
  {
    (void) video; // not used
    if (!input || number_of_subframes == 0) {
      return input;
    }
    auto input_base = input.underlying();
    if (plugin.mode() != "meta") {
      map(input_base, get_supported_features(*this), Ax::MAP_READ_WRITE);
    }
    plugin.inplace(*input, subframe_index, number_of_subframes, meta_map);
    unmap(input_base, supported_features{
                          .opencl_buffers = supports_opencl(),
                          .dmabuffers = supports_dmabuf(),
                      });
    return input;
  }


  AxDataInterface allocate_output(const AxDataInterface &input) override
  {
    return input;
  }

  void set_allocator(int /*batch_size*/, Ax::DataInterfaceAllocator &) override
  {
  }

  bool supports_crop() const override
  {
    return false;
  }

  void downstream_supports_crop(bool) override
  {
  }

  void downstream_supports_opencl(bool) override
  {
  }

  bool consumes_frames() const override
  {
    return false;
  }

  bool supports_opencl() const
  {
    return false;
  }

  bool supports_dmabuf() const
  {
    return false;
  }

  bool passes_dmabuf_through() const override
  {
    return false;
  }

  void downstream_supports_dmabuf(bool) override
  {
  }
  Ax::InPlace &plugin;
};

class DecodeOp : public Ax::Operator
{
  public:
  DecodeOp(Ax::Logger &logger, std::unique_ptr<Ax::Plugin> &&pplugin_,
      Ax::DataInterfaceAllocator &alloc)
      : Operator(logger, std::move(pplugin_)),
        plugin(static_cast<Ax::Decode &>(*pplugin)),
        allocator(alloc),
        pool{ std::make_unique<Ax::BatchedBufferPool>(1, AxDataInterface{}, allocator) }
  {
  }

  Ax::SharedBatchBufferView execute(const AxVideoInterface &video,
      Ax::SharedBatchBufferView input, unsigned int subframe_index,
      unsigned int number_of_subframes, Ax::MetaMap &meta_map) override
  {
    if (!input || number_of_subframes == 0) {
      return input;
    }
    auto input_base = input.underlying();
    map(input_base, get_supported_features(*this), Ax::MAP_READ_ONLY);
    auto &tensor = std::get<AxTensorsInterface>(*input);
    auto out = pool->new_batched_buffer(video);
    if (number_of_subframes != 0) {
      plugin.decode_to_meta(tensor, subframe_index, number_of_subframes, meta_map, video);
    }
    return number_of_subframes == 0 || number_of_subframes == subframe_index + 1 ?
               get_shared_view_of_batch_buffer(out, 0) :
               Ax::SharedBatchBufferView{};
  }

  AxDataInterface allocate_output(const AxDataInterface &input) override
  {
    return {};
  }

  void set_allocator(int /*batch_size*/, Ax::DataInterfaceAllocator &) override
  {
  }

  bool supports_crop() const override
  {
    return false;
  }

  void downstream_supports_crop(bool) override
  {
  }

  void downstream_supports_opencl(bool) override
  {
  }

  bool consumes_frames() const override
  {
    return true;
  }

  bool supports_opencl() const
  {
    return false;
  }

  bool supports_dmabuf() const
  {
    return false;
  }

  bool passes_dmabuf_through() const override
  {
    return false;
  }

  void downstream_supports_dmabuf(bool) override
  {
  }

  private:
  Ax::Decode &plugin;
  Ax::DataInterfaceAllocator &allocator;
  std::unique_ptr<Ax::BatchedBufferPool> pool;
};

static AxDataInterface
strip_pointers(AxDataInterface in)
{
  // return a copy of the output interface without the ->data pointers, as
  // this represents the output 'shape', not the actual data interface
  if (auto *video = std::get_if<AxVideoInterface>(&in)) {
    video->data = nullptr;
  } else if (auto *tensors = std::get_if<AxTensorsInterface>(&in)) {
    for (auto &tensor : *tensors) {
      tensor.data = nullptr;
    }
  }
  return in;
}

using time_point = Ax::time_point;

auto
as_duration(time_point start, time_point end)
{
  return std::chrono::duration_cast<std::chrono::microseconds>(end - start);
}

auto
as_duration_ns(time_point start, time_point end)
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start);
}

auto
duration_since(time_point start)
{
  return as_duration(start, std::chrono::high_resolution_clock::now());
}

auto
duration_since_ns(time_point start)
{
  return as_duration_ns(start, std::chrono::high_resolution_clock::now());
}


void
Ax::OperatorList::operator_thread(
    int which, std::function<void(std::unique_ptr<Ax::Frame>)> release_frame)
{
  auto &input_queue = links[which];
  auto &output_queue = links[which + 1];
  auto &op = *operators[which];
  // [tracy] EVERY pre- and post-processing operator runs on its own thread here,
  // queue-linked. Naming the thread "[pre] <operator>" makes each row
  // self-identifying AND groups the two halves of the pipeline visually, so the
  // zones below need no dynamic names. Tracy COPIES the thread name
  // (tracy_malloc+memcpy in TracySystem.cpp), so a temporary std::string is safe --
  // unlike zone names, which are kept by pointer. The order keeps the pre stages
  // above the runtime rows and the post stages below, each in pipeline position.
  AX_TRACY_THREAD_NAME(Ax::tracy_thread_label(phase_, op.name()).c_str(),
      Ax::tracy_thread_order(phase_, which));
  auto previous_frame = std::unique_ptr<Ax::Frame>{};
  while (true) {
    // [tracy] Blocking wait for upstream work. A LONG zone here means this stage
    // is starved (the pipeline is not keeping it fed); a short one means it is the
    // bottleneck. This is the primary overlap signal for the vision path.
    auto frame = [&] {
      AX_ZONE(WAIT, "[gst] wait_one");
      return input_queue.wait_one();
    }();
    if (!frame) {
      return;
    }
    auto now = std::chrono::high_resolution_clock::now();
    frame->latency_start = now;
    static Ax::MetaMap dummy_meta_map{};
    auto &meta_map = frame->meta_map ? *frame->meta_map : dummy_meta_map;
    if (frame->end_of_input) {
      //  Here we just flush any pending frames and then send on the
      //  EOS/Gap frame
      // [tracy] Instrumented separately from the steady-state branch below: this is
      // the path a pipeline hangs on at shutdown, where the two pushes below can
      // block on a full depth-1 queue. Without a zone here the operator row simply
      // stops, hiding the one stall that is hardest to diagnose.
      AX_ZONE(PIPELINE, "[gst] flush (end of input)");
      auto out = op.execute({}, {}, 0, 1, meta_map);
      log_throughput(op.name(), now, frame->latency_start);
      if (out) {
        previous_frame->op_input = std::move(out);
        output_queue.push({ std::move(previous_frame) });
      }
      frame->op_input = {};
      output_queue.push(std::move(frame));
    } else {
      const auto &video = frame->video;
      auto subframe_index = frame->subframe_index;
      auto number_of_subframes = frame->number_of_subframes;
      // [tracy] The actual CPU/GPU work of this operator: resize, colour
      // convert, NMS, decode, whichever op this thread owns. The thread name
      // says which.
      auto out = [&] {
        AX_ZONE(PIPELINE, "[gst] execute");
        // [tracy] Stamp the frame id so ONE frame can be followed across every
        // operator row and matched against the "pipeline frame" mark at the
        // end. It is the caller-assigned id from CompletedFrame, counted per
        // stream, so the stream goes in the high 32 bits (AX_TRACY_FRAME_VALUE)
        // and frame 42 of two streams differ; stream 0's value is the id
        // itself, which matches the application's own logs.
        AX_ZONE_VALUE(AX_TRACY_FRAME_VALUE(frame->stream_id, frame->frame_id));
        // [tracy] ...and hand it to the operator zone opened below this one.
        AX_TRACY_FRAME_SCOPE(AX_TRACY_FRAME_VALUE(frame->stream_id, frame->frame_id));
        return op.execute(video, std::move(frame->op_input), subframe_index,
            number_of_subframes, meta_map);
      }();
      log_throughput(op.name(), now, frame->latency_start);
      if (out) {
        if (op.consumes_frames()) {
          //  After the decoder we can reset subframes
          frame->subframe_index = 0;
          frame->number_of_subframes = 1;
        }
        if (previous_frame) {
          std::swap(frame, previous_frame);
        }
        frame->op_input = std::move(out);
        // [tracy] BACKPRESSURE. The inter-stage queues are depth 1
        // (queues.emplace_back(1) above) and BlockingQueue::push waits on
        // full_condition until the downstream stage consumes
        // (AxStreamerUtils.hpp:648). A long zone here means this stage is being
        // held back by the one after it, which is why pre-processing cannot
        // run ahead through the whole input. That blocking time is neither
        // wait_one nor execute, so only this zone shows it.
        {
          AX_ZONE(WAIT, "[gst] push");
          AX_ZONE_VALUE(AX_TRACY_FRAME_VALUE(frame->stream_id, frame->frame_id));
          output_queue.push({ std::move(frame) });
        }
      } else if (op.consumes_frames()) {
        release_frame(std::move(frame));
      } else {
        previous_frame = std::move(frame);
      }
    }
  }
}

OperatorList::OperatorList(Logger &logger, LatencyCallback log_latency,
    Ax::DataInterfaceAllocator &default_alloc, Ax::DataInterfaceAllocator &null_alloc,
    std::vector<std::unique_ptr<Ax::Plugin>> &&plugins, const char *phase)
    : logger(logger),
      log_latency(log_latency),
      default_alloc(default_alloc),
      null_alloc(null_alloc),
      phase_(phase)
{
  for (auto &plugin : plugins) {
    if (dynamic_cast<Ax::Transform *>(plugin.get())) {
      operators.push_back(
          std::make_unique<TransformOp>(logger, std::move(plugin), default_alloc));
    } else if (dynamic_cast<Ax::InPlace *>(plugin.get())) {
      operators.push_back(std::make_unique<InPlaceOp>(logger, std::move(plugin)));
    } else if (dynamic_cast<Ax::Decode *>(plugin.get())) {
      operators.push_back(std::make_unique<DecodeOp>(logger, std::move(plugin), null_alloc));
    } else {
      throw std::runtime_error("Unknown plugin type - must be Transform, InPlace, or Decode");
    }
  }

  auto first = operators.rbegin();
  auto last = operators.rend();
  if (first != last) {
    bool supports_crop = false;
    bool supports_opencl = false;
    for (; first != last; ++first) {
      (*first)->downstream_supports_crop(supports_crop);
      (*first)->downstream_supports_opencl(supports_opencl);
      supports_crop = (*first)->supports_crop();
      supports_opencl = (*first)->supports_opencl();
    }
  }
}

AxDataInterface
Ax::OperatorList::compile(const AxDataInterface &input, int batch_size,
    std::function<void(std::unique_ptr<Ax::Frame>)> release_frame)
{
  auto size = operators.size();
  std::deque<BlockingQueue<std::unique_ptr<Ax::Frame>>> queues;
  queues.emplace_back(batch_size);
  for (int i = 0; i != size; ++i) {
    queues.emplace_back(1);
  }
  links = std::move(queues);
  AxDataInterface in = input;
  for (int i = 0; i != operators.size(); ++i) {
    auto out = operators[i]->allocate_output(in);
    threads.emplace_back(std::jthread(&OperatorList::operator_thread, this, i, release_frame));
    in = out;
  }
  return strip_pointers(in);
}

void
Ax::OperatorList::log_throughput(
    const std::string &op, time_point throughput_start, time_point latency_start)
{
  log_latency(op, duration_since_ns(throughput_start).count(),
      duration_since_ns(latency_start).count());
}

AxInferenceNet::AxInferenceNet(Ax::LoadedInferenceNetProperties &&properties,
    AxAllocationContext *context, Ax::Logger &logger, InferenceDoneCallback done_callback,
    LatencyCallback latency_callback, InferenceFactory make_inference)
    : properties(properties),
      context_(context ? ax_utils::clone_context(context) : AxAllocationContextHandle()),
      logger(logger),
      allocator(context_ ? create_opencl_allocator(context_.get(), logger) :
                           create_heap_allocator()),
      null_allocator(std::make_unique<NullDataInterfaceAllocator>()),
      done_callback(done_callback),
      latency_callback(latency_callback),
      pre_ops(logger, latency_callback, *allocator, *null_allocator,
          std::move(properties.preproc), "pre"),
      inference(make_inference(
          [this](uint64_t idx, bool ok) { inference_low_latency_ready(idx, ok); })),
      post_ops(logger, latency_callback, *allocator, *null_allocator,
          std::move(properties.postproc), "post")
{
  logger(AX_INFO) << "InferenceNet created, low_latency=" << inference->is_low_latency()
                  << std::endl;
}

void
AxInferenceNet::update_frame_latency(Ax::Frame &frame, const char *label)
{
  if (!frame.end_of_input) {
    auto now = std::chrono::high_resolution_clock::now();
    auto start = std::exchange(frame.latency_start, now);
    log_latency(label, start);
  }
}

bool
AxInferenceNet::unbatch(std::queue<std::unique_ptr<Frame>> &pending_frames,
    std::shared_ptr<Ax::BatchedBuffer> out, int batch_size, int current_batch,
    const Ax::ManagedDataInterface &output)
{
  auto eos = false;
  //  If we are here and have not collected a full batch we are at end of
  //  stream and need to forward whatever frames we have (and no more)
  out->map(Ax::MAP_READ_ONLY);
  auto num_frames = current_batch != 0 ? current_batch : batch_size;
  for (int n = 0; n != num_frames && !eos;) {
    auto out_frame = Ax::pop_queue(pending_frames);
    out_frame->op_input = get_shared_view_of_batch_buffer(out, n++);
    eos = out_frame->end_of_input;
    update_frame_latency(*out_frame, "Inference latency");
    if (out_frame->buffer_handle || eos) {
      //  Do not forward manufactured frames
      post_ops.input_queue().push(std::move(out_frame));
    }
  }
  return eos;
}

struct params {
  std::shared_ptr<Ax::BatchedBuffer> input;
  std::shared_ptr<Ax::BatchedBuffer> output;
};

// This delivers frames from the queue whilst we are not at EOS
//  Once at EOS it will deliver enough frames to flush any pending buffers out
//  of the end Of the queue. It will then block until the queue terminates.
//
std::unique_ptr<Ax::Frame>
AxInferenceNet::next_frame(bool at_eos, const Ax::SharedBatchBufferView &last_good_input)
{
  std::unique_ptr<Ax::Frame> fr;
  if (at_eos && num_to_flush != 0) {
    --num_to_flush;
    fr = new_frame();
    fr->op_input = last_good_input;
    fr->end_of_input = num_to_flush == 0;
    fr->frame_id = -2;
    fr->timestamp = std::chrono::high_resolution_clock::now();
    fr->latency_start = std::chrono::high_resolution_clock::now();
  } else {
    //  We are not at EOS so we can just get the next frame
    // [tracy] The inference thread's ONLY blocking point while filling a batch.
    // A long zone here means the device is starved because pre-processing has
    // not produced batch_size frames yet.
    AX_ZONE(WAIT, "[gst][pre] batch assemble (wait for frame)");
    fr = pre_ops.output_queue().wait_one();
    // [tracy] The frame this wait was for, known only once it arrives. It joins a
    // long wait to that frame's pre-processing zones, which carry the same id, and
    // the batch_size waits before a dispatch list the frames of that batch.
    if (fr) {
      AX_ZONE_VALUE(AX_TRACY_FRAME_VALUE(fr->stream_id, fr->frame_id));
    }
  }
  if (fr) {
    fr->global_frame_idx = global_frame_idx++;
    fr->inference_ready = false;
  }
  return fr;
}

void
AxInferenceNet::log_latency(
    const std::string &op, std::chrono::high_resolution_clock::time_point start)
{
  auto now = std::chrono::high_resolution_clock::now();
  auto latency = as_duration_ns(start, now);
  latency_callback(op, latency.count(), latency.count());
}

static void
bump_inferences_count(Frame &frame)
{
  if (frame.meta_map != nullptr) {
    auto it = frame.meta_map->find("stream_id");
    if (it != frame.meta_map->end() && it->second) {
      auto *stream_id_meta = dynamic_cast<AxMetaStreamId *>(it->second.get());
      stream_id_meta->inference_count++;
    }
  }
}

void
AxInferenceNet::inference_thread(const int batch_size)
{
  // [tracy] The dispatch row sits first in the runtime band, above the instances.
  AX_TRACY_THREAD_NAME("[gst] inference dispatch", AX_TRACY_THREAD_ORDER_RUNTIME);
  std::queue<std::unique_ptr<Frame>> pending_frames;
  std::queue<params> pending_params;

  auto num_to_drop = output_drop(properties);
  auto pre_fill = pipeline_pre_fill(properties);
  bool at_eos = false;
  auto this_batched_input = inf_input_pool->new_batched_buffer();
  auto last_good_input = get_shared_view_of_batch_buffer(this_batched_input, 0);
  int current_batch = 0;
  // [tracy] Frame id of the first frame of the batch being filled, for the
  // dispatch zone.
  [[maybe_unused]] uint64_t batch_first_frame_id = 0;

  auto features_supported = supported_features{
    .opencl_buffers = false,
    .dmabuffers = true,
  };
  while (true) {
    auto current = std::chrono::high_resolution_clock::now();
    auto frame = next_frame(at_eos, last_good_input);
    if (!frame) {
      return;
    }
    if (frame->end_of_input) {
      if (!at_eos) {
        at_eos = true;
        //  We need to send enough frames so that all frames currently in the inference
        //  pipeline are flushed out + enough to fill the current batch
        num_to_flush = 1 + batch_size * (output_drop(properties) + pipeline_pre_fill(properties))
                       + (batch_size - current_batch);
        log_latency("inference", current);
        continue;
      }
      post_ops.input_queue().push(std::move(frame));
      log_latency("inference", current);
      continue;
    }
    if (current_batch == 0) {
      //  We use the input from the first frane of the batch
      last_good_input = frame->op_input;
      batch_first_frame_id = AX_TRACY_FRAME_VALUE(frame->stream_id, frame->frame_id);
    }
    auto batched_input = last_good_input.underlying();
    bump_inferences_count(*frame);
    pending_frames.push(std::move(frame));
    if (++current_batch != batched_input->batch_size()) {
      log_latency("inference", current);
      continue;
    }
    current_batch = 0;
    auto batched_output = inf_output_pool->new_batched_buffer();
    const auto &input = batched_input->get_batched();
    const auto &output = batched_output->get_batched();
    {
      // [tracy] Buffer mapping, not a DMA but not free either: on the OpenCL
      // and dmabuf paths this is where host/device visibility is synchronised.
      // Counted before the kernel because that is when it happens.
      AX_ZONE(PIPELINE, "[gst][pre] map batched buffers");
      map(batched_input, features_supported, Ax::MAP_READ_ONLY);
      map(batched_output, features_supported, Ax::MAP_WRITE_ONLY);
    }
    pending_params.push({ batched_input, batched_output });
    const auto gidx = uint64_t{ global_frame_idx++ }; // unused in high-latency mode
    {
      // [tracy] The BATCH identity for the device segment. One dispatch serves
      // batch_size frames, so no single frame id describes it: the value is the
      // id of the batch's first frame, which tells one batch from the others.
      // The batch_size "batch assemble" zones before it carry the rest.
      AX_ZONE(DISPATCH, "[gst] inference dispatch (one batch)");
      AX_ZONE_VALUE(batch_first_frame_id);
      inference->dispatch(
          { input.buffers(), input.fds(), output.buffers(), output.fds(), gidx });
    }
    if (pre_fill) {
      --pre_fill;
      log_latency("inference", current);
      continue;
    }

    auto [op_input, inf_output] = Ax::pop_queue(pending_params);
    if (num_to_drop) {
      --num_to_drop;
      // [tracy] Start-up only: these batches are collected and thrown away to
      // line the host up with the runtime's double-buffered output lag. Same
      // zones as the steady-state path below, so they are comparable.
      {
        AX_ZONE(WAIT, "[gst][post] collect (wait for device)");
        inference->collect();
      }
      {
        AX_ZONE(PIPELINE, "[gst][post] unmap output");
        unmap(inf_output, features_supported);
      }
      log_latency("inference", current);
      continue;
    }
    {
      // [tracy] Waiting for the device to hand back a finished batch. Because of the
      // run-ahead this is the batch dispatched pre_fill+1 iterations ago, NOT the one
      // just submitted, so a short zone here does not mean the device was fast.
      AX_ZONE(WAIT, "[gst][post] collect (wait for device)");
      inference->collect();
    }
    {
      // [tracy] Sits exactly in the gap between the kernel finishing and
      // post-processing starting.
      AX_ZONE(PIPELINE, "[gst][post] unmap output");
      unmap(inf_output, features_supported);
    }
    log_latency("inference", current);
    //  This can potentially block, so we do not want to include it in the latency
    // [tracy] One batch -> batch_size frames, each pushed into post_ops. The comment
    // above is the reason to watch it: the push CAN block, so this zone covers both the
    // unpacking and any backpressure from the first post-processing stage.
    auto eos = [&] {
      AX_ZONE(PIPELINE, "[gst][post] unbatch (batch -> frames)");
      return unbatch(pending_frames, inf_output, batch_size, current_batch,
          inf_output->get_batched());
    }();
    if (eos) {
      Ax::clear_queue(pending_frames);
      Ax::clear_queue(pending_params);
      break;
    }
  }
}

void
AxInferenceNet::inference_thread_low_latency()
{
  // [tracy] The dispatch row sits first in the runtime band, above the instances.
  AX_TRACY_THREAD_NAME("[gst] inference dispatch", AX_TRACY_THREAD_ORDER_RUNTIME);

  auto in_features_supported = supported_features{
    .opencl_buffers = false,
    .dmabuffers = true,
  };
  auto out_features_supported = supported_features{
    .opencl_buffers = false,
    .dmabuffers = true,
  };
  // This is an optimised version of the inference thread where we know that
  // double buffering is disabled. This allows us to avoid some of the
  // overhead of the normal inference thread
  //
  // In this mode the approach is a bit different.  We will not do any prefill
  // and instead of checking for output being ready in this thread we will
  // receive the inference ready callback and stick it in the inf out queue
  //
  // Frames are gathered until a batch is full and the batch is dispatched as
  // one inference. Its frames share one global_frame_idx, so its single
  // completion callback readies all of them.
  const auto batch_size = size_t(inference->batch_size());
  std::vector<std::unique_ptr<Frame>> batch;
  auto dispatch_batch = [&]() {
    const auto idx = global_frame_idx++;
    const auto inference_start = std::chrono::high_resolution_clock::now();
    //  Preprocessing writes every frame of a batch into the first frame's buffer
    auto batched_input = batch.front()->op_input.underlying();
    auto batched_output = inf_output_pool->new_batched_buffer();
    const auto &input = batched_input->get_batched();
    const auto &output = batched_output->get_batched();
    map(batched_input, in_features_supported, Ax::MAP_READ_ONLY);
    map(batched_output, out_features_supported, Ax::MAP_WRITE_ONLY);
    {
      std::unique_lock lock(reorder_mutex);
      for (size_t slot = 0; slot != batch.size(); ++slot) {
        auto &frame = batch[slot];
        frame->global_frame_idx = idx;
        frame->batch_slot = int(slot);
        frame->inference_ready = false;
        frame->inference_start = inference_start;
        frame->inf_batched_input = batched_input;
        frame->inf_batched_output = batched_output;
        reorder_queue.push_back(std::move(frame));
      }
    }
    batch.clear();
    inference->dispatch(
        { input.buffers(), input.fds(), output.buffers(), output.fds(), idx });
  };
  while (true) {
    auto frame = pre_ops.output_queue().wait_one();
    if (!frame) {
      return;
    }
    if (frame->end_of_input) {
      if (!batch.empty()) {
        //  A partial batch at end of input: the unused slots hold stale data
        //  and have no frame, so their results are never forwarded.
        dispatch_batch();
      }
      frame->global_frame_idx = global_frame_idx++;
      frame->inference_ready = false;
      // Wait for all previously-dispatched frames to complete and be
      // forwarded before propagating end-of-input, otherwise this marker can
      // reach post_ops ahead of frames still completing asynchronously (e.g.
      // async_mode's dispatch() returns before the hardware result is back),
      // starving post_ops of the final frame(s) of real data.
      drain_reorder_queue();
      auto moved_frame = frame.get();
      post_ops.input_queue().push(std::move(frame));
      log_latency("inference", moved_frame->timestamp);
      break;
    }
    batch.push_back(std::move(frame));
    if (batch.size() == batch_size) {
      dispatch_batch();
    }
  }
}

void
AxInferenceNet::inference_low_latency_ready(uint64_t idx, bool ok)
{
  // Held for the whole call: see forward_mutex's declaration for why this is
  // required (concurrent completion callbacks would otherwise race to push
  // to post_ops.input_queue() in the wrong relative order).
  std::unique_lock forward_lock(forward_mutex);

  // This is called whenever a frame's inference is done, but it is called from
  // any thread and we do not know the order that frames will arrive. So we need
  // to queue up out of order frames. (strictly speaking we could actually
  // continue with post ops out of order, but this might confuse some downstream
  // operators that expect frames to be in order) So we use a priority queue.
  // The queue is implicitly ordered by the global_frame_idx so the front item
  // in the queue is the one with the lowest idx. If it is ready we can emit it.
  // e.g. in our reorder_queue we might have:
  //     frame 0 not ready
  //     frame 1 ready
  //     frame 2 not ready
  //     frame 3 not ready
  // then if frame 3 ready arrives we do nothing
  // then if frame 0 ready arrives we emit 0 and 1

  std::vector<std::unique_ptr<Ax::Frame>> inferenced;
  {
    std::unique_lock lock(reorder_mutex);
    // First mark the now ready frames (every frame of the batch) as ready.
    auto found = false;
    for (auto &frame : reorder_queue) {
      if (frame->global_frame_idx == idx) {
        frame->inference_ready = true;
        frame->inference_failed = !ok;
        found = true;
      }
    }
    if (!found) {
      logger(AX_ERROR) << "New ready frame not found in reorder_queue list, idx: " << idx
                       << std::endl;
      assert(0);
      return;
    }
    // Then check repeatedly if the lowest id is ready
    while (!reorder_queue.empty() && reorder_queue.front()->inference_ready) {
      //  We have a frame that is ready, so we can process it
      auto frame = Ax::pop_queue(reorder_queue);
      // q insertion can potentially block, so we do not want to include it in
      // the latency log_latency("inference", current);
      frame->op_input = get_shared_view_of_batch_buffer(
          frame->inf_batched_output, frame->batch_slot);

      update_frame_latency(*frame, "Inference latency");
      inferenced.push_back(std::move(frame));
    }
    pending_forward_count += inferenced.size();
  }
  for (auto &f : inferenced) {
    bump_inferences_count(*f);
    //  Map once per batch: map() rewrites the views an earlier frame of the
    //  batch may already be reading in post_ops.
    if (f->batch_slot == 0) {
      f->inf_batched_output->map(Ax::MAP_READ_ONLY);
    }
    if (f->inference_failed) {
      // The device/queue call for this frame failed: inf_batched_output was
      // never actually written by a successful inference, so its contents
      // are whatever the pool slot previously held, not a real result. Still
      // forward the frame (matching push_new_frame's documented contract
      // that every pushed frame is returned via done_callback), but with
      // inference_failed set so callers can detect and skip/flag it instead
      // of treating this as a normal result.
      logger(AX_WARN) << "Forwarding frame " << f->frame_id
                      << " with inference_failed=true; tensor data is not a valid "
                         "inference result"
                      << std::endl;
    }
    // note I don't call inference->collect here, because it is a no-op
    post_ops.input_queue().push(std::move(f));
  }
  // post_ops.input_queue().push() above can block (bounded queue), so we
  // must not hold reorder_mutex across the loop -- that would stall
  // inference_thread_low_latency()'s dispatch loop, which needs the same
  // mutex to add newly-dispatched frames to reorder_queue. Instead track
  // "popped but not yet forwarded" via pending_forward_count, guarded by
  // reorder_mutex, so drain_reorder_queue() can't observe "done" (reorder_queue
  // empty) until every frame removed from it above has actually reached
  // post_ops.
  {
    std::unique_lock lock(reorder_mutex);
    pending_forward_count -= inferenced.size();
  }
  reorder_cv.notify_all();
}

void
AxInferenceNet::drain_reorder_queue()
{
  // Every dispatched frame is guaranteed a matching completion callback, so
  // this always eventually unblocks. Used both before propagating
  // end-of-input and, in stop(), before post_ops is stopped, so any
  // in-flight frame has a chance to be forwarded rather than silently
  // dropped into a stopped queue.
  std::unique_lock lock(reorder_mutex);
  reorder_cv.wait(lock,
      [this] { return reorder_queue.empty() && pending_forward_count == 0; });
}


void
AxInferenceNet::finalize_thread()
{
  // [tracy] The end of the pipeline, so its row sits below the post stages.
  AX_TRACY_THREAD_NAME("[gst] collector", AX_TRACY_THREAD_ORDER_CLOSING);
  while (true) {
    // [tracy] The collector waiting for post-processing to finish a frame. This thread
    // also runs done_callback (application code), so a long zone here means the
    // pipeline is behind, while a long "deliver" means the APPLICATION is.
    auto frame = [&] {
      AX_ZONE(WAIT, "[gst][post] collector idle (wait for frame)");
      return post_ops.output_queue().wait_one();
    }();
    if (!frame) {
      return;
    }
    frame->subframe_index = 0;
    frame->number_of_subframes = 1;
    update_frame_latency(*frame, "Postprocessing latency");
    if (!frame->end_of_input) {
      log_latency("Total latency", frame->timestamp);
    }
    {
      // [tracy] THE TRUE END OF THE PIPELINE for one frame: this is the same point
      // the framework itself calls "Total latency". The zone covers the consumer's
      // callback, which is application code and may be expensive (drawing,
      // encoding), so it is worth seeing separately from our own stages.
      AX_ZONE(PIPELINE, "[gst] deliver (pipeline end)");
      AX_ZONE_VALUE(AX_TRACY_FRAME_VALUE(frame->stream_id, frame->frame_id));
      done_callback(*frame);
    }
    release_frame(std::move(frame));
  }
}

void
AxInferenceNet::stop()
{
  distributor_queue.stop();
  pre_ops.stop();
  // pre_ops is stopped so no more frames will be dispatched; wait for any
  // still-in-flight frame (e.g. an async_mode completion racing this abrupt
  // stop, rather than a graceful end_of_input) to be forwarded before
  // stopping post_ops, otherwise it would be silently dropped into an
  // already-stopped queue that nothing will ever drain.
  drain_reorder_queue();
  post_ops.stop();
  threads.clear();
  if (push_thread.joinable()) {
    push_thread.join();
  }
  inference.reset();
  // all threads are joined now, so no need to lock reorder queue or frame pool
  // but it is important to ensure they are empty before destruction
  reorder_queue.clear();
  frame_pool.clear();
}

std::unique_ptr<Ax::Frame>
AxInferenceNet::new_frame()
{
  {
    std::unique_lock<std::mutex> lock(frame_pool_mutex);
    if (!frame_pool.empty()) {
      auto frame = std::move(frame_pool.back());
      frame_pool.pop_back();
      return frame;
    }
  }
  return std::make_unique<Ax::Frame>();
}

void
AxInferenceNet::release_frame(std::unique_ptr<Ax::Frame> frame)
{
  frame->stream_id = 0;
  frame->frame_id = 0;
  frame->buffer_handle.reset();
  frame->video.data = nullptr;
  frame->meta_map = nullptr;
  frame->op_input.reset();
  frame->inf_batched_input.reset();
  frame->inf_batched_output.reset();
  frame->end_of_input = false;
  frame->inference_failed = false;
  std::unique_lock<std::mutex> lock(frame_pool_mutex);
  frame_pool.push_back(std::move(frame));
}

void
AxInferenceNet::init_frame(Ax::Frame &frame)
{
  AxDataInterface in{ frame.video };
  auto input = std::make_shared<Ax::BatchedBuffer>(1, in, *null_allocator);
  frame.op_input = get_shared_view_of_batch_buffer(input, 0);
}

static size_t
insert_single_tile_meta(MetaMap &axmetamap,
    const std::string &meta_to_distribute, const AxVideoInterface &video)
{

  auto box
      = box_xyxy{ .x1 = 0, .y1 = 0, .x2 = video.info.width - 1, .y2 = video.info.height - 1 };
  auto boxes = std::vector<box_xyxy>{ box };
  auto scores = std::vector<float>{ 1.0 };
  auto class_ids = std::vector<int>{ -1 };
  ax_utils::insert_meta<AxMetaObjDetectionTiles>(axmetamap, meta_to_distribute,
      "", 0, 1, std::move(boxes), std::move(scores), std::move(class_ids));
  return 1;
}

static AxMetaBase *
get_meta(const MetaMap &meta_map, const std::string &key)
{
  auto meta_itr = meta_map.find(key);
  return meta_itr == meta_map.end() ? nullptr : meta_itr->second.get();
}

static size_t
get_number_of_subframes(MetaMap &axmetamap,
    const std::string &meta_to_distribute, const AxVideoInterface &video)
{
  if (meta_to_distribute.empty()) {
    return 1;
  }
  if (auto *meta = get_meta(axmetamap, meta_to_distribute)) {
    return meta->get_number_of_subframes();
  }
  if (meta_to_distribute == "axelera-tiles-internal") {
    return insert_single_tile_meta(axmetamap, meta_to_distribute, video);
  }
  std::string valid_keys;
  for (const auto &pair : axmetamap) {
    if (!valid_keys.empty()) {
      valid_keys += ",";
    }
    valid_keys += pair.first;
  }
  throw std::runtime_error(std::string{ "axinferencenet" } + ": " + meta_to_distribute
                           + " not found in meta map. Valid keys = ["
                           + valid_keys + "], cannot distribute");
}

void
AxInferenceNet::distributor_thread()
{
  // [tracy] The entry of the pipeline, so its row sits at the top.
  AX_TRACY_THREAD_NAME("[gst] distributor", AX_TRACY_THREAD_ORDER_ORCHESTRATOR);
  while (true) {
    // [tracy] The distributor waiting for GStreamer to hand it a buffer. A long
    // zone here means the SOURCE is the limit (demux/decode upstream), not our
    // pipeline. It is the only zone that can distinguish those two cases.
    auto frame = [&] {
      AX_ZONE(WAIT, "[gst][pre] distributor idle (wait for buffer)");
      return distributor_queue.wait_one();
    }();
    if (!frame) {
      return;
    }
    if (frame->end_of_input) {
      pre_ops.input_queue().push(std::move(frame));
      continue;
    }
    auto buffer_handle = frame->buffer_handle;
    auto video = frame->video;
    auto *axmetamap = frame->meta_map;
    auto stream_id = frame->stream_id;
    auto frame_id = frame->frame_id;
    const auto num = get_number_of_subframes(*axmetamap, properties.meta, video);
    auto &preq = pre_ops.input_queue();
    //  It is one or more subframes
    {
      // [tracy] The distributor's OWN backpressure. Its "idle" zone covers only
      // waiting for a buffer, not waiting to hand one on, which on a device-limited
      // pipeline is where this thread spends its time.
      // Long here = the pipeline cannot accept frames as fast as the source produces
      // them, i.e. the source is NOT the limit. It is the upstream twin of "[gst] push".
      AX_ZONE(WAIT, "[gst][pre] distributor push (pipeline full)");
      AX_ZONE_VALUE(AX_TRACY_FRAME_VALUE(stream_id, frame_id));
      preq.push(std::move(frame));
    }
    for (int n = 1; n < num; ++n) {
      auto subframe = new_frame();
      subframe->buffer_handle = buffer_handle;
      subframe->video = video;
      subframe->meta_map = axmetamap;
      subframe->stream_id = stream_id;
      subframe->frame_id = frame_id;
      subframe->subframe_index = n;
      subframe->number_of_subframes = num;
      subframe->end_of_input = false;
      subframe->timestamp = std::chrono::high_resolution_clock::now();
      subframe->latency_start = subframe->timestamp;
      subframe->inference_start = subframe->timestamp;
      init_frame(*subframe);
      preq.push(std::move(subframe));
    }
  }
}

void
AxInferenceNet::push_new_frame(std::shared_ptr<void> &&buffer_handle,
    const AxVideoInterface &video, MetaMap &axmetamap, int stream_id)
{
  std::atomic<uint64_t> *counter = nullptr;
  {
    std::unique_lock<std::mutex> lock(streams_mutex);
    counter = &streams[stream_id].frame_id;
  }
  if (properties.margin) {
    axmetamap["axelera-margin"] = std::make_unique<AxMetaMargin>(properties.margin);
  }
  auto frame_id = counter->fetch_add(1, std::memory_order_relaxed);

  std::call_once(compile_once_flag, [this, video] { initialise_pipeline(video); });
  auto frame = new_frame();
  frame->buffer_handle = buffer_handle;
  frame->video = video;
  frame->meta_map = &axmetamap;
  frame->stream_id = stream_id;
  frame->frame_id = frame_id;
  if (properties.skip_stride > 1 && properties.skip_count > 0) {
    const auto reverse_index_in_slice
        = properties.skip_stride - (frame->frame_id % properties.skip_stride) - 1;
    frame->skip_inference = reverse_index_in_slice < properties.skip_count;
  }
  frame->end_of_input = false;
  frame->timestamp = std::chrono::high_resolution_clock::now();
  frame->latency_start = frame->timestamp;
  frame->inference_start = frame->timestamp;
  const auto num = get_number_of_subframes(axmetamap, properties.meta, video);
  frame->subframe_index = 0;
  frame->number_of_subframes = num;
  init_frame(*frame);
  distributor_queue.push(std::move(frame));
}

void
AxInferenceNet::cascade_frame(CompletedFrame &frame)
{
  if (frame.end_of_input) {
    end_of_input();
  } else {
    auto &video = frame.video;
    auto *meta_map = frame.meta_map;
    push_new_frame(std::move(frame.buffer_handle), video, *meta_map, frame.stream_id);
  }
}

void
AxInferenceNet::initialise_pipeline(const AxVideoInterface &video)
{
  ManagedDataInterfaces buffers;
  auto releaser = std::function<void(std::unique_ptr<Ax::Frame>)>(
      [this](std::unique_ptr<Ax::Frame> frame) {
        return release_frame(std::move(frame));
      });
  inf_input_allocator = properties.dmabuf_inputs ?
                            create_dma_buf_allocator() :
                            create_opencl_allocator(context_.get(), logger);
  const auto batch_size = inference->batch_size();
  pre_ops.set_last_allocator(batch_size, *inf_input_allocator, properties.dmabuf_inputs);
  auto inf_input_template = pre_ops.compile(video, 1, releaser);
  const auto exp_model_input
      = Ax::to_string(AxDataInterface(inference->input_shapes()));
  const auto got_model_input = Ax::to_string(inf_input_template);
  if (exp_model_input != got_model_input) {
    logger.throw_error(
        "AxInferenceNet: Model (" + properties.model + ") expects inputs=" + exp_model_input
        + " but got inputs=" + got_model_input + " from preprocessing ops");
  }
  auto inf_output_template = inference->output_shapes();
  post_ops.compile(Ax::batch_view(inf_output_template, 0), batch_size, releaser);

  inf_output_allocator = properties.dmabuf_outputs ?
                             create_dma_buf_allocator() :
                             create_opencl_allocator(context_.get(), logger);
  inf_input_pool = std::make_unique<BatchedBufferPool>(
      batch_size, inf_input_template, *inf_input_allocator);
  inf_output_pool = std::make_unique<BatchedBufferPool>(
      batch_size, inf_output_template, *inf_output_allocator);

  if (inference->is_low_latency()) {
    threads.emplace_back(&AxInferenceNet::inference_thread_low_latency, this);
  } else {
    threads.emplace_back(&AxInferenceNet::inference_thread, this, batch_size);
  }
  push_thread = std::jthread(&AxInferenceNet::finalize_thread, this);
  distributor = std::jthread(&AxInferenceNet::distributor_thread, this);
}

void
AxInferenceNet::end_of_input()
{
  auto frame = new_frame();
  frame->video = AxVideoInterface{};
  frame->meta_map = nullptr;
  frame->stream_id = 0;
  frame->frame_id = -2;
  frame->buffer_handle.reset();
  frame->op_input.reset();
  frame->end_of_input = true;
  frame->timestamp = std::chrono::high_resolution_clock::now();
  frame->latency_start = std::chrono::high_resolution_clock::now();
  distributor_queue.push(std::move(frame));
}

bool
AxInferenceNet::supports_opencl_buffers(const AxVideoInterface &video)
{
  return pre_ops.supports_opencl_buffers();
}

bool
AxInferenceNet::supports_dmabuf()
{
  return pre_ops.supports_dmabuf();
}

int
AxInferenceNet::frames_required_for_inference() const
{
  return inference->batch_size();
}

void
default_latency_callback(const std::string &, uint64_t, uint64_t)
{
}

} // namespace Ax

std::unique_ptr<Ax::InferenceNet>
Ax::create_inference_net(const InferenceNetProperties &properties,
    Ax::Logger &logger, InferenceDoneCallback done_callback)
{
  return create_inference_net(properties, logger, done_callback, {}, nullptr);
}

std::unique_ptr<Ax::InferenceNet>
Ax::create_inference_net(const InferenceNetProperties &properties, Ax::Logger &logger,
    InferenceDoneCallback done_callback, LatencyCallback latency_callback)
{
  return create_inference_net(properties, logger, done_callback, latency_callback, nullptr);
}

std::unique_ptr<Ax::InferenceNet>
Ax::create_inference_net(const InferenceNetProperties &properties,
    Ax::Logger &logger, InferenceDoneCallback done_callback,
    LatencyCallback latency_callback, AxAllocationContext *context)
{
  auto loaded = load_inferencenet_plugins(properties, logger, context);
  return create_inference_net(
      std::move(loaded), logger, done_callback, latency_callback, context);
}
std::unique_ptr<Ax::InferenceNet>
Ax::create_inference_net(LoadedInferenceNetProperties &&properties,
    Ax::Logger &logger, InferenceDoneCallback done_callback,
    LatencyCallback latency_callback, AxAllocationContext *context)
{
  InferenceProperties props = properties;
  auto make_inference = [&logger, props](InferenceReadyCallback callback) {
    return create_inference(logger, props, std::move(callback));
  };
  return create_inference_net(std::move(properties), logger, done_callback,
      latency_callback, context, make_inference);
}

std::unique_ptr<Ax::InferenceNet>
Ax::create_inference_net(LoadedInferenceNetProperties &&properties, Ax::Logger &logger,
    InferenceDoneCallback done_callback, LatencyCallback latency_callback,
    AxAllocationContext *context, InferenceFactory make_inference)
{
  auto lcb = latency_callback ? latency_callback : default_latency_callback;
  return std::make_unique<AxInferenceNet>(std::move(properties), context,
      logger, done_callback, lcb, make_inference);
}

static bool
as_bool(const std::string &s)
{
  return s == "1" || s == "true" || s == "True";
}

Ax::InferenceNetProperties
Ax::read_inferencenet_properties(std::istream &s, Ax::Logger &logger)
{
  InferenceNetProperties props;
  std::string line;
  while (std::getline(s, line)) {
    if (line.empty()) {
      continue;
    }
    auto pos = line.find('=');
    if (pos == std::string::npos) {
      logger(AX_WARN) << "Invalid line in InferenceNetProperties: " << line << std::endl;
      continue;
    }

    const auto key = std::string{ line.substr(0, pos) };
    const auto value = std::string{ line.substr(pos + 1) };
    try {
      if (key == "model") {
        props.model = value;
      } else if (key == "double_buffer") {
        props.double_buffer = as_bool(value);
      } else if (key == "max_inflight") {
        props.max_inflight = std::stoi(value);
      } else if (key == "max_pending") {
        props.max_pending = std::stoi(value);
      } else if (key == "dmabuf_inputs") {
        props.dmabuf_inputs = as_bool(value);
      } else if (key == "dmabuf_outputs") {
        props.dmabuf_outputs = as_bool(value);
      } else if (key == "num_children") {
        props.num_children = std::stoi(value);
      } else if (key == "margin") {
        const auto margin = std::stof(value);
        if (!(margin >= 0.0F && margin <= 1.0F)) {
          throw std::invalid_argument("margin must be between 0 and 1, got " + value);
        }
        props.margin = margin;
      } else if (key == "inference_skip_rate") {
        const auto rate = Ax::parse_skip_rate(value);
        props.skip_stride = rate.stride;
        props.skip_count = rate.count;
      } else if (key == "options") {
        props.options = value;
      } else if (key == "meta") {
        props.meta = value;
      } else if (key == "devices") {
        props.devices = value;
      } else if (key.starts_with("preprocess") || key.starts_with("postprocess")) {
        auto *ops = key.starts_with("preprocess") ? props.preproc : props.postproc;
        const auto under = key.find("_");
        const auto prefixlen = key.starts_with("preprocess") ? 10 : 11;
        const auto index = under == std::string::npos ?
                               std::string{} :
                               key.substr(prefixlen, under - prefixlen);
        const bool is_number
            = !index.empty()
              && std::all_of(index.begin(), index.end(),
                  [](unsigned char c) { return std::isdigit(c); });
        const auto num = is_number && index.size() < 3 ? std::stoi(index) : MAX_OPERATORS;
        if (num >= MAX_OPERATORS) {
          logger(AX_WARN) << "Invalid operator keyname in InferenceNetProperties: " << key
                          << std::endl;
          continue;
        }
        const auto subkey = key.substr(under + 1);
        if (subkey == "lib") {
          ops[num].lib = value;
        } else if (subkey == "options") {
          ops[num].options = value;
        } else if (subkey == "mode") {
          ops[num].mode = value;
        } else if (subkey == "batch") {
          ops[num].batch = value;
        } else {
          logger(AX_WARN) << "Invalid operator subkey in InferenceNetProperties: " << key
                          << std::endl;
        }
      } else {
        logger(AX_WARN) << "Invalid key in InferenceNetProperties: " << key << std::endl;
      }
    }

    catch (const std::exception &e) {
      logger(AX_ERROR) << "Failed to convert value for " << key << " : "
                       << e.what() << std::endl;
    }
  }
  return props;
}

Ax::InferenceNetProperties
Ax::read_inferencenet_properties(const std::string &path, Ax::Logger &logger)
{
  std::ifstream f(path);
  if (!f) {
    throw std::runtime_error("Failed to open file: " + path);
  }
  return read_inferencenet_properties(f, logger);
}

Ax::LoadedInferenceNetProperties
Ax::load_inferencenet_plugins(const InferenceNetProperties &properties,
    Ax::Logger &logger, AxAllocationContext *allocation_context)
{
  LoadedInferenceNetProperties loaded(properties);
  // [tracy] `phase` is passed through to the plugin only so its zones can be
  // labelled "[gst][pre] ..." / "[gst][post] ...". This lambda is the one place
  // that knows the phase authoritatively: it is invoked once per config section
  // (preprocess<N>_* vs postprocess<N>_*).
  auto load = [&logger, allocation_context](const auto &in, auto &out,
                  const char *kind, const char *phase) {
    const auto first_empty = std::find_if(std::begin(in), std::end(in),
        [](const auto &op) { return op.lib.empty(); });
    const auto after_gap = std::find_if(first_empty, std::end(in),
        [](const auto &op) { return !op.lib.empty(); });
    if (after_gap != std::end(in)) {
      throw std::runtime_error(
          std::string{ kind } + std::to_string(after_gap - std::begin(in))
          + "_lib is set but " + kind + std::to_string(first_empty - std::begin(in))
          + "_lib is empty: operators must be listed without gaps");
    }
    for (const auto &op : in) {
      if (op.lib.empty()) {
        break;
      }
      try {
        out.push_back(Ax::load_plugin(
            logger, op.lib, op.options, allocation_context, op.mode, phase));
        logger(AX_INFO) << "Loaded " << op.lib;
      } catch (const std::exception &e) {
        logger(AX_ERROR) << "Failed to load " << op.lib << ": " << e.what() << std::endl;
        throw;
      }
    }
  };
  load(properties.preproc, loaded.preproc, "preprocess", "pre");
  load(properties.postproc, loaded.postproc, "postprocess", "post");
  return loaded;
}
