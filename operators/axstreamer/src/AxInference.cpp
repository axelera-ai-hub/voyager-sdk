// Copyright Axelera AI, 2024
#include "AxInference.hpp"
#include <array>
#include <axruntime/axruntime.hpp>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <queue>
#include <regex>
#include <string>
#include <thread>
#include "AxStreamerUtils.hpp"
#include "AxTracy.hpp" // [tracy] no-op unless AX_ENABLE_TRACY

using namespace std::string_literals;
using namespace std::chrono_literals;

namespace
{
constexpr std::array<uint32_t, 256>
init_crc_table()
{
  std::array<uint32_t, 256> table{};
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t crc = i;
    for (uint32_t j = 0; j < 8; ++j) {
      if (crc & 1) {
        crc = (crc >> 1) ^ 0xEDB88320;
      } else {
        crc >>= 1;
      }
    }
    table[i] = crc;
  }
  return table;
}
constexpr auto crc_table = init_crc_table();

uint32_t
start_crc()
{
  return 0xFFFFFFFF;
}

uint32_t
update_crc(const void *data, size_t size, uint32_t crc)
{
  const auto *buf = static_cast<const uint8_t *>(data);
  const auto *end = buf + size;
  for (; buf != end; ++buf) {
    crc = (crc >> 8) ^ crc_table[(crc ^ *buf) & 0xFF];
  }
  return crc ^ 0xFFFFFFFF;
}
uint32_t
finalize_crc(uint32_t crc)
{
  return crc ^ 0xFFFFFFFF;
}

std::vector<std::byte>
read_dmabuf(int fd, size_t size)
{
  auto *mapped_mem = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
  if (mapped_mem == MAP_FAILED) {
    throw std::runtime_error("MockInference: Failed to mmap dmabuf: "s + strerror(errno));
  }
  const auto *data = static_cast<const std::byte *>(mapped_mem);
  auto buf = std::vector<std::byte>(data, data + size);
  ::munmap(mapped_mem, size);
  return buf;
}

uint32_t
calculate_input_crc(const AxTensorsInterface &inputs,
    const std::vector<std::shared_ptr<void>> &input_ptrs,
    const std::vector<Ax::SharedFD> &input_fds)
{
  assert(input_ptrs.size() == inputs.size() || input_fds.size() == inputs.size());

  auto crc = start_crc();
  for (auto &&[n, ptr] : Ax::Internal::enumerate(input_ptrs)) {
    crc = update_crc(ptr.get(), inputs[n].total_bytes(), crc);
  }
  for (auto &&[n, fd] : Ax::Internal::enumerate(input_fds)) {
    const auto size = inputs[n].total_bytes();
    const auto buf = read_dmabuf(fd->fd, size);
    crc = update_crc(buf.data(), size, crc);
  }
  return finalize_crc(crc);
}

std::string
output_name(uint32_t crc, int param_num)
{
  std::string name = "12345678_00.bin";
  std::snprintf(name.data(), name.size() + 1, "%08x_%02d.bin", crc, param_num);
  return name;
}
std::tuple<AxTensorsInterface, AxTensorsInterface> get_shapes_from_model(axrModel *model);

//  Parses mock shapes such as `1x640x480x4,1x224x224x64`: the first tensor is
//  the input, the rest are the outputs, all with one byte per element.
std::tuple<AxTensorsInterface, AxTensorsInterface>
parse_mock_shapes(const std::string &shapes)
{
  AxTensorsInterface inputs;
  AxTensorsInterface outputs;
  for (auto &&i : Ax::Internal::split(shapes, ',')) {
    AxTensorInterface tensor{};
    tensor.bytes = 1;
    for (auto &&n : Ax::Internal::split(i, 'x')) {
      tensor.sizes.push_back(std::stoi(std::string{ n }));
    }
    auto &dest = inputs.empty() ? inputs : outputs;
    dest.push_back(tensor);
  }
  return { inputs, outputs };
}

class MockInference : public Ax::BasicInference
{
  public:
  MockInference(Ax::Logger &logger, const std::string &model,
      const std::string &shapes, int fps)
      : logger_(logger),
        path_(model),
        frame_duration_(1000000us / std::max(fps, 1))
  {
    std::tie(inputs_, outputs_) = parse_mock_shapes(shapes);
  }

  Ax::InferenceParams execute(Ax::InferenceParams p) override
  {
    ready_time_ = std::chrono::steady_clock::now() + frame_duration_;
    assert(p.output_ptrs.size() == outputs_.size());
    const auto crc = calculate_input_crc(inputs_, p.input_ptrs, p.input_fds);
    for (auto &&[n, ptr] : Ax::Internal::enumerate(p.output_ptrs)) {
      std::ifstream file(path_ + "/" + output_name(crc, n), std::ios::binary);
      const auto size = outputs_[n].total_bytes();
      if (file) {
        file.read(static_cast<char *>(ptr.get()), size);
      } else {
        logger_(AX_INFO) << "MOCK_LOAD cache miss: " << path_ << "/"
                         << output_name(crc, n) << std::endl;
        auto *data = static_cast<std::byte *>(ptr.get());
        std::fill(data, data + size, std::byte{ 0xa0 });
      }
    }

    std::this_thread::sleep_until(ready_time_);
    return p;
  }

  private:
  Ax::Logger &logger_;
  AxTensorsInterface inputs_;
  AxTensorsInterface outputs_;
  std::string path_;
  std::chrono::time_point<std::chrono::steady_clock> ready_time_;
  std::chrono::microseconds frame_duration_;
};

class SaveInference : public Ax::BasicInference
{
  public:
  SaveInference(const std::string &path, axrModel *model,
      std::unique_ptr<Ax::BasicInference> &&inference)
      : path_(path),
        inference_(std::move(inference))
  {
    std::tie(inputs_, outputs_) = get_shapes_from_model(model);
    std::string shapes;
    for (auto &&tensor : inputs_) {
      shapes += Ax::Internal::join(tensor.sizes, "x");
      shapes += ',';
    }
    for (auto &&tensor : outputs_) {
      shapes += Ax::Internal::join(tensor.sizes, "x");
      shapes += ',';
    }
    shapes.pop_back();
    std::filesystem::create_directories(path_);
    std::ofstream file(path_ + "/shapes.txt");
    file << shapes << std::endl;
  }

  Ax::InferenceParams execute(Ax::InferenceParams p) override
  {
    crcs_.push(calculate_input_crc(inputs_, p.input_ptrs, p.input_fds));

    auto q = inference_->execute(std::move(p));

    const auto crc = Ax::pop_queue(crcs_);
    // TODO output_fds not supported in mock
    for (auto &&[n, ptr] : Ax::Internal::enumerate(q.output_ptrs)) {
      const auto size = outputs_[n].total_bytes();
      std::ofstream file(path_ + "/" + output_name(crc, n), std::ios::binary);
      file.write(static_cast<char *>(ptr.get()), size);
    }
    return q;
  }

  private:
  std::string path_;
  AxTensorsInterface inputs_;
  AxTensorsInterface outputs_;
  std::unique_ptr<Ax::BasicInference> inference_;
  std::queue<uint32_t> crcs_;
};

std::map<std::string, std::string>
parse_options(Ax::Logger &logger, const std::string &options)
{
  std::map<std::string, std::string> m;
  for (const auto &opt : Ax::Internal::split(options, ';')) {
    const auto colon = opt.find(':');
    if (colon == std::string::npos) {
      logger(AX_ERROR) << "Badly formatted options - " << opt << "." << std::endl;
      continue;
    }
    m[std::string{ opt.substr(0, colon) }] = opt.substr(colon + 1);
  }
  return m;
}


std::unique_ptr<Ax::BasicInference>
maybe_create_mock_inference(Ax::Logger &logger, const Ax::InferenceProperties &props)
{
  auto opts = parse_options(logger, props.options);
  if (!opts.contains("mock-load")) {
    return {};
  }
  const auto path = opts["mock-load"];
  auto shapes = opts["mock-shapes"];
  if (shapes.empty()) {
    std::ifstream file(path + "/shapes.txt");
    std::getline(file, shapes);
  }
  const auto fps = std::stoi(opts.contains("mock-fps") ? opts["mock-fps"] : "500");
  return std::make_unique<MockInference>(logger, path, shapes, fps);
}

std::unique_ptr<Ax::BasicInference>
create_single_inference(Ax::Logger &logger, axrContext *ctx, axrModel *model,
    const Ax::InferenceProperties &props)
{
  auto opts = parse_options(logger, props.options);
  auto mock = maybe_create_mock_inference(logger, props);
  if (mock) {
    return mock;
  }
  if (opts.contains("mock-save")) {
    const auto path = opts["mock-save"];
    auto subprops = props;
    subprops.options.clear(); // strip any mock options
    auto inf = create_single_inference(logger, ctx, model, subprops);
    return std::make_unique<SaveInference>(path, model, std::move(inf));
  }
  return create_axruntime_inference(logger, ctx, model, props);
}

AxTensorInterface
to_axtensorinfo(const axrTensorInfo &info)
{
  AxTensorInterface tensor;
  tensor.sizes.assign(info.dims, info.dims + info.ndims);
  tensor.bytes = info.bits / 8;
  return tensor;
}

std::tuple<AxTensorsInterface, AxTensorsInterface>
get_shapes_from_model(axrModel *model)
{
  auto inputs = axr_num_model_inputs(model);
  AxTensorsInterface input_shapes;
  AxTensorsInterface output_shapes;
  for (int n = 0; n != inputs; ++n) {
    input_shapes.push_back(to_axtensorinfo(axr_get_model_input(model, n)));
  }
  auto outputs = axr_num_model_outputs(model);
  for (int n = 0; n != outputs; ++n) {
    output_shapes.push_back(to_axtensorinfo(axr_get_model_output(model, n)));
  }
  return { input_shapes, output_shapes };
}

void
log(void *arg, axrLogLevel level, const char *msg)
{
  auto &logger = *static_cast<Ax::Logger *>(arg);
  const auto ax_level = static_cast<Ax::Severity>(level);
  const auto tag = Ax::SeverityTag{ ax_level, {}, 0, {} };
  logger(tag) << msg << std::endl;
}

// Conversion from gst debug level to axr log level
static const axrLogLevel gst_levels[] = {
  AXR_LOG_ERROR, // (pad with error just to make array line up with gst values)
  AXR_LOG_ERROR, // 1=ERROR
  AXR_LOG_WARNING, // 2=WARNING
  AXR_LOG_FIXME, // 3=FIXME
  AXR_LOG_INFO, // 4=INFO
  AXR_LOG_DEBUG, // 5=DEBUG
  AXR_LOG_LOG, // 6=LOG
  AXR_LOG_TRACE, // 7=TRACE
};

axrLogLevel
read_gst_debug_level(const std::string &gst_debug)
{
  auto level = AXR_LOG_WARNING;
  for (auto &debug : Ax::Internal::split(gst_debug, ',')) {
    const auto colon = debug.find(':');
    if (colon == std::string::npos) {
      continue;
    }
    // convert wildcard to regex
    const auto expr = std::regex_replace(
        std::string(debug.substr(0, colon)), std::regex("\\*"), ".*");
    if (std::regex_match("axinference", std::regex(expr))) {
      const auto nlevel = std::stoi(std::string(debug.substr(colon + 1)));
      if (nlevel >= 0 && nlevel < std::size(gst_levels)) {
        level = gst_levels[nlevel];
      }
    }
  }
  return level;
}

axr::ptr<axrContext>
create_context(Ax::Logger &logger)
{
#if __SANITIZE_ADDRESS__
  // Disable implicit address sanitizer for subprocesses (e.g. the riscv toolchain)
  ::unsetenv("LD_PRELOAD");
#endif
  auto ctx = axr::to_ptr(axr_create_context());
  auto level = read_gst_debug_level(getenv("GST_DEBUG") ? getenv("GST_DEBUG") : "");
  axr_set_logger(ctx.get(), level, log, &logger);
  return ctx;
}

class Executor
{
  public:
  virtual void thread_func(size_t n, Ax::BasicInference &instance) = 0;
  virtual void stop() = 0;
  virtual void dispatch(Ax::InferenceParams params) = 0;
  virtual void collect() = 0;
  virtual ~Executor() = default;
};

class RoundRobinExecutor : public Executor
{
  public:
  explicit RoundRobinExecutor(size_t num_instances)
      : inqs_(num_instances),
        outqs_(num_instances)
  {
  }


  void dispatch(Ax::InferenceParams params) override
  {
    inqs_[next_available_child_].push(std::move(params));
    next_available_child_ = (next_available_child_ + 1) % inqs_.size();
  }

  void collect() override
  {
    outqs_[next_ready_child_].wait_one();
    next_ready_child_ = (next_ready_child_ + 1) % outqs_.size();
  }

  void stop() override
  {
    stop_queues(inqs_);
    stop_queues(outqs_);
  }

  private:
  void stop_queues(std::vector<Ax::BlockingQueue<Ax::InferenceParams>> &queues)
  {
    for (auto &&q : queues) {
      q.stop();
    }
  }

  void thread_func(size_t n, Ax::BasicInference &instance)
  {
    auto &inq = inqs_[n];
    auto &outq = outqs_[n];
    while (auto p = [&] {
      // [tracy] Why the device row has a hole between two inference calls: this
      // worker is blocked waiting for the next batch to be dispatched. Without
      // this zone the gap is unlabelled ON THIS THREAD even though the cause is
      // visible on the inference thread as "batch assemble".
      AX_ZONE(WAIT, "[gst][pre] executor idle (wait for dispatch)");
      return inq.wait_one();
    }()) {
      auto result = instance.execute(std::move(p));
      // [tracy] outq is depth 1, so this blocks when the host has not collected
      // the previous result yet: the device is ready but the host is behind.
      AX_ZONE(WAIT, "[gst][post] executor push result (host behind)");
      outq.push(std::move(result));
    }
  }
  std::vector<Ax::BlockingQueue<Ax::InferenceParams>> inqs_;
  std::vector<Ax::BlockingQueue<Ax::InferenceParams>> outqs_;
  size_t next_available_child_ = 0;
  size_t next_ready_child_ = 0;
};


// Shared model-load/shape-discovery/per-device-subprops setup, used by both
// MultiThreadedInference (blocking) and AsyncPipelinedInference (async_mode).
struct ModelSetup {
  axr::ptr<axrContext> context;
  axr::ptr<axrModel> model;
  AxTensorsInterface input_shapes;
  AxTensorsInterface output_shapes;
  std::vector<Ax::InferenceProperties> subprops;
};

ModelSetup
setup_model(Ax::Logger &logger, const Ax::InferenceProperties &props)
{
  ModelSetup setup;
  const auto opts = parse_options(logger, props.options);
  //  An empty mock-shapes means the mock reads <mock-load>/shapes.txt, so the
  //  model still supplies the shapes here.
  const bool mock_shapes
      = opts.contains("mock-shapes") && !opts.at("mock-shapes").empty();
  if (opts.contains("mock-load") && mock_shapes) {
    //  The mock names every shape, so it needs no model file, device or runtime context.
    std::tie(setup.input_shapes, setup.output_shapes)
        = parse_mock_shapes(opts.at("mock-shapes"));
  } else {
    setup.context = create_context(logger);
    setup.model = axr::ptr<axrModel>(
        axr_load_model(setup.context.get(), props.model.c_str()));
    if (!setup.model) {
      throw std::runtime_error("Failed to load model: "s
                               + axr_last_error_string(AXR_OBJECT(setup.context.get())));
    }
    std::tie(setup.input_shapes, setup.output_shapes)
        = get_shapes_from_model(setup.model.get());
  }

  const auto num_cores = std::max(props.num_children, 1);
  auto devices = Ax::Internal::split(props.devices, ",");
  if (devices.empty()) {
    devices.push_back("");
  }
  for (auto n = 0; n != num_cores; ++n) {
    for (auto &&device : devices) {
      auto subprops = props;
      subprops.devices = device;
      setup.subprops.emplace_back(subprops);
    }
  }
  return setup;
}

class MultiThreadedInference : public Ax::Inference
{
  public:
  MultiThreadedInference(Ax::Logger &logger, ModelSetup setup, Ax::InferenceReadyCallback callback)
      : logger_(logger)
  {
    context_ = std::move(setup.context);
    model_ = std::move(setup.model);
    input_shapes_ = std::move(setup.input_shapes);
    output_shapes_ = std::move(setup.output_shapes);
    subprops_ = std::move(setup.subprops);

    executor_ = std::make_unique<RoundRobinExecutor>(subprops_.size());
    first_thread_ = std::jthread([this]() { init_instances(); });
  }

  void init_instances()
  {
    // [tracy] This thread becomes instance 0 below. Tracy asks for a thread's
    // name once, when it first sees the thread, so the name comes before the
    // first zone that model loading emits.
    name_instance_thread(0);
    for (const auto &[n, subprop] : Ax::Internal::enumerate(subprops_)) {
      logger_(AX_INFO) << "Creating instance " << n << " on device "
                       << subprop.devices << std::endl;
      instances_.push_back(
          create_single_inference(logger_, context_.get(), model_.get(), subprop));
    }
    logger_(AX_INFO) << "Done creating runtime instances" << std::endl;
    for (auto n = size_t{ 1 }; n != instances_.size(); ++n) {
      jthreads_.emplace_back([this, n]() {
        name_instance_thread(n);
        executor_->thread_func(n, *instances_[n]);
      });
    }
    executor_->thread_func(0, *instances_[0]);
  }

  // [tracy] One row per runtime instance, below the dispatch row. These rows
  // hold the runtime's [axr] zones, when the runtime is built with Tracy. Appending avoids the
  // string operator+ overloads, see tracy_thread_label.
  // Empty without the option, so the build keeps neither the code nor the label.
  static void name_instance_thread([[maybe_unused]] size_t n)
  {
#if defined(AX_ENABLE_TRACY)
    std::string name = "[gst] inference ";
    name += std::to_string(n);
    // Row 0 of the band is the dispatch thread's.
    AX_TRACY_THREAD_NAME(name.c_str(),
        AX_TRACY_THREAD_ORDER_IN_BAND(AX_TRACY_THREAD_ORDER_RUNTIME, n + 1));
#endif
  }

  bool is_low_latency() const override
  {
    return false;
  }

  int batch_size() const override
  {
    return input_shapes_.front().sizes[0];
  }

  const AxTensorsInterface &input_shapes() const override
  {
    return input_shapes_;
  }

  const AxTensorsInterface &output_shapes() const override
  {
    return output_shapes_;
  }

  void dispatch(Ax::InferenceParams params) override
  {
    executor_->dispatch(std::move(params));
  }

  void collect() override
  {
    executor_->collect();
  }

  ~MultiThreadedInference()
  {
    executor_->stop();
    first_thread_.join();
    jthreads_.clear();
    instances_.clear();
  }

  private:
  Ax::Logger &logger_;
  axr::ptr<axrContext> context_;
  axr::ptr<axrModel> model_;
  std::vector<Ax::InferenceProperties> subprops_;
  std::vector<std::unique_ptr<Ax::BasicInference>> instances_;
  std::jthread first_thread_;
  std::vector<std::jthread> jthreads_;
  AxTensorsInterface input_shapes_;
  AxTensorsInterface output_shapes_;
  std::unique_ptr<Executor> executor_;
};

// Runs a blocking inference (a mock) behind the async interface, one submission
// at a time on its own thread, so mocked runs take the same path as real ones.
class SerialAsyncInference : public Ax::AsyncBasicInference
{
  public:
  SerialAsyncInference(std::unique_ptr<Ax::BasicInference> inference,
      std::function<void(Ax::InferenceParams, bool)> on_complete, int max_pending)
      : inference_(std::move(inference)),
        on_complete_(std::move(on_complete)),
        capacity_(std::max(1, max_pending))
  {
    thread_ = std::jthread([this] { run(); });
  }

  //  Blocks while the queue is full, so a slow mock pushes back on the source
  //  as the real executor does.
  void submit(Ax::InferenceParams params) override
  {
    {
      std::unique_lock lock(mutex_);
      cv_.wait(lock, [this] { return outstanding_ < capacity_; });
      queue_.push(std::move(params));
      ++outstanding_;
    }
    cv_.notify_all();
  }

  void drain() override
  {
    std::unique_lock lock(mutex_);
    cv_.wait(lock, [this] { return outstanding_ == 0; });
  }

  ~SerialAsyncInference()
  {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    cv_.notify_all();
    thread_.join();
  }

  private:
  void run()
  {
    while (true) {
      Ax::InferenceParams params;
      {
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
        if (queue_.empty()) {
          return;
        }
        params = Ax::pop_queue(queue_);
      }
      on_complete_(inference_->execute(std::move(params)), true);
      {
        std::lock_guard lock(mutex_);
        --outstanding_;
      }
      cv_.notify_all();
    }
  }

  std::unique_ptr<Ax::BasicInference> inference_;
  std::function<void(Ax::InferenceParams, bool)> on_complete_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::queue<Ax::InferenceParams> queue_;
  size_t outstanding_ = 0;
  size_t capacity_;
  bool stopping_ = false;
  std::jthread thread_;
};

// Fully-pipelined async_mode implementation. Unlike MultiThreadedInference,
// there are no dedicated worker threads: dispatch() submits directly to one
// of the per-device AsyncAxRuntimeInference instances, which returns without
// blocking except to respect its own max_pending backlog. Completions arrive
// via callback from axruntime's own scheduler thread(s), so this always
// behaves as low-latency mode (see AxInferenceNet::inference_low_latency_ready,
// which already tolerates out-of-order, arbitrary-thread completions).
class AsyncPipelinedInference : public Ax::Inference
{
  public:
  AsyncPipelinedInference(Ax::Logger &logger, ModelSetup setup, Ax::InferenceReadyCallback callback)
      : logger_(logger),
        callback_(std::move(callback))
  {
    context_ = std::move(setup.context);
    model_ = std::move(setup.model);
    input_shapes_ = std::move(setup.input_shapes);
    output_shapes_ = std::move(setup.output_shapes);

    for (auto &subprop : setup.subprops) {
      // This class always behaves as low-latency (see is_low_latency() above),
      // so double buffering is never needed here; force it off regardless of
      // what the caller passed, so the async pipeline's behavior doesn't
      // depend on whether --low-latency happened to also be given.
      subprop.double_buffer = false;
      auto done = [this](Ax::InferenceParams p, bool ok) {
        on_complete(std::move(p), ok);
      };
      const auto opts = parse_options(logger_, subprop.options);
      if (opts.contains("mock-load") || opts.contains("mock-save")) {
        instances_.push_back(std::make_unique<SerialAsyncInference>(
            create_single_inference(logger_, context_.get(), model_.get(), subprop),
            done, subprop.max_pending));
      } else {
        instances_.push_back(create_async_axruntime_inference(
            logger_, context_.get(), model_.get(), subprop, done));
      }
    }
    logger_(AX_INFO) << "Done creating async runtime instances" << std::endl;
  }

  bool is_low_latency() const override
  {
    return true;
  }

  int batch_size() const override
  {
    return input_shapes_.front().sizes[0];
  }

  const AxTensorsInterface &input_shapes() const override
  {
    return input_shapes_;
  }

  const AxTensorsInterface &output_shapes() const override
  {
    return output_shapes_;
  }

  void dispatch(Ax::InferenceParams params) override
  {
    auto &instance = instances_[next_instance_];
    next_instance_ = (next_instance_ + 1) % instances_.size();
    instance->submit(std::move(params));
  }

  void collect() override
  {
    // no-op: completion is delivered via the ready callback, see on_complete()
  }

  ~AsyncPipelinedInference()
  {
    // Ensure no completion callback can fire after this object starts being
    // destroyed.
    for (auto &&instance : instances_) {
      instance->drain();
    }
  }

  private:
  void on_complete(Ax::InferenceParams p, bool ok)
  {
    if (!ok) {
      logger_(AX_ERROR) << "Async inference failed for frame " << p.frame_id << std::endl;
    }
    callback_(p.frame_id, ok);
  }

  Ax::Logger &logger_;
  Ax::InferenceReadyCallback callback_;
  axr::ptr<axrContext> context_;
  axr::ptr<axrModel> model_;
  AxTensorsInterface input_shapes_;
  AxTensorsInterface output_shapes_;
  std::vector<std::unique_ptr<Ax::AsyncBasicInference>> instances_;
  size_t next_instance_ = 0;
};
} // namespace

std::unique_ptr<Ax::Inference>
Ax::create_inference(Ax::Logger &logger, const InferenceProperties &props,
    InferenceReadyCallback callback)
{
  auto setup = setup_model(logger, props);
  //  axruntime's level-zero target runs async_mode on an executor that refuses
  //  batched models, so there they stay on the blocking executor.
  const bool level_zero_batched = Ax::get_env("AXR_TARGET", "") == "v1"
                                  && setup.input_shapes.front().sizes.front() != 1;
  if (callback && !level_zero_batched) {
    return std::make_unique<AsyncPipelinedInference>(logger, std::move(setup), callback);
  }
  return std::make_unique<MultiThreadedInference>(logger, std::move(setup), callback);
}
