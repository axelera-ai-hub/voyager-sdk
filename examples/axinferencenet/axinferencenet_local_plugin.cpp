// Copyright Axelera AI, 2025
// An example program showing how to use the AxInferenceNet class to run
// inference on a video stream and obtain raw tensor outputs.
// This allows users to implement their own postprocessing logic
// instead of relying on built-in metadata or postprocessing.

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "AxInferenceNet.hpp"
#include "AxMetaRawTensor.hpp"
#include "AxStreamerUtils.hpp"
#include "AxUtils.hpp"
#include "axruntime/axruntime.hpp"
#include "opencv2/opencv.hpp"

#include "AxFFMpegVideoDecoder.hpp"
#include "AxOpenCVRender.hpp"
#include "AxOpenCVVideoDecoder.hpp"

namespace
{
auto
read_labels(const std::string &path)
{
  std::vector<std::string> labels;
  std::ifstream file(path);
  for (std::string line; std::getline(file, line);) {
    labels.push_back(line);
  }
  return labels;
}

std::tuple<std::string, std::vector<std::string>, std::string>
parse_args(int argc, char **argv)
{
  std::string model_properties;
  std::vector<std::string> labels;
  std::string input;
  for (auto arg = 1; arg != argc; ++arg) {
    auto s = std::string(argv[arg]);
    if (s.ends_with(".axnet")) {
      model_properties = s;
    } else if (s.ends_with(".txt") || s.ends_with(".names")) {
      labels = read_labels(s);
    } else if (!std::filesystem::exists(s) && !s.starts_with("rtsp://")
               && !s.starts_with("/dev/video")) {
      std::cerr << "Warning: Path does not exist: " << s << std::endl;
    } else if (!input.empty()) {
      std::cerr << "Warning: Multiple input files specified: " << s << std::endl;
    } else {
      input = s;
    }
  }
  if (model_properties.empty() || input.empty()) {
    std::cerr
        << "Usage: " << argv[0] << " <model>.axnet [labels.txt] input-source\n"
        << "  <model>.axnet: path to the model axnet file\n"
        << "  labels.txt: path to the labels file (default: " << DEFAULT_LABELS << ")\n"
        << "  input-source: video source (e.g. file path, rtsp://, /dev/video)\n"
        << "\n"
        << "The <model>.axnet file describes the model and the pipeline stages.\n"
        << "In the axinferencenet_example.cpp, AxInferenceNet runs the full end-to-end pipeline, including preprocessing, inference, and postprocessing.\n"
        << "\n"
        << "In this example, AxInferenceNet is used to perform only preprocessing and main inference.\n"
        << "Users receive the raw tensor outputs and are responsible for implementing their own \n"
        << "postprocessing (such as NMS and other steps).\n"
        << "\n"
        << "This allows for custom postprocessing logic and more flexible integration.\n"
        << "\n"
        << "The first step is to deploy the model and pipeline. This can be done by running:\n"
        << "\n"
        << "  ./inference.py yolov8n-output-tensor fakevideo --frames=1 --no-display\n"
        << "\n"
        << "This will deploy the model and pipeline (may take some time on first run) and generate the .axnet file in the build folder.\n"
        << "You can use any media file as input (e.g., fakevideo or a real video file), and only need to infer 1 frame for deployment.\n"
        << "\n"
        << "To run inference, use:\n"
        << "\n"
        << "  examples/bin/axinferencenet_tensor build/yolov8n-output-tensor/yolov8n-output-tensor.axnet </path/to/the/media>\n"
        << std::endl;
    std::exit(1);
  }
  if (labels.empty()) {
    labels = read_labels(DEFAULT_LABELS);
  }

  return { model_properties, labels, input };
}

struct Frame {
  cv::Mat rgb;
  Ax::MetaMap meta;
};

struct Detection {
  cv::Rect bbox;
  int label;
  float score;
};

void render_detections(const std::vector<Detection> &detections,
    cv::Mat &buffer, const std::vector<std::string> &labels);

class CustomDecoder : public Ax::Decode
{
  public:
  CustomDecoder(Ax::BlockingQueue<std::vector<Detection>> &detection_queue,
      int model_input_width, int model_input_height, bool letterboxed,
      float prob_threshold = 0.25f, float nms_threshold = 0.45f, int top_k = 100)
      : detection_queue_(detection_queue),
        model_input_width_(model_input_width),
        model_input_height_(model_input_height),
        letterboxed_(letterboxed),
        prob_threshold_(prob_threshold),
        nms_threshold_(nms_threshold),
        top_k_(top_k)
  {
  }

  std::string name() const override
  {
    return "CustomDecoder";
  }
  std::string mode() const override
  {
    return "meta";
  }

  const Ax::StringSet &allowed_properties() const override
  {
    static const Ax::StringSet props = {
      "prob_threshold",
      "nms_threshold",
      "top_k",
    };
    return props;
  }
  void set_dynamic_properties(const Ax::StringMap &options) override
  {
    // Handle dynamic properties if needed
    if (options.find("prob_threshold") != options.end()) {
      prob_threshold_ = std::stof(options.at("prob_threshold"));
    }
    if (options.find("nms_threshold") != options.end()) {
      nms_threshold_ = std::stof(options.at("nms_threshold"));
    }
    if (options.find("top_k") != options.end()) {
      top_k_ = std::stoi(options.at("top_k"));
    }
  }

  void decode_to_meta(const AxTensorsInterface &tensors,
      unsigned int /*subframe_index*/, unsigned int /*number_of_subframes*/,
      Ax::MetaMap & /*map*/, const AxDataInterface &video) override
  {

    if (tensors.size() != 1) {
      throw std::runtime_error("Expected to have 1 output tensor only, got: "
                               + std::to_string(tensors.size()));
    }
    auto pvideo = std::get_if<AxVideoInterface>(&video);
    if (!pvideo) {
      throw std::runtime_error("Video data interface is not of type AxVideoInterface");
    }

    const auto *data = static_cast<const float *>(tensors[0].data);
    const auto img_width = pvideo->info.width;
    const auto img_height = pvideo->info.height;

    auto dims = tensors[0].sizes;
    while (!dims.empty() && dims.front() == 1) {
      dims.erase(dims.begin());
    }
    if (dims.size() != 2) {
      throw std::runtime_error("Expected output tensor to have 2 dimensions with shape (classes+4, N), got shape: "
                               + Ax::Internal::join(dims, ", "));
    }
    const auto num_channels = static_cast<int>(dims[0]);
    const auto num_anchors = static_cast<int>(dims[1]);
    const auto num_classes = num_channels - 4;

    cv::Mat output(num_channels, num_anchors, CV_32F, const_cast<float *>(data));
    output = output.t();

    std::vector<cv::Rect> bboxes;
    std::vector<float> scores;
    std::vector<int> labels;
    std::vector<int> indices;

    // Calculate scale and padding for letterbox
    float scale = std::min(float(model_input_width_) / img_width,
        float(model_input_height_) / img_height);
    float new_unpad_w = img_width * scale;
    float new_unpad_h = img_height * scale;
    float pad_w = (model_input_width_ - new_unpad_w) / 2.0f;
    float pad_h = (model_input_height_ - new_unpad_h) / 2.0f;

    for (int i = 0; i < num_anchors; ++i) {
      const float *row = output.ptr<float>(i);
      const float *bboxesPtr = row;
      const float *scoresPtr = row + 4;
      auto maxSPtr = std::max_element(scoresPtr, scoresPtr + num_classes);
      float score = *maxSPtr;
      if (score > prob_threshold_) {
        float x = *bboxesPtr++;
        float y = *bboxesPtr++;
        float w = *bboxesPtr++;
        float h = *bboxesPtr;

        float x0 = x - 0.5f * w;
        float y0 = y - 0.5f * h;
        float x1 = x + 0.5f * w;
        float y1 = y + 0.5f * h;

        if (letterboxed_) {
          // Undo letterbox: remove padding, then scale to original image
          x0 = (x0 - pad_w) / scale;
          y0 = (y0 - pad_h) / scale;
          x1 = (x1 - pad_w) / scale;
          y1 = (y1 - pad_h) / scale;
        } else {
          // Simple resize
          x0 = x0 * img_width / model_input_width_;
          y0 = y0 * img_height / model_input_height_;
          x1 = x1 * img_width / model_input_width_;
          y1 = y1 * img_height / model_input_height_;
        }

        x0 = std::clamp(x0, 0.f, float(img_width));
        y0 = std::clamp(y0, 0.f, float(img_height));
        x1 = std::clamp(x1, 0.f, float(img_width));
        y1 = std::clamp(y1, 0.f, float(img_height));

        int label = int(maxSPtr - scoresPtr);
        cv::Rect bbox{ cv::Point(int(x0), int(y0)), cv::Point(int(x1), int(y1)) };
        bboxes.push_back(bbox);
        labels.push_back(label);
        scores.push_back(score);
      }
    }

    std::vector<Detection> detections;
    cv::dnn::NMSBoxes(bboxes, scores, prob_threshold_, nms_threshold_, indices, 1.f, top_k_);
    for (int idx : indices) {
      Detection det;
      det.bbox = bboxes[idx];
      det.label = labels[idx];
      det.score = scores[idx];
      detections.push_back(det);
    }

    detection_queue_.push(std::move(detections));
  }

  private:
  Ax::BlockingQueue<std::vector<Detection>> &detection_queue_;
  int model_input_width_;
  int model_input_height_;
  bool letterboxed_;
  float prob_threshold_;
  float nms_threshold_;
  int top_k_;
};

void
render_detections(const std::vector<Detection> &detections, cv::Mat &buffer,
    const std::vector<std::string> &labels)
{
  for (const auto &det : detections) {
    std::string label = (det.label >= 0 && det.label < int(labels.size())) ?
                            labels[det.label] :
                            "Unknown";
    std::string msg = label + " " + std::to_string(int(det.score * 100)) + "%";
    cv::putText(buffer, msg, cv::Point(det.bbox.x, det.bbox.y - 10),
        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0xff, 0xff), 2);
    cv::rectangle(buffer, det.bbox, cv::Scalar(0, 0xff, 0xff), 2);
  }
}

} // namespace

int
main(int argc, char **argv)
{
  // These examples do not run on Europa in this release (input-channel mismatch).
  {
    auto ctx = axr::to_ptr(axr_create_context());
    axrDeviceInfo *devices = nullptr;
    if (axr_list_devices(ctx.get(), &devices) != 0
        && axr_hw_generation_from_board_type(devices[0].board_type) == AXR_HW_GENERATION_EUROPA) {
      std::cerr << argv[0] << " is not supported on Europa in this release; use the Python examples.\n";
      return 1;
    }
  }
  Ax::Logger logger{ Ax::Severity::error, nullptr, nullptr };
  const auto [model_properties, labels, input] = parse_args(argc, argv);

  const int model_input_width = 640;
  const int model_input_height = 640;
  const bool letterboxed = true;

  // We use BlockingQueue to communicate between the frame_completed callback
  // and the main loop and between the custom decoder and the main loop
  Ax::BlockingQueue<std::shared_ptr<Frame>> ready;
  Ax::BlockingQueue<std::vector<Detection>> detection_queue;

  // read the axnet pipeline and find the decode plugin, remove it
  auto props = Ax::read_inferencenet_properties(model_properties, logger);
  auto out_plugin = std::find_if(
      std::begin(props.postproc), std::end(props.postproc), [](const auto &p) {
        return p.lib.find("decode_to_raw_tensor") != std::string::npos;
      });
  if (out_plugin == std::end(props.postproc)) {
    throw std::runtime_error("Error: Could not find decode plugin in postprocessing pipeline.");
  }
  // Drop the decoder and anything after it; the stages must stay contiguous.
  std::fill(out_plugin, std::end(props.postproc), Ax::OperatorProperties{});

  // Load all the plugins, and push our own decoder onto the end of the postproc
  auto loaded = Ax::load_inferencenet_plugins(props, logger, nullptr);
  loaded.postproc.emplace_back(std::make_unique<CustomDecoder>(
      detection_queue, model_input_width, model_input_height, letterboxed));

  auto net = Ax::create_inference_net(
      std::move(loaded), logger, Ax::forward_to(ready), {}, nullptr);

  auto frame_callback = [&net](cv::Mat frame) {
    if (frame.empty()) {
      net->end_of_input();
      return;
    }
    auto frame_data = std::make_shared<Frame>();
    frame_data->rgb = std::move(frame);
    auto video = Ax::video_from_cvmat(frame_data->rgb, AxVideoFormat::RGB);
    net->push_new_frame(frame_data, video, frame_data->meta);
  };

  auto video_decoder = Ax::FFMpegVideoDecoder(input, frame_callback, AxVideoFormat::RGB);
  // auto video_decoder = Ax::OpenCVVideoDecoder(input, frame_callback, AxVideoFormat::RGB);
  video_decoder.start_decoding();

  auto display = Ax::OpenCV::create_display("AxInferenceNet Tensor Output Demo");

  while (1) {
    auto frame = ready.wait_one();
    if (!frame) {
      break;
    }

    auto detections = detection_queue.wait_one();
    render_detections(detections, frame->rgb, labels);
    // disable the default rendering of meta data, just show the already augmented image
    Ax::MetaMap empty_meta;
    display->show(frame->rgb, empty_meta, AxVideoFormat::RGB, {}, 0);
  }

  // Wait for AxInferenceNet to complete and join its threads, before joining the reader thread
  net->stop();
}
