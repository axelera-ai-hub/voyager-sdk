// Copyright Axelera AI, 2026
// The last op before the model when the op before it already wrote the model's
// tensor: it hands that tensor on, or copies it into a dma_buf when the model
// takes dma_bufs and the tensor is not one.
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include "AxDataInterface.h"
#include "AxLog.hpp"
#include "AxMeta.hpp"
#include "AxOpUtils.hpp"
#include "AxPlugin.hpp"

namespace
{
struct to_model_input_properties {
  bool downstream_supports_dmabuf{};
};
} // namespace

extern "C" const std::unordered_set<std::string> &
allowed_properties()
{
  static const std::unordered_set<std::string> allowed_properties{};
  return allowed_properties;
}

extern "C" std::shared_ptr<void>
init_and_set_static_properties(
    const std::unordered_map<std::string, std::string> & /*input*/, Ax::Logger & /*logger*/)
{
  return std::make_shared<to_model_input_properties>();
}

extern "C" void
set_dynamic_properties(const std::unordered_map<std::string, std::string> &input,
    to_model_input_properties *prop, Ax::Logger & /*logger*/)
{
  prop->downstream_supports_dmabuf = Ax::get_property(input, "downstream_supports_dmabuf",
      "to_model_input_properties", prop->downstream_supports_dmabuf);
}

extern "C" AxDataInterface
set_output_interface(const AxDataInterface &interface,
    const to_model_input_properties * /*prop*/, Ax::Logger & /*logger*/)
{
  if (!std::holds_alternative<AxTensorsInterface>(interface)) {
    throw std::runtime_error("transform_tomodelinput requires tensor input");
  }
  return interface;
}

extern "C" bool
can_passthrough(const AxDataInterface &input, const AxDataInterface & /*output*/,
    const to_model_input_properties *prop, Ax::Logger & /*logger*/)
{
  const auto &tensors = std::get<AxTensorsInterface>(input);
  return !prop->downstream_supports_dmabuf || (!tensors.empty() && tensors[0].fd >= 0);
}

extern "C" void
transform(const AxDataInterface &input, const AxDataInterface &output,
    const to_model_input_properties * /*prop*/, unsigned int, unsigned int,
    std::unordered_map<std::string, std::unique_ptr<AxMetaBase>> &, Ax::Logger & /*logger*/)
{
  const auto &in = std::get<AxTensorsInterface>(input);
  const auto &out = std::get<AxTensorsInterface>(output);
  for (size_t i = 0; i < in.size(); ++i) {
    std::memcpy(out[i].data, in[i].data, in[i].total_bytes());
  }
}

extern "C" bool
query_supports(Ax::PluginFeature feature,
    const to_model_input_properties * /*prop*/, Ax::Logger & /*logger*/)
{
  if (feature == Ax::PluginFeature::dmabuf_passthrough) {
    return true;
  }
  return Ax::PluginFeatureDefaults(feature);
}
