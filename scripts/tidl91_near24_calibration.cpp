// Host-only hooks for the pinned SDK 9.1 ONNX importer.
#include "ti_dl.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>

struct onnxRtParams_t;
class TIDL_OnnxrtEPData;
struct tidl_import_config;

namespace {
template <typename Function>
Function sdk_function(const char* symbol) {
    const char* path = std::getenv("RAYBEV_NEAR24_IMPORTER");
    void* importer = path ? dlopen(path, RTLD_NOW | RTLD_NOLOAD) : nullptr;
    void* function = importer ? dlsym(importer, symbol) : nullptr;
    if (!function) {
        std::fprintf(stderr, "ERROR: cannot resolve the pinned importer function %s\n", symbol);
        std::abort();
    }
    dlclose(importer);
    return reinterpret_cast<Function>(function);
}

void require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "ERROR: %s\n", message);
        std::abort();
    }
}

thread_local bool replaying_raw_inputs = false;

bool is_lift_projection(const char* name) {
    if (!std::getenv("RAYBEV_NEAR24_PRESERVE_PROJECTION_SCALE")) return false;
    const std::string_view output(name);
    if (output == "/lift/Conv_output_0") return true;
    constexpr std::string_view prefix = "/lift/Conv_";
    constexpr std::string_view suffix = "_output_0";
    const auto ending = output.find(suffix, prefix.size());
    if (output.substr(0, prefix.size()) != prefix || ending == std::string_view::npos ||
        output.substr(ending) != suffix) return false;
    int index = 0;
    const auto parsed = std::from_chars(name + prefix.size(), name + ending, index);
    return parsed.ec == std::errc() && parsed.ptr == name + ending &&
           index >= 4 && index <= 44 && index % 4 == 0;
}

int replay_frames(const char* count) {
    int frames = 0;
    const char* end = count + std::strlen(count);
    const auto parsed = std::from_chars(count, end, frames);
    require(parsed.ec == std::errc() && parsed.ptr == end && frames > 1,
            "calibration replay requires multiple frames");
    return frames;
}

const sTIDL_DataParams_t* output_by_id(const sTIDL_OrgNetwork_t* net, int id) {
    static const auto find =
        sdk_function<const sTIDL_DataParams_t* (*)(const sTIDL_OrgNetwork_t*, int)>(
            "_Z15TIDL_getOutDataPK18sTIDL_OrgNetwork_ti");
    return find(net, id);
}

const auto& lift_range_factors() {
    static const auto factors = [] {
        std::unordered_map<std::string, float> result;
        const char* config = std::getenv("RAYBEV_NEAR24_LIFT_RANGE_FACTORS");
        if (config) {
            std::istringstream input(config);
            std::string name;
            float factor = 0;
            while (input >> name >> factor) result.emplace(name, factor);
            require(result.size() == 34, "expected bounds for 34 lift accumulation tensors");
        }
        return result;
    }();
    return factors;
}

float projection_source_range(const sTIDL_OrgNetwork_t* net) {
    float maximum = 0;
    int counted = 0;
    for (int i = 0; i < net->numLayers; ++i) {
        const auto& layer = net->TIDLPCLayers[i];
        if (!is_lift_projection(reinterpret_cast<const char*>(layer.outDataNames[0]))) continue;
        const auto* source = output_by_id(net, layer.inData[0].dataId);
        require(source && source->elementType == TIDL_SignedChar && source->tensorZeroPoint == 0 &&
                source->tensorScale > 0 && std::isfinite(source->tensorScale),
                "expected a signed INT8 lift range");
        maximum = std::max(maximum, 128.0f / source->tensorScale);
        ++counted;
    }
    require(counted == 12, "expected twelve lift projection sources");
    return maximum;
}
}  // namespace

void TIDL_UpdateScaleFactors(sTIDL_OrgNetwork_t* net, int index, int update_stats,
                             int64_t acc_min, int64_t acc_max, tidl_import_config* config) {
    static const auto quantize = sdk_function<decltype(&TIDL_UpdateScaleFactors)>(
        "_Z23TIDL_UpdateScaleFactorsP18sTIDL_OrgNetwork_tiillP18tidl_import_config");
    auto& layer = net->TIDLPCLayers[index];
    const auto* name = reinterpret_cast<const char*>(layer.outDataNames[0]);
    if (is_lift_projection(name)) {
        const auto* input = output_by_id(net, layer.inData[0].dataId);
        auto& output = layer.outData[0];
        require(update_stats == 0 && layer.layerType == TIDL_ConvolutionLayer && layer.numInBufs == 1 &&
                layer.numOutBufs == 1 && input && input->elementType == TIDL_SignedChar &&
                input->tensorZeroPoint == 0 && std::isfinite(input->tensorScale) &&
                input->tensorScale > 0 &&
                (output.elementType == TIDL_SignedChar || output.elementType == TIDL_SignedShort),
                "unexpected signed lift projection quantization contract");
        // The ONNX projection is an identity convolution used to materialize
        // the packed layout. Carry both endpoints of the source INT8 domain.
        const float maximum = 127.0f / input->tensorScale;
        output.minTensorValue = -maximum;
        output.maxTensorValue = maximum;
        quantize(net, index, update_stats, acc_min, acc_max, config);
        const float ratio = output.tensorScale / input->tensorScale;
        int exponent = 0;
        const float mantissa = std::frexp(ratio, &exponent);
        const bool same_scale = std::abs(ratio - 1.0f) <= 1e-5f;
        const bool widened = output.elementType == TIDL_SignedShort && ratio >= 1.0f &&
                             ratio <= 256.0f && std::abs(mantissa - 0.5f) <= 1e-5f;
        require(output.tensorZeroPoint == 0 && (same_scale || widened),
                "SDK changed the lift projection range or rounding precision");
        std::printf("RayBEV lift projection %s uses source scale %.9g\n", name, output.tensorScale);
        return;
    }
    const auto& factors = lift_range_factors();
    const auto factor = factors.empty() ? factors.end() : factors.find(name);
    if (factor != factors.end()) {
        auto& output = layer.outData[0];
        require(update_stats == 0 && output.elementType == TIDL_SignedShort,
                "lift accumulation range preservation requires signed INT16");
        // The interpolation is a normalized weighted sum. Leave room for the
        // fixed-point weight maps and the small static geometry channels.
        const float limit = std::max(1.0f, 1.1f * factor->second * projection_source_range(net));
        output.minTensorValue = std::min(output.minTensorValue, -limit);
        output.maxTensorValue = std::max(output.maxTensorValue, limit);
        quantize(net, index, update_stats, acc_min, acc_max, config);
        require(output.tensorScale > 0 && output.tensorZeroPoint == 0 &&
                32767.0f / output.tensorScale >= limit * 0.999f,
                "SDK clipped the requested lift accumulation range");
        std::printf("RayBEV lift accumulation %s preserves at least +/-%.6g\n", name, limit);
        return;
    }
    quantize(net, index, update_stats, acc_min, acc_max, config);
}

void TIDL_subgraphImport(onnxRtParams_t* params, TIDL_OnnxrtEPData* options,
                         void* graph, char* name, int frame) {
    static const auto import = sdk_function<decltype(&TIDL_subgraphImport)>(
        "_Z19TIDL_subgraphImportP14onnxRtParams_tP17TIDL_OnnxrtEPDataPvPci");
    const char* count = std::getenv("RAYBEV_NEAR24_REPLAY_FRAMES");
    if (count) {
        require(frame == 1, "calibration replay expects one invocation");
        frame = replay_frames(count);
        replaying_raw_inputs = true;
    }
    import(params, options, graph, name, frame);
    replaying_raw_inputs = false;
}

void TIDL_writeQuantizedInput(onnxRtParams_t* params, char* path, int start,
                              int bits, int inference_mode, float** factors) {
    static const auto write = sdk_function<decltype(&TIDL_writeQuantizedInput)>(
        "_Z24TIDL_writeQuantizedInputP14onnxRtParams_tPciiiPPf");
    if (replaying_raw_inputs) {
        const char* source = std::getenv("RAYBEV_NEAR24_REPLAY_RAW");
        const int frames = replay_frames(std::getenv("RAYBEV_NEAR24_REPLAY_FRAMES"));
        require(source && start == 0, "expected a verified raw calibration prefix");
        try {
            const auto size = std::filesystem::file_size(source);
            require(size > 0 && size % frames == 0, "invalid raw calibration size");
            std::filesystem::copy_file(source, path);
            std::filesystem::resize_file(path, size - size / frames);
        } catch (const std::filesystem::filesystem_error& error) {
            require(false, error.what());
        }
        std::printf("RayBEV replayed %d verified calibration frames\n", frames - 1);
        replaying_raw_inputs = false;
    }
    write(params, path, start, bits, inference_mode, factors);
}
