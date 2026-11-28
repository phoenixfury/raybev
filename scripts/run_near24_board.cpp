// SDK 9.1 native TIDL smoke runner. The compiled graph has no CPU fallback.
#include "itidl_rt.h"
#include "itidl_ti.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;

static void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

template<typename T>
static std::vector<T> read_file(const fs::path& path) {
    const auto bytes = fs::file_size(path);
    require(bytes > 0 && bytes % sizeof(T) == 0 &&
            bytes <= std::numeric_limits<int32_t>::max(), "Invalid size: " + path.string());
    std::vector<T> values(bytes / sizeof(T));
    std::ifstream stream(path, std::ios::binary);
    require(bool(stream.read(reinterpret_cast<char*>(values.data()), bytes)), "Cannot read " + path.string());
    return values;
}

static const std::array<std::string, 4> input_names = {"image_F", "image_R", "image_SL", "image_SR"};
static const std::array<std::string, 8> output_names = {"cls", "off", "z", "dim", "axis", "qual", "front", "obj"};
static const std::array<int, 8> channels = {6, 2, 1, 3, 2, 1, 2, 1};

struct Graph {
    void* handle = nullptr;
    ~Graph() { if (handle) TIDLRT_delete(handle); }
};

static void bind_tensor(sTIDLRT_Tensor_t& tensor, const std::string& name, float* data) {
    require(TIDLRT_setTensorDefault(&tensor) == 0, "TIDL tensor setup failed");
    std::strcpy(reinterpret_cast<char*>(tensor.name), name.c_str());
    tensor.layout = TIDLRT_LT_NCHW;
    tensor.elementType = TIDLRT_Float32;
    tensor.ptr = data;
}

int main(int argc, char** argv) try {
    require(argc >= 9, "Usage: benchmark NET IO NEW_OUTPUT CORE ITERATIONS WARMUP BEV_HW FRAME_DIR...");
    const fs::path output = argv[3];
    const int core = std::stoi(argv[4]), iterations = std::stoi(argv[5]);
    const int warmup = std::stoi(argv[6]), hw = std::stoi(argv[7]);
    require(core >= 1 && core <= 4 && iterations > 0 && warmup >= 0 && (hw == 192 || hw == 240),
            "Invalid core, iteration count, or BEV shape");
    auto network = read_file<uint8_t>(argv[1]);
    auto binding = read_file<uint8_t>(argv[2]);
    require(binding.size() == sizeof(sTIDL_IOBufDesc_t), "SDK 9.1 I/O binding size mismatch");
    sTIDL_IOBufDesc_t io{};
    std::memcpy(&io, binding.data(), sizeof(io));
    require(io.numInputBuf == 4 && io.numOutputBuf == 8 && io.inferenceMode == TIDL_inferenceModeDefault,
            "Expected one single-core near24 I/O binding");

    std::array<std::string, 4> camera_order;
    std::array<std::string, 8> output_order;
    std::array<std::vector<float>, 8> out_data;
    std::array<sTIDLRT_Tensor_t, 8> out_tensors{};
    std::array<sTIDLRT_Tensor_t*, 8> outputs{};
    for (size_t i = 0; i < camera_order.size(); ++i) {
        camera_order[i] = reinterpret_cast<const char*>(io.inDataName[i]);
        require(std::count(input_names.begin(), input_names.end(), camera_order[i]) == 1 &&
                io.inNumChannels[i] == 3 && io.inWidth[i] == 800 && io.inHeight[i] == 640 &&
                io.inNumBatches[i] == 1, "Unexpected input binding");
    }
    for (size_t i = 0; i < output_order.size(); ++i) {
        output_order[i] = reinterpret_cast<const char*>(io.outDataName[i]);
        const auto name = std::find(output_names.begin(), output_names.end(), output_order[i]);
        require(name != output_names.end() && io.outNumChannels[i] == channels[name-output_names.begin()] &&
                io.outHeight[i] == hw && io.outWidth[i] == hw && io.outNumBatches[i] == 1,
                "Unexpected output binding");
        out_data[i].resize(io.outNumChannels[i]*hw*hw);
        bind_tensor(out_tensors[i], output_order[i], out_data[i].data());
        outputs[i] = &out_tensors[i];
    }

    require(fs::create_directory(output), "Choose a new output directory");
    sTIDLRT_PerfStats_t stats{};
    sTIDLRT_Params_t params{};
    require(TIDLRT_setParamsDefault(&params) == 0, "SDK default configuration failed");
    params.netPtr = network.data();
    params.net_capacity = static_cast<int32_t>(network.size());
    params.ioBufDescPtr = binding.data();
    params.io_capacity = static_cast<int32_t>(binding.size());
    params.stats = &stats;
    params.coreNum = core;
    params.coreStartIdx = 1;
    Graph graph;
    std::cout << "Creating native TIDL graph on C7x " << core << std::endl;
    require(TIDLRT_create(&params, &graph.handle) == 0 && graph.handle, "TIDL graph creation failed");
    std::cout << "Native TIDL graph created" << std::endl;

    std::vector<double> timings;
    std::ofstream csv(output / "timings.csv");
    csv << "frame,iteration,network_ms\n";
    for (int frame = 8; frame < argc; ++frame) {
        const fs::path frame_dir = argv[frame];
        std::array<std::vector<float>, 4> frame_data;
        std::array<sTIDLRT_Tensor_t, 4> in_tensors{};
        std::array<sTIDLRT_Tensor_t*, 4> inputs{};
        for (size_t i = 0; i < inputs.size(); ++i) {
            frame_data[i] = read_file<float>(frame_dir / (camera_order[i] + ".bin"));
            require(frame_data[i].size() == 3*640*800, "Invalid camera tensor size");
            bind_tensor(in_tensors[i], camera_order[i], frame_data[i].data());
            inputs[i] = &in_tensors[i];
        }
        const std::string id = frame_dir.filename().string();
        for (int i = -(frame == 8 ? warmup : 0); i < iterations; ++i) {
            for (auto& buffer : out_data)
                std::fill(buffer.begin(), buffer.end(), std::numeric_limits<float>::quiet_NaN());
            const auto start = std::chrono::steady_clock::now();
            require(TIDLRT_invoke(graph.handle, inputs.data(), outputs.data()) == 0, "C7x inference failed");
            const auto elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now()-start).count();
            for (size_t j = 0; j < out_data.size(); ++j) {
                const auto& values = out_data[j];
                require(std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); }) &&
                        std::any_of(values.begin(), values.end(), [](float value) { return value != 0.; }),
                        "Nonfinite or empty output " + output_order[j]);
            }
            if (i >= 0) {
                timings.push_back(elapsed);
                csv << id << ',' << i+1 << ',' << elapsed << '\n';
                std::cout << "Inference returned " << id << " network_ms=" << elapsed << std::endl;
            }
        }
        require(fs::create_directory(output / id), "Cannot create frame output directory");
        for (size_t i = 0; i < outputs.size(); ++i) {
            const auto& data = out_data[i];
            std::ofstream stream(output / id / (output_order[i] + ".bin"), std::ios::binary);
            stream.write(reinterpret_cast<const char*>(data.data()), data.size()*sizeof(float));
            require(bool(stream), "Cannot write output tensor");
        }
    }
    require(TIDLRT_delete(graph.handle) == 0, "TIDL graph release failed");
    graph.handle = nullptr;
    std::sort(timings.begin(), timings.end());
    const double mean = std::accumulate(timings.begin(), timings.end(), 0.)/timings.size();
    const double p95 = timings[static_cast<size_t>(std::ceil(.95*timings.size()))-1];
    std::ofstream summary(output / "summary.json");
    summary << "{\"native_tidl\":true,\"core\":" << core << ",\"frames\":" << argc-8
            << ",\"iterations_per_frame\":" << iterations << ",\"mean_ms\":" << mean
            << ",\"p95_ms\":" << p95 << ",\"accuracy_qualified\":false}\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "ERROR: " << error.what() << '\n';
    return 1;
}
