// Read SDK 9.1 network and allocation metadata. This tool never executes the graph.
#include "gc.h"
#include <cstdio>
#include <memory>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    auto close = [](FILE* stream) { std::fclose(stream); };
    auto file = std::unique_ptr<FILE, decltype(close)>(std::fopen(argv[1], "rb"), close);
    if (!file || std::fseek(file.get(), 0, SEEK_END) != 0) return 2;
    long size = std::ftell(file.get());
    std::rewind(file.get());
    auto network = std::make_unique<sTIDL_Network_t>();
    if (std::fread(network.get(), sizeof(*network), 1, file.get()) != 1 ||
        network->netVersion != TIDL_NET_VERSION || network->numLayers <= 0 ||
        network->numLayers > TIDL_NUM_MAX_LAYERS || network->isQuantStatsAvailable != 1 ||
        !network->dataFlowInfo) return 2;
    long offset = network->graphCompilerInfoOffset;
    auto compiler = std::make_unique<sGraphCompilerOutArgs_t>();
    if (offset <= 0 || offset > size - static_cast<long>(sizeof(*compiler)) ||
        std::fseek(file.get(), offset, SEEK_SET) != 0 ||
        std::fread(compiler.get(), sizeof(*compiler), 1, file.get()) != 1) return 2;
    std::printf("{\"sdk_network_version\": %d, \"cores\": [", network->netVersion);
    for (int i = 0; i < MAX_CORES; ++i) {
        const auto& memory = compiler->gcOut[i].memoryRequirementPerCore;
        std::printf("%s{\"core\":%d,\"scratch\":%d,\"persistent\":%d}",
                    i ? "," : "", i + 1, memory[DDR], memory[DDR_PERSIST]);
    }
    std::printf("],\"layers\":[");
    for (int i = 0; i < network->numLayers; ++i) {
        const auto& layer = network->TIDLLayers[i];
        const auto& output = layer.outData;
        std::printf("%s{\"id\":%d,\"type\":%d,\"output\":%d,\"element_type\":%d,\"inputs\":[",
                    i ? "," : "", i, layer.layerType, output.dataId, output.elementType);
        for (int j = 0; j < layer.numInBufs; ++j)
            std::printf("%s%d", j ? "," : "", layer.inData[j]);
        std::printf("],\"dims\":[");
        for (int j = 0; j < TIDL_DIM_MAX; ++j)
            std::printf("%s%d", j ? "," : "", output.dimValues[j]);
        std::printf("],\"pitch\":[");
        for (int j = 0; j < TIDL_DIM_MAX - 1; ++j)
            std::printf("%s%d", j ? "," : "", output.pitch[j]);
        std::printf("],\"pad\":[%d,%d],\"scale\":%.9g,\"zero_point\":%d,"
                    "\"nonnegative_clip\":%s,\"plain_copy\":%s}",
                    output.padH, output.padW,
                    static_cast<double>(output.tensorScale), static_cast<int>(output.tensorZeroPoint),
                    layer.layerType == TIDL_EltWiseLayer && layer.actParams.actType == TIDL_Clip &&
                    layer.actParams.clipMin >= 0 ? "true" : "false",
                    layer.layerType == TIDL_DataConvertLayer &&
                    layer.layerParams.dataConvertParams.type == 2 &&
                    layer.layerParams.dataConvertParams.layout == 0 &&
                    layer.layerParams.dataConvertParams.outLayout == 0 ? "true" : "false");
    }
    std::printf("]}\n");
}
