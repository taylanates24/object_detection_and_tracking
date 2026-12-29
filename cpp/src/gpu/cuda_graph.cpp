#include "gpu/cuda_graph.h"

#include "gpu/cuda_status.h"

CudaGraph::Graph CudaGraph::captured(cudaStream_t stream,
                                     const std::function<void()>& work) {
    // the mode that TensorRT uses in its example of the capture of an engine
    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    cudaGraph_t graph = nullptr;
    try {
        work();
    } catch (...) {
        // the stream has to leave the capture
        static_cast<void>(cudaStreamEndCapture(stream, &graph));
        const Graph unused(graph);
        throw;
    }
    const cudaError_t status = cudaStreamEndCapture(stream, &graph);
    Graph owned(graph);
    check_cuda(status);
    return owned;
}

CudaGraph::CudaGraph(cudaStream_t stream, const std::function<void()>& work)
    : stream_(stream), graph_(captured(stream, work)) {
    cudaGraphExec_t instance = nullptr;
    check_cuda(cudaGraphInstantiate(&instance, graph_.get(), 0));
    instance_.reset(instance);
}

void CudaGraph::launch() const {
    check_cuda(cudaGraphLaunch(instance_.get(), stream_));
}
