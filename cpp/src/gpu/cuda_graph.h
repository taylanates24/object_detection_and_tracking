// Work of the GPU on a stream that is queued again in one piece, as
// motkit/detection/cuda_graph.py does. A graph holds addresses and arguments as they
// were when it was captured, so it is right only while those stay.
#pragma once

#include <cuda_runtime_api.h>

#include <functional>
#include <memory>
#include <type_traits>

#include "gpu/cuda_memory.h"

class CudaGraph {
public:
    // Captures what `work` queues on the stream; nothing of it runs. `work` must not
    // wait for the GPU. Throws a CudaError if it cannot be captured, and what `work`
    // throws; the stream can be used afterwards.
    CudaGraph(cudaStream_t stream, const std::function<void()>& work);

    void launch() const;  // queues the work on the stream

private:
    using Graph =
        std::unique_ptr<std::remove_pointer_t<cudaGraph_t>, GiveBack<cudaGraphDestroy>>;
    using Instance = std::unique_ptr<std::remove_pointer_t<cudaGraphExec_t>,
                                     GiveBack<cudaGraphExecDestroy>>;

    static Graph captured(cudaStream_t stream, const std::function<void()>& work);

    cudaStream_t stream_;
    Graph graph_;
    Instance instance_;
};
