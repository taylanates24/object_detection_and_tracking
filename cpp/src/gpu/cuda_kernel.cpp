#include "gpu/cuda_kernel.h"

#include <nvrtc.h>

#include <cstddef>
#include <stdexcept>

#include "gpu/cuda_status.h"

namespace {

void check_nvrtc(nvrtcResult status) {
    if (status == NVRTC_SUCCESS) return;
    throw std::runtime_error(std::string("NVRTC failed: ") +
                             nvrtcGetErrorString(status));
}

class Program {
public:
    explicit Program(const std::string& source) {
        check_nvrtc(nvrtcCreateProgram(&program_, source.c_str(), nullptr, 0, nullptr,
                                       nullptr));
    }
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;
    ~Program() { static_cast<void>(nvrtcDestroyProgram(&program_)); }

    // Returns the code for the GPU.
    std::vector<char> compile(const std::vector<std::string>& options) const {
        std::vector<const char*> texts;
        texts.reserve(options.size());
        for (const std::string& option : options) texts.push_back(option.c_str());
        const nvrtcResult status =
            nvrtcCompileProgram(program_, static_cast<int>(texts.size()), texts.data());
        if (status != NVRTC_SUCCESS) {
            throw std::runtime_error(std::string("The kernel does not compile: ") +
                                     nvrtcGetErrorString(status) + "\n" + messages());
        }
        std::size_t size = 0;
        check_nvrtc(nvrtcGetCUBINSize(program_, &size));
        std::vector<char> code(size);
        check_nvrtc(nvrtcGetCUBIN(program_, code.data()));
        return code;
    }

private:
    std::string messages() const {
        std::size_t size = 0;  // with the zero at the end
        check_nvrtc(nvrtcGetProgramLogSize(program_, &size));
        std::string text(size, '\0');
        if (size == 0) return text;
        check_nvrtc(nvrtcGetProgramLog(program_, text.data()));
        text.pop_back();
        return text;
    }

    nvrtcProgram program_ = nullptr;
};

// The option for the GPU in use, such as sm_89. With it NVRTC gives finished code.
std::string architecture() {
    int device = 0;
    int major = 0;
    int minor = 0;
    check_cuda(cudaGetDevice(&device));
    check_cuda(
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    check_cuda(
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    return "--gpu-architecture=sm_" + std::to_string(major) + std::to_string(minor);
}

}  // namespace

CudaKernel::CudaKernel(const std::string& source, const std::string& name,
                       const std::vector<std::string>& options) {
    std::vector<std::string> all = options;
    all.push_back(architecture());
    const std::vector<char> code = Program(source).compile(all);
    cudaLibrary_t library = nullptr;
    check_cuda(cudaLibraryLoadData(&library, code.data(), nullptr, nullptr, 0, nullptr,
                                   nullptr, 0));
    library_.reset(library);
    check_cuda(cudaLibraryGetKernel(&kernel_, library, name.c_str()));
}

void CudaKernel::queue(cudaStream_t stream, dim3 blocks, dim3 threads,
                       void** arguments) const {
    check_cuda(cudaLaunchKernel(kernel_, blocks, threads, arguments, 0, stream));
}
