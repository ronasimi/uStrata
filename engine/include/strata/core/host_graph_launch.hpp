#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <functional>
#include <thread>
#include <utility>

namespace strata::core {

// Launches a CUDA/HIP graph either synchronously on the calling thread or on a helper thread so the caller
// can service CPU doorbells while an instrumented/backpressured launch is still in flight.
class HostGraphLaunch {
public:
    HostGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream, int device, bool threaded,
                    std::function<void()> release)
        : stream_(stream), threaded_(threaded), release_(std::move(release)) {
        if (!threaded_) {
            status_ = cudaGraphLaunch(exec, stream_);
            finished_ = true;
            return;
        }
        worker_ = std::thread([this, exec, stream, device] {
            cudaError_t err = cudaSetDevice(device);
            if (err == cudaSuccess) err = cudaGraphLaunch(exec, stream);
            launch_err_.store(err, std::memory_order_release);
        });
    }

    ~HostGraphLaunch() {
        if (!finished_) {
            if (release_) release_();
            (void) finish();
        }
    }

    HostGraphLaunch(const HostGraphLaunch&) = delete;
    HostGraphLaunch& operator=(const HostGraphLaunch&) = delete;
    HostGraphLaunch(HostGraphLaunch&&) = delete;
    HostGraphLaunch& operator=(HostGraphLaunch&&) = delete;

    cudaError_t status() const { return status_; }

    cudaError_t query() const {
        if (threaded_ && !finished_) return cudaErrorNotReady;
        return cudaStreamQuery(stream_);
    }

    cudaError_t finish() {
        if (finished_) return status_;
        finished_ = true;
        if (worker_.joinable()) worker_.join();
        status_ = launch_err_.load(std::memory_order_acquire);
        return status_;
    }

private:
    cudaStream_t stream_ = nullptr;
    bool threaded_ = false;
    bool finished_ = false;
    cudaError_t status_ = cudaSuccess;
    std::atomic<cudaError_t> launch_err_{cudaSuccess};
    std::function<void()> release_;
    std::thread worker_;
};

}  // namespace strata::core
