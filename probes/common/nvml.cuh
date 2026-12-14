// probes/common/nvml.cuh -- THE CARD'S OWN REPORTED SM CLOCK (docs/specs/probes/clocks.md#light-load): NVML's SM clock sampled
// while a timed launch runs, written beside the probe's own reading (a CTA's `clock64()` over its `globaltimer`) for each count
// of a sweep, so a light load's clock reading is judged against a clock the probe did not measure itself. NVML is opened by
// `dlopen` at run time (`libnvidia-ml.so.1`: the driver's, on WSL the `lib/wsl/lib` one the loader finds), so a program
// builds and runs where it is absent: it samples nothing, and writes no reading. The card is NVML's by its PCI bus id, the one
// CUDA names for its device (`cudaDeviceGetPCIBusId`): NVML ignores `CUDA_VISIBLE_DEVICES` (a worker's pin of a step to its card
// by uuid), so its index 0 may be another card of the machine's; a card whose bus id NVML does not know samples nothing.
#pragma once
#include <dlfcn.h>

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

namespace probes {

//: a sampler of the SM clock (MHz) of CUDA's device `device` (NVML's by its PCI bus id), one reading about every millisecond
//: between `start` and `stop`
class NvmlClock {
 public:
  explicit NvmlClock(int device = 0) {
    char bus[64] = {};
    if (cudaDeviceGetPCIBusId(bus, sizeof bus, device) != cudaSuccess) return;
    lib_ = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib_) return;
    using Init = int (*)();
    using At = int (*)(const char*, void**);
    const auto init = reinterpret_cast<Init>(dlsym(lib_, "nvmlInit_v2"));
    const auto at = reinterpret_cast<At>(dlsym(lib_, "nvmlDeviceGetHandleByPciBusId_v2"));
    clock_ = reinterpret_cast<Get>(dlsym(lib_, "nvmlDeviceGetClockInfo"));
    if (!init || !at || !clock_ || init() != 0 || at(bus, &handle_) != 0) clock_ = nullptr;
  }
  NvmlClock(const NvmlClock&) = delete;
  NvmlClock& operator=(const NvmlClock&) = delete;
  ~NvmlClock() {
    stop();
    if (lib_) dlclose(lib_);
  }
  bool available() const { return clock_ != nullptr; }

  //: begin sampling (the readings so far dropped)
  void start() {
    stop();
    if (!clock_) return;
    mhz_.clear();
    running_ = true;
    thread_ = std::thread([this] {
      while (running_) {
        unsigned mhz = 0;
        if (clock_(handle_, kSm, &mhz) == 0) mhz_.push_back(mhz);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    });
  }

  //: stop sampling: the MEAN of the readings (MHz), 0 where none was taken
  double stop() {
    running_ = false;
    if (thread_.joinable()) thread_.join();
    double sum = 0;
    for (unsigned m : mhz_) sum += m;
    const double mean = mhz_.empty() ? 0.0 : sum / static_cast<double>(mhz_.size());
    mhz_.clear();
    return mean;
  }

 private:
  using Get = int (*)(void*, int, unsigned*);
  static constexpr int kSm = 1;  // NVML_CLOCK_SM
  void* lib_ = nullptr;
  void* handle_ = nullptr;
  Get clock_ = nullptr;
  std::atomic<bool> running_{false};
  std::thread thread_;
  std::vector<unsigned> mhz_;
};

}  // namespace probes
