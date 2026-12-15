"""Measure request-wave device peak memory and NVML GPM utilization (CUDA or Ascend NPU)."""
import math
from threading import Event, Thread
from .device_backend import is_npu, mem_get_info

METRICS = {"graphics_busy": 1, "sm_active": 2, "dram": 10, "nvlink_rx": 60, "nvlink_tx": 61}


class NpuMeter:
    """Ascend NPU memory poller emitting the same telemetry schema as NvmlMeter."""

    def __init__(self, *, torch_module=None, device=None, interval_s=0.05):
        if torch_module is None:
            import torch as torch_module
        self.t = torch_module
        self.interval_s = interval_s
        if device is None and hasattr(self.t, "npu"):
            device = self.t.npu.current_device()
        self.device = device
        self.peak = 0
        self.stop = None
        self.poller = None

    def _used_bytes(self):
        free_b, total_b = mem_get_info(self.device, self.t)
        return int(total_b - free_b)

    def start(self):
        self.stop = Event()
        if hasattr(self.t, "npu") and hasattr(self.t.npu, "reset_peak_memory_stats"):
            self.t.npu.reset_peak_memory_stats(self.device)
        else:
            self.t.cuda.reset_peak_memory_stats()
        self.peak = self._used_bytes()

        def poll():
            while not self.stop.wait(self.interval_s):
                self.peak = max(self.peak, self._used_bytes())

        self.poller = Thread(target=poll, daemon=True)
        self.poller.start()

    def finish(self):
        if self.stop is not None:
            self.stop.set()
            self.poller.join()
            self.stop = None
            self.poller = None
        if hasattr(self.t, "npu") and hasattr(self.t.npu, "max_memory_allocated"):
            peak_alloc = int(self.t.npu.max_memory_allocated(self.device))
            peak_res = int(self.t.npu.max_memory_reserved(self.device))
        else:
            peak_alloc = int(self.t.cuda.max_memory_allocated())
            peak_res = int(self.t.cuda.max_memory_reserved())
        return dict(
            backend="ascend",
            gpm=None,
            device_used_peak_sampled_bytes=max(self.peak, self._used_bytes()),
            sampling_interval_ms=int(round(self.interval_s * 1000)),
            torch_peak_allocated_bytes=peak_alloc,
            torch_peak_reserved_bytes=peak_res,
        )

    def close(self):
        if self.stop is not None:
            self.stop.set()
            self.poller.join()
            self.stop = None
            self.poller = None


class NvmlMeter:
    """NVIDIA CUDA NVML GPM + HBM peak telemetry meter."""

    def __init__(self):
        import pynvml as nv
        import torch

        self.nv = nv
        self.t = torch
        nv.nvmlInit()
        uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
        self.handle = nv.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else "GPU-" + uuid)
        self.samples = []
        if nv.nvmlGpmQueryDeviceSupport(self.handle).isSupportedDevice:
            self.samples = [nv.nvmlGpmSampleAlloc() for _ in range(2)]

    def start(self):
        nv = self.nv
        self.stop = Event()
        self.t.cuda.reset_peak_memory_stats()
        self.peak = nv.nvmlDeviceGetMemoryInfo(self.handle).used

        def poll():
            while not self.stop.wait(0.05):
                self.peak = max(self.peak, nv.nvmlDeviceGetMemoryInfo(self.handle).used)

        self.poller = Thread(target=poll, daemon=True)
        self.poller.start()
        if self.samples:
            nv.nvmlGpmSampleGet(self.handle, self.samples[0])

    def finish(self):
        nv = self.nv
        values = {}
        if self.samples:
            nv.nvmlGpmSampleGet(self.handle, self.samples[1])
            m = nv.c_nvmlGpmMetricsGet_t()
            m.version = nv.NVML_GPM_METRICS_GET_VERSION
            m.numMetrics = len(METRICS)
            m.sample1, m.sample2 = self.samples
            for i, v in enumerate(METRICS.values()):
                m.metrics[i].metricId = v
            nv.nvmlGpmMetricsGet(m)
            for i, k in enumerate(METRICS):
                x = m.metrics[i]
                values[k] = dict(
                    value=x.value if x.nvmlReturn == 0 and math.isfinite(x.value) else None,
                    code=int(x.nvmlReturn),
                    unit=x.metricInfo.unit.decode() if x.metricInfo.unit else None,
                )
            busy = values["graphics_busy"]["value"]
            values["graphics_idle_percent"] = 100 - busy if busy is not None else None
        self.stop.set()
        self.poller.join()
        return dict(
            backend="cuda",
            gpm=values or None,
            device_used_peak_sampled_bytes=max(self.peak, nv.nvmlDeviceGetMemoryInfo(self.handle).used),
            sampling_interval_ms=50,
            torch_peak_allocated_bytes=self.t.cuda.max_memory_allocated(),
            torch_peak_reserved_bytes=self.t.cuda.max_memory_reserved(),
        )

    def close(self):
        if hasattr(self, "stop"):
            self.stop.set()
            self.poller.join()
        for sample in self.samples:
            self.nv.nvmlGpmSampleFree(sample)
        self.nv.nvmlShutdown()


def Meter():
    """Return the active accelerator telemetry meter (Ascend NPU or NVIDIA NVML)."""
    import torch

    return NpuMeter(torch_module=torch) if is_npu(torch) else NvmlMeter()
