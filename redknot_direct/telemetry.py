"""Measure request-wave NVML GPM utilization and device/PyTorch peak memory."""
import math
from threading import Event, Thread
import pynvml as nv
import torch

METRICS = {"graphics_busy": 1, "sm_active": 2, "dram": 10, "nvlink_rx": 60, "nvlink_tx": 61}


class Meter:
    def __init__(self):
        nv.nvmlInit()
        uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
        self.handle = nv.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else "GPU-" + uuid)
        self.samples = []
        if nv.nvmlGpmQueryDeviceSupport(self.handle).isSupportedDevice:
            self.samples = [nv.nvmlGpmSampleAlloc() for _ in range(2)]

    def start(self):
        self.stop = Event()
        torch.cuda.reset_peak_memory_stats()
        self.peak = nv.nvmlDeviceGetMemoryInfo(self.handle).used

        def poll():
            while not self.stop.wait(0.05):
                self.peak = max(self.peak, nv.nvmlDeviceGetMemoryInfo(self.handle).used)

        self.poller = Thread(target=poll, daemon=True)
        self.poller.start()
        if self.samples:
            nv.nvmlGpmSampleGet(self.handle, self.samples[0])

    def finish(self):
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
            gpm=values or None,
            device_used_peak_sampled_bytes=max(self.peak, nv.nvmlDeviceGetMemoryInfo(self.handle).used),
            sampling_interval_ms=50,
            torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )

    def close(self):
        if hasattr(self, "stop"):
            self.stop.set()
            self.poller.join()
        for sample in self.samples:
            nv.nvmlGpmSampleFree(sample)
        nv.nvmlShutdown()
