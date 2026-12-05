#!/usr/bin/env python3
"""Internal run NVML-free VRAM poller: cuMemGetInfo every 250 ms on CUDA device 0 (CUDA_VISIBLE_DEVICES=0, PCI order).
Writes mono_ns,used_mib,free_mib,total_mib. Runs until SIGTERM. The first row is taken before the engine boots."""
import ctypes, signal, sys, time
out = open(sys.argv[1], "w", buffering=1)
cu = ctypes.CDLL("libcuda.so.1")
assert cu.cuInit(0) == 0
dev = ctypes.c_int(); assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
ctx = ctypes.c_void_p(); assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
stop = False
def _term(*_):
    global stop
    stop = True
signal.signal(signal.SIGTERM, _term)
free, total = ctypes.c_size_t(), ctypes.c_size_t()
while not stop:
    if cu.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)) == 0:
        f, t = free.value / 1048576, total.value / 1048576
        out.write(f"{time.monotonic_ns()},{t - f:.1f},{f:.1f},{t:.1f}\n")
    time.sleep(0.25)
out.close()
