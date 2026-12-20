"""Two-GPU Windows CUDA transfer probe. Run under the workstation GPU guard.

Measures completed, isolated transfers. Peer API success alone does not imply
direct VRAM access. The pinned ring uses the same event ordering as BulkHandoff.
"""
import ctypes as ct
import os
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter_ns

MIB = 1 << 20
CAPACITY = 48 * MIB
ptr = ct.c_void_p


def check(status):
    if status:
        raise RuntimeError(cuda.cudaGetErrorString(status).decode())


def run(src, dst):
    peer = ct.c_int()
    check(cuda.cudaDeviceCanAccessPeer(ct.byref(peer), src, dst))
    print(f"{src} -> {dst} cudaDeviceCanAccessPeer={peer.value}", flush=True)

    def bind(device):
        check(cuda.cudaSetDevice(device))

    def release(device, destroy, obj):
        bind(device)
        check(destroy(obj))

    def make(device, create, destroy, arg):
        bind(device)
        obj = ptr()
        check(create(ct.byref(obj), arg))
        scope.callback(release, device, destroy, obj)
        return obj

    with ExitStack() as scope:
        a, b = [make(i, cuda.cudaMalloc, cuda.cudaFree, CAPACITY) for i in (src, dst)]
        tx, rx = [make(i, cuda.cudaStreamCreateWithFlags, cuda.cudaStreamDestroy, 1)
                  for i in (src, dst)]
        ring = make(src, cuda.cudaMallocHost, cuda.cudaFreeHost, CAPACITY)
        ready, used = [[make(i, cuda.cudaEventCreateWithFlags, cuda.cudaEventDestroy, 2)
                        for _ in range(2)] for i in (src, dst)]
        source = os.urandom(CAPACITY)
        host = ct.create_string_buffer(CAPACITY)
        bind(src)
        if peer.value:
            check(cuda.cudaDeviceEnablePeerAccess(dst, 0))
            scope.callback(release, src, cuda.cudaDeviceDisablePeerAccess, dst)
        check(cuda.cudaMemcpy(a, source, CAPACITY, 1))
        check(cuda.cudaDeviceSynchronize())

        def transfer(n, piece):
            if not piece:
                bind(src)
                check(cuda.cudaMemcpyPeerAsync(b, dst, a, src, n, tx))
                check(cuda.cudaStreamSynchronize(tx))
                return
            for j, offset in enumerate(range(0, n, piece)):
                size = min(piece, n - offset)
                slot = j % 2
                buf = ptr(ring.value + slot * piece)
                bind(src)
                if j >= 2:
                    check(cuda.cudaStreamWaitEvent(tx, used[slot], 0))
                check(cuda.cudaMemcpyAsync(buf, ptr(a.value + offset), size, 2, tx))
                check(cuda.cudaEventRecord(ready[slot], tx))
                bind(dst)
                check(cuda.cudaStreamWaitEvent(rx, ready[slot], 0))
                check(cuda.cudaMemcpyAsync(ptr(b.value + offset), buf, size, 1, rx))
                check(cuda.cudaEventRecord(used[slot], rx))
            check(cuda.cudaStreamSynchronize(rx))

        for n in (81920, 6 * MIB + 34, CAPACITY):
            modes = [0, MIB, 2 * MIB, 4 * MIB, CAPACITY] if n > MIB else [0, MIB]
            times = {m: [] for m in modes}
            for repeat in range(8):
                for piece in (modes if repeat % 2 == 0 else reversed(modes)):
                    bind(dst)
                    check(cuda.cudaMemsetAsync(b, 0, n, rx))
                    check(cuda.cudaStreamSynchronize(rx))
                    t = perf_counter_ns()
                    transfer(n, piece)
                    elapsed = perf_counter_ns() - t
                    bind(dst)
                    check(cuda.cudaMemcpy(host, b, n, 2))
                    if ct.string_at(host, n) != source[:n]:
                        raise ValueError(f"{src}->{dst}: mismatch at {n=} {piece=}")
                    if repeat:
                        times[piece].append(elapsed)
            for piece, samples in times.items():
                ns = median(samples)
                label = "peer-api" if not piece else f"pinned-{piece // MIB}MiB"
                print(f"{n:9} B {label:14} {ns / 1000:10.1f} us {n / ns * 1e9 / 2**30:.3f} GiB/s")


if __name__ == "__main__":
    if os.getenv("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("Set CUDA_DEVICE_ORDER=PCI_BUS_ID in the GPU guard")
    cuda = ct.WinDLL(str(Path(os.environ["CUDA_PATH"]) / "bin/x64/cudart64_13.dll"))
    cuda.cudaGetErrorString.restype = ct.c_char_p
    run(0, 1)
    run(1, 0)
    print("All payloads matched.")
