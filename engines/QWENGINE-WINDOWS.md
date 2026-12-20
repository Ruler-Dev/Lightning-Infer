# Qwengine for Windows

This directory contains the [standalone engine](qwengine/) used for Qwen4-35B-A3B in Plancia. Its private CMake project has its own CUDA toolkit, executable and tests. The main Lightning Infer build does not traverse it.

## Source and notices

The snapshot is based on [satellitedown/qwengine at 40c0f48](https://github.com/satellitedown/qwengine/tree/40c0f48d412d5ba582bab9be8947e54bb14d8a61) with Windows changes from the local dual-gpu branch through e5d752687850020aa662e78ad7ab3d830af9da15. Keep its [Apache 2.0 license](qwengine/LICENSE), [notices](qwengine/NOTICE) and third-party licenses with the code. Model packs and CUDA runtime binaries are separate downloads.

The Windows fork changes these components.

- Image processing compiles under MSVC without dlfcn. WebP decoding is unavailable on Windows.
- The benchmark runner can export generated IDs with `--dump-tokens`.
- GPU placement can move DFlash2 and the vision tower off the target GPU with `--drafter-device` and `--vision-device`. This is independent of request concurrency.
- `QWENGINE_MEM_TRACE` enables load diagnostics and a free-memory report at shutdown.

## Build and serve

From this repository root, in PowerShell with Python 3.10+ and Visual Studio 2022 Build Tools with Desktop development with C++ installed, use the included toolchain bootstrap. It downloads dependencies under the standalone project. The example architecture is for Blackwell SM 120a.

```powershell
Set-Location engines/qwengine
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/windows/setup-toolchain.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File ../build-qwengine.ps1 -Arch 120a
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
./build/apps/qwengine-serve.exe --model-dir C:/AI/models/qwen4-35b-a3b-nvfp4 --dflash-dir C:/AI/models/qwen4-35b-a3b-nvfp4/dflash2 --device 0 --drafter-device 1 --vision-device 1 --kv k8v4 --ctx 344064 --prefill-chunk 512 --spec auto --model-id qwen4-35b-a3b --host 127.0.0.1 --port 8891 --max-pending 16 --pending-timeout-ms 3600000
```

Adjust paths, GPU IDs and context to fit your hardware. Use the server directly or point the Plancia preset at the executable. Stop the standalone server before asking Plancia to load another engine on the same port.

Qwengine admits one active generation. A FIFO queue holds up to 16 additional requests in the example. An extra request over that capacity can receive HTTP 429. Each agent should send its own conversation history. The queue timeout does not override shorter deadlines in clients.
