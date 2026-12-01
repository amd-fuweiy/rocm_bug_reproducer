# RCCL broadcast hangs after a VMM IPC buffer is imported with Host access

An RCCL broadcast between two GPUs never completes after each GPU's peer process has imported a
HIP VMM buffer (PyTorch `expandable_segments:True`) through IPC with `hipMemSetAccess` granting
**Host** access. The same import with **Device**-only access works. The hang first appears with
ROCr commit [`048600644d`](https://github.com/ROCm/rocm-systems/commit/048600644d)
([PR #11380](https://github.com/ROCm/rocm-systems/pull/11380), "ROCM-30026 Select DRM agent for host
VMM in rocr ... fix set_access(cpu_agent) issue on imported handles"). It is still present on
`develop` at `4085cba101` (2026-11-30).

The reproducer needs no vLLM, Ray or model. It runs 4 processes on 2 GPUs, using PyTorch and a few
raw HIP calls through `ctypes`.

## Environment

| | |
|---|---|
| Image | `rocm/primus:v26.10` |
| ROCm | 10.3.0a20261111 (rocm-systems `bd1130f9f838`) |
| PyTorch | 2.16.0a0+rocm10.3.0a20261111 |
| GPU | 8x AMD Instinct MI350X (gfx950), full large BAR |
| Kernel | Linux 5.15.0-70-generic |

## How to run

```bash
docker run -it --rm --device /dev/kfd --device /dev/dri --group-add video \
  --ipc host --network host --shm-size 64g --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  -v $PWD:/repro -w /repro rocm/primus:v26.10 bash

# inside the container: every arm, checked against its expected verdict (about 4 minutes)
GPUS=5,6 bash run.sh

# or a single arm
python3 vmm_ipc_host_access_rccl_hang.py --gpus 5,6 --importer hip-host     # HANG
python3 vmm_ipc_host_access_rccl_hang.py --gpus 5,6 --importer hip-device   # PASS
```

Use two GPUs other than GPU 0; see "Root cause" for why. `--ipc host` is required: the importer
fetches the exporter's dmabuf fds with `pidfd_getfd`, which also needs ptrace permission on the
exporter.

## What the reproducer does

On each of the two GPUs:

- **exporter**: rank r of a 2-rank `torch.distributed` group on the `nccl` (RCCL) backend.
  1. Allocates two 1 GiB broadcast buffers and initializes the group.
  2. Allocates a 1 GiB buffer and exports it with `torch.multiprocessing.reductions.reduce_tensor`.
     With `expandable_segments:True` that buffer is a HIP VMM allocation, shared as dmabuf fds.
- **importer**: a separate process on the same GPU. It opens that buffer in one of three ways:

  | `--importer` | import path | `hipMemSetAccess` descriptors |
  |---|---|---|
  | `torch` | `rebuild_cuda_tensor` | `{Device, Host}` (what PyTorch does on ROCm ≥ 7.2) |
  | `hip-host` | `pidfd_getfd` → `hipMemImportFromShareableHandle` → `hipMemMap` | `{Device, Host}` |
  | `hip-device` | same raw HIP calls | `{Device}` |

Once both importers hold their buffer, rank 0 broadcasts 3 buckets of 1 GiB. After each bucket the
exporter copies it into the IPC buffer, and the importer copies it out.

Every process sees one GPU through `HIP_VISIBLE_DEVICES`, the way Ray launches workers. ROCr still
enumerates all 8 GPUs.

A process whose wait exceeds `--timeout` (30 s) exits 3. The driver prints `RESULT HANG` if any
process did, `RESULT FAIL` if any process crashed, and `RESULT PASS` otherwise.

## Expected result

Output of `run.sh` on the environment above:

```text
ok   want=PASS got=PASS         --expandable False --importer torch
ok   want=HANG got=HANG HANG    --expandable True --importer torch
ok   want=HANG got=HANG         --expandable True --importer hip-host
ok   want=PASS got=PASS PASS    --expandable True --importer hip-device
ok   want=PASS got=PASS PASS    --expandable True --importer hip-host --rocr-visible
```

| arm | result | meaning |
|---|---|---|
| `--expandable False` | PASS | the legacy `hipIpcMemHandle` path is unaffected |
| `--importer torch` | HANG | PyTorch's own import |
| `--importer hip-host` | HANG | raw HIP, `{Device, Host}` |
| `--importer hip-device` | PASS | the only change is dropping the Host descriptor |
| `--importer hip-host --rocr-visible` | PASS | importer runs with `ROCR_VISIBLE_DEVICES=<its GPU>` |

Measured failure rate over all runs: raw HIP `{Device, Host}` hung 7 of 7 runs, and the `torch`
arm hung 4 of 5. `run.sh` repeats arms accordingly.

A hanging run:

```text
[exporter0 ...  t= 11.06] both importers hold their buffer; broadcasting
[exporter1 ...  t= 11.06] both importers hold their buffer; broadcasting
[exporter1 ...  t= 41.06] HANG: broadcast + torch.cuda.synchronize did not return in 30s
[exporter0 ...  t= 41.06] HANG: broadcast + torch.cuda.synchronize did not return in 30s
RESULT HANG expandable_segments=True importer=hip-host rocr_visible=False gpus=5,6 ...
```

With `hip-device`, all 3 buckets arrive within about 0.7 s.

While it hangs, `py-spy dump --native` shows the exporters in
`rocr::core::BusyWaitSignal::WaitRelaxed` (libhsa-runtime64) under `torch.cuda.synchronize()`,
waiting for the RCCL broadcast kernel. `dmesg` shows no GPU page fault in that window.

## Conditions found necessary

Each of these was found by removing one thing from a hanging run. Removing it made the run pass.

- **The IPC import.** Without it, PASS.
- **Host access in `hipMemSetAccess`.** With Device only, PASS.
- **Two importers, on two GPUs, neither of them GPU 0.**
  - One exporter/importer pair: PASS.
  - Pairs on GPUs `0,5`: PASS. Only GPU 5's import is foreign, see below.
- **Large buffers on both sides.** These combinations HANG: IPC 1024 / broadcast 1024 MiB, and
  IPC 512 / broadcast 1024 MiB. These PASS: 1024/512, 1024/32, 32/1024, 256/256 and 128/128.
- **`expandable_segments:True` in the exporter.** Its setting in other processes does not matter.

These have no effect: `NCCL_P2P_DISABLE=1`, `HSA_ENABLE_SDMA=0`, `HSA_ENABLE_INTERRUPT=0`,
`NCCL_LOCAL_REGISTER=0`. Using cupy NCCL instead of `torch.distributed` also hangs.

## Root cause

`Runtime::MappedHandleAllowedAgent::EnableAccess` in
`projects/rocr-runtime/runtime/hsa-runtime/core/runtime/runtime.cpp`, added by `048600644d`:

```cpp
// For imported handles, we don't have a region/drm_owner
// we can import into first enabled gpu agent for getting an mmap_offset
if (!memHandle->drm_owner && memHandle->imported) {
  const auto& gpus = core::Runtime::runtime_singleton_->gpu_agents();
  if (gpus.empty()) return HSA_STATUS_ERROR;
  core::Agent* defaultDrm = gpus[0];
  core::DriverMemoryHandle imported = {};
  hsa_status_t status = defaultDrm->driver().ImportMemoryHandle(
      *defaultDrm, &imported, ..., &memHandle->driver_handle);
  ...
  memHandle->driver_handle.handle = imported.handle;
  memHandle->driver_handle.mmap_offset = imported.mmap_offset;
  memHandle->drm_owner = defaultDrm;
}
// ... then mmap through defaultDrm's DRM fd
```

For CPU access on an imported handle, this code does three things:

1. It imports the dmabuf a second time into `gpu_agents()[0]`, the first enabled GPU.
2. It overwrites `driver_handle` with that import and sets `drm_owner` to that GPU.
3. It mmaps through that GPU's DRM fd.

With per-process `HIP_VISIBLE_DEVICES`, `gpu_agents()[0]` is physical GPU 0, not the GPU that owns
the memory. So the VRAM of GPU 5 or GPU 6 gets imported into GPU 0 and becomes the handle's DRM
owner.

The code-level predictions this makes hold:

- **`ROCR_VISIBLE_DEVICES=<own GPU>` on the importer** makes `gpu_agents()[0]` the owning GPU, and
  the run passes (`--rocr-visible`, 2 of 2 in `run.sh`, 3 of 3 earlier).
- **When one pair is on GPU 0**, only one import is foreign, and the run passes.
- **Dropping the Host descriptor** skips this branch entirely, and the run passes.

Suggested fix direction: for an imported handle, import into, and map through, the agent that owns
the memory (the exporter's GPU) rather than `gpu_agents()[0]`. Commit `738750b2ba` on `develop`
([#14279](https://github.com/ROCm/rocm-systems/pull/14279), "refresh owning agent for
dmabuf-imported VMM handles") touches the neighbouring code. Whether it fixes this has not been
tested; the `gpus[0]` import above is unchanged on `develop`.

## Bisection across images

`048600644d` is the first build in which the Host-access import succeeds on the 10.x line. Before
it, that same import failed outright.

| image | ROCm / rocm-systems | contains `048600644d` | `--expandable True --importer torch` |
|---|---|---|---|
| `rocm/primus:v26.4` | 7.14, PyTorch 2.12 | — (older ROCr) | PASS; `hip-host` and `hip-device` also PASS |
| `rocm/primus:v26.8` | 10.1.0, `7da43026` | no | the import fails with `hipErrorInvalidValue` ("CUDA error: invalid argument"), so the broadcast is never reached |
| `v26.8` + ROCr rebuilt from `therock-10.1` + `8d57824901` + `048600644d` | 10.1.0 | yes | HANG |
| `rocm/primus:v26.9` | 10.2.0, `4b7b5e1d` | yes | HANG |
| `rocm/primus:v26.10` | 10.3.0, `bd1130f9` | yes | HANG |

Ancestry was checked with `git merge-base --is-ancestor 048600644d <commit>`. PyTorch 2.12 on
`v26.4` also requests `{Device, Host}` (its `setAccess` adds the Host descriptor for
`ROCM_VERSION >= 70200`). So `v26.4` exercises the same API call and passes. The difference is the
ROCr implementation of Host access on imported handles.

## Where it was found

In verl's disaggregated (`separate_async`) RL training, the NCCL checkpoint engine broadcasts new
weights from the trainer GPUs to the rollout GPUs. On each rollout GPU, a weight-transfer process
then hands the weights to the colocated vLLM worker through a CUDA IPC buffer. With
`PYTORCH_ALLOC_CONF=expandable_segments:True`, which verl's ROCm Dockerfile sets, the first weight
sync hangs in 100% of runs. The current workaround is to turn expandable segments off on the
rollout side.

## Files

- `vmm_ipc_host_access_rccl_hang.py`: the reproducer (driver plus the exporter and importer roles).
- `run.sh`: runs every arm and checks it against its expected verdict; exit 0 when all match.
