# rocm_bug_reproducer

- [`vmm_ipc_host_access_rccl_hang/`](vmm_ipc_host_access_rccl_hang/README.md): RCCL broadcast
  hangs after a VMM (expandable segments) IPC buffer is imported with Host access; ROCr
  `048600644d` (rocm-systems PR #11380). 4 processes, 2 GPUs, no vLLM or Ray.
