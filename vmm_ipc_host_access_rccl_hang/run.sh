#!/usr/bin/env bash
# Runs every arm of vmm_ipc_host_access_rccl_hang.py and checks it against the expected verdict.
# A HANG arm matches if any of its runs hangs; a PASS arm matches only if every run passes.
# Exit 0 when every arm matches.
#   GPUS=5,6 bash run.sh          two GPUs, neither of them GPU 0
set -u
cd "$(dirname "$0")"
unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
export PYTHONWARNINGS=ignore
GPUS=${GPUS:-5,6}
port=29900
rc=0
arm() {  # expected verdict, repeat count, then script args
  local want=$1 reps=$2; shift 2
  local got=() i v
  for ((i = 0; i < reps; i++)); do
    port=$((port + 7))
    v=$(timeout 400 python3 vmm_ipc_host_access_rccl_hang.py --gpus "$GPUS" --port "$port" "$@" \
        2>&1 | awk '/^RESULT/{print $2}')
    got+=("${v:-NONE}")
  done
  local ok=no
  if [ "$want" = HANG ]; then
    [[ " ${got[*]} " == *" HANG "* && " ${got[*]} " != *" FAIL "* ]] && ok=yes
  else
    [[ " ${got[*]} " =~ ^(\ PASS)+\ $ ]] && ok=yes
  fi
  printf '%-4s want=%-4s got=%-12s %s\n' "$([ $ok = yes ] && echo ok || echo BAD)" "$want" \
         "${got[*]}" "$*"
  [ $ok = yes ] || rc=1
}
arm PASS 1 --expandable False --importer torch                 # control: legacy hipIpcMemHandle path
arm HANG 2 --expandable True  --importer torch                 # torch's own import: {Device, Host}
arm HANG 1 --expandable True  --importer hip-host              # raw HIP: {Device, Host}
arm PASS 2 --expandable True  --importer hip-device            # raw HIP: {Device} only
arm PASS 2 --expandable True  --importer hip-host --rocr-visible  # ROCr's gpu_agents()[0] is the owner
exit $rc
