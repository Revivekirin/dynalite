#!/bin/bash
set -eu
audit_dir=$(cd "$(dirname "$0")" && pwd)
run_dir="$HOME/dynalite/runs/robocasa-immediate-20261211"
base="$HOME/dynalite/runs/robocasa-smoke-20261210"
vendor="$HOME/dynalite/third_party/cosmos-policy"
hub="$HOME/.cache/huggingface/hub"
export RC_BASELINE="$base" RC_PINNED_EVAL_CHECKPOINT="$hub/models--nvidia--Cosmos-Policy-RoboCasa-Predict2-2B/snapshots/4b2a04c80d97202f86127ebec80461e8016ec1dc/Cosmos-Policy-RoboCasa-Predict2-2B.pt"
export CASE_T5="$hub/models--google-t5--t5-11b/snapshots/90f37703b3334dfe9d2b009bfcbfbf1ac9d28ea3"
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$run_dir:$base:$base/deps:$base/robocasa-cosmos-policy:$vendor"
export LD_LIBRARY_PATH="$base/syslibs/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
cd "$vendor"
if [[ "${1:-}" != "--preflight" ]]; then
    exec 9>"$audit_dir/worker.lock"
    flock -n 9 || exit 0
    printf '%s waiting for GPU 0\n' "$(date -Is)"
    exec 8>/tmp/cosmos-policy-gpu-0.lock
    flock 8
    printf '%s starting case replay\n' "$(date -Is)"
fi
export CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0
exec "$vendor/.venv/bin/python" -u "$audit_dir/robocasa_decode.py" "$@"
