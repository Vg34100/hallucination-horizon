#!/bin/bash
# Operational guard (no scientific effect): refuse to start a GPU job while another model process is running.
# Under WSL, `nvidia-smi --query-compute-apps` lists no processes, so the guard checks the process table instead.
# Usage: source reports/ops/gpu_guard.sh  (exits 4 if busy)
busy=$(pgrep -f "state_interface(\.workflow)?\.(cli|benchmarks)" | grep -v "^$$\$" || true)
if [ -n "$busy" ]; then
  echo "=== GPU-GUARD: another model process is running (pids: $(echo $busy)); refusing to start $(date -Is)"
  exit 4
fi
