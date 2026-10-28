#!/usr/bin/env bash
# Compare installed packages with requirements-lock.txt, report GPU and model-file hashes.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
echo "== python: $($PY --version 2>&1)"
echo "== package drift vs requirements-lock.txt (<: lock only, >: installed only)"
diff <(sort requirements-lock.txt) <($PY -m pip freeze 2>/dev/null | sort) | grep -E '^[<>]' || echo "  none"
echo "== torch/cuda"
$PY -c "import torch;print(' ',torch.__version__,'cuda',torch.version.cuda,'bf16',torch.cuda.is_bf16_supported(),'cap',torch.cuda.get_device_capability())"
echo "== gpu"; nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "== model files (sha256 first 8)"; for f in models/*.dat models/*.task; do printf '  %s %s\n' "$(sha256sum "$f" | cut -c1-8)" "$f"; done
echo "== git"; git rev-parse --short HEAD 2>/dev/null || echo "  no commits"
