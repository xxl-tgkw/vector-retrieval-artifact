#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
mkdir -p external results
if [ ! -d external/quake/.git ]; then
 git clone https://github.com/marius-team/quake.git external/quake
fi
git -C external/quake checkout 0651c88c5c71343191ef06ee4ed292cb4a01e1aa
git -C external/quake submodule update --init --recursive
python3 -m pip install --target .build-tools 'cmake==3.31.10'
readarray -t quake_paths < <(python3 - <<'PY'
import sys,sysconfig
from pathlib import Path
print(sys.executable)
print(sysconfig.get_path('include'))
print(Path(sysconfig.get_config_var('LIBDIR'))/sysconfig.get_config_var('LDLIBRARY'))
PY
)
quake_extra=()
quake_avx512=OFF
if rg -q avx512 /proc/cpuinfo; then quake_avx512=ON; fi
if [ -x /usr/local/cuda/bin/nvcc ]; then
 quake_extra+=(-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=70)
fi
.build-tools/cmake/data/bin/cmake -S external/quake -B external/quake/build-sstd \
 -DCMAKE_BUILD_TYPE=Release -DQUAKE_ENABLE_GPU=OFF -DQUAKE_USE_NUMA=OFF \
 -DQUAKE_USE_AVX512="$quake_avx512" -DBUILD_TESTS=OFF \
 -DPython_EXECUTABLE="${quake_paths[0]}" -DPython3_EXECUTABLE="${quake_paths[0]}" \
 -DPython_INCLUDE_DIR="${quake_paths[1]}" -DPython3_INCLUDE_DIR="${quake_paths[1]}" \
 -DPython_LIBRARY="${quake_paths[2]}" -DPython3_LIBRARY="${quake_paths[2]}" \
 "${quake_extra[@]}" > results/quake-build.log 2>&1
.build-tools/cmake/data/bin/cmake --build external/quake/build-sstd --target bindings -j2 > results/quake-build-execution.log 2>&1
