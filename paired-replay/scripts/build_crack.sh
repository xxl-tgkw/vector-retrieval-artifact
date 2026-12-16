#!/usr/bin/env bash
set -euo pipefail
# Source can be provisioned from the pinned upstream tree or the release source archive.
: "${CRACK_SOURCE_DIR:?Set CRACK_SOURCE_DIR to the extracted crack-ivf-vldb source}"
: "${SWIG_EXECUTABLE:?Set SWIG_EXECUTABLE to SWIG >= 4.0 executable}"
: "${SWIG_LIB:?Set SWIG_LIB to its matching library directory}"
cmake -S "$CRACK_SOURCE_DIR/faiss-crack" -B "$CRACK_SOURCE_DIR/build" \
  -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=ON -DFAISS_ENABLE_C_API=OFF \
  -DFAISS_OPT_LEVEL=generic -DBUILD_TESTING=OFF -DFAISS_ENABLE_EXTRAS=OFF \
  -DBLA_VENDOR=OpenBLAS -DSWIG_EXECUTABLE="$SWIG_EXECUTABLE" \
  -DPython_EXECUTABLE="$(command -v python3)" -DCMAKE_BUILD_TYPE=Release
cmake --build "$CRACK_SOURCE_DIR/build" --target swigfaiss -j2
python3 - "$CRACK_SOURCE_DIR" <<'PY'
from pathlib import Path
import shutil,sys
root=Path(sys.argv[1]);p=root/'python/faiss';p.mkdir(parents=True,exist_ok=True)
for f in (root/'build/faiss/python').glob('*.py'):shutil.copy2(f,p/f.name)
for f in (root/'build/faiss/python').glob('*.so'):shutil.copy2(f,p/f.name)
for f in (root/'faiss-crack/faiss/python').glob('*.py'):shutil.copy2(f,p/f.name)
shutil.copytree(root/'faiss-crack/contrib',p/'contrib',dirs_exist_ok=True)
PY
