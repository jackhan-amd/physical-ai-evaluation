#!/usr/bin/env bash
set -euo pipefail
: "${BAM_WORK_ROOT:?Build the standalone BAM environment first}"
: "${MICRODUCK_WORK_ROOT:?Set a dedicated Microduck runtime root}"
py="$BAM_WORK_ROOT/env/bin/python"
uv="$BAM_WORK_ROOT/env/bin/uv"
mkdir -p "$MICRODUCK_WORK_ROOT/sources"
source_dir="$MICRODUCK_WORK_ROOT/sources/microduck_rl"
if [ ! -d "$source_dir" ]; then
 git clone --filter=blob:none --no-checkout https://github.com/pollen-robotics/microduck_rl.git "$source_dir"
 git -C "$source_dir" checkout --detach 5cb94acc14fdaeca0e0e2b20e076b18761db0aaf
fi
test "$(git -C "$source_dir" rev-parse HEAD)" = 5cb94acc14fdaeca0e0e2b20e076b18761db0aaf
test -z "$(git -C "$source_dir" status --porcelain)"
"$uv" pip install --python "$py" --no-sources --overrides "$BAM_WORK_ROOT/overrides.txt" -e "$source_dir"
"$uv" pip freeze --python "$py" > "$MICRODUCK_WORK_ROOT/installed.txt"
