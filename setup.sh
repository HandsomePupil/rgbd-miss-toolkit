#!/usr/bin/env bash
# Run from your tracker project, with its Python environment active.
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: bash /path/to/toolkit/setup.sh [--python EXE] [--wheel FILE] [--config FILE]

  --python EXE   Tracker environment's Python (default: python, then python3 on PATH)
  --wheel FILE   Install a local rgbd_miss wheel offline (default: install this checkout)
  --config FILE  Create the data path template here if absent (default: ./paths.local.json)
  -h, --help     Show this help
HELP
}

die() {
    printf 'setup.sh: %s\n' "$*" >&2
    exit 2
}

python_cmd=''
wheel=''
config=paths.local.json
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --python|--wheel|--config)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || die "$1 needs a value"
            case "$1" in
                --python) python_cmd=$2 ;;
                --wheel) wheel=$2 ;;
                --config) config=$2 ;;
            esac
            shift 2
            ;;
        *) die "Unknown option $1 (see --help)" ;;
    esac
done

if [[ -z "$python_cmd" ]]; then
    if command -v python >/dev/null 2>&1; then python_cmd=python; else python_cmd=python3; fi
fi
command -v -- "$python_cmd" >/dev/null || die "Cannot find $python_cmd. Specify the tracker interpreter with --python."
python_cmd=$("$python_cmd" -E -c '
import sys
if sys.version_info < (3, 10):
    sys.exit("rgbd-miss needs Python 3.10 or later; use --python to select your tracker environment")
sys.stdout.write(sys.executable)
')
printf 'Tracker Python: %s\n' "$python_cmd"

toolkit_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
template="$toolkit_dir/examples/paths.example.json"
[[ -f "$template" ]] || die "Missing template: $template"
if [[ -n "$wheel" ]]; then
    [[ ${wheel##*/} == rgbd_miss-*.whl && -f "$wheel" ]] || die "--wheel needs a local rgbd_miss-*.whl file"
    wheel_dir=$(CDPATH= cd -- "$(dirname -- "$wheel")" && pwd -P)
    install_args=(--no-index "$wheel_dir/${wheel##*/}")
else
    install_args=("$toolkit_dir")
fi

# Avoid importing a package named pip or rgbd_miss from the caller's project or PYTHONPATH.
(
    cd /
    "$python_cmd" -E -m pip --version
    "$python_cmd" -E -m pip --disable-pip-version-check install --no-deps "${install_args[@]}"
    "$python_cmd" -E -m rgbd_miss verify
)

"$python_cmd" -E - "$template" "$config" <<'PY'
from pathlib import Path
import sys

template, config = map(Path, sys.argv[1:])
config.parent.mkdir(parents=True, exist_ok=True)
contents = template.read_bytes()
try:
    with config.open("xb") as stream:
        stream.write(contents)
except FileExistsError:
    if not config.is_file():
        sys.exit(f"Configuration path is not a file: {config}")
    print(f"Using existing configuration: {config.absolute()}")
else:
    print(f"Created {config.absolute()}. Fill in the dataset roots and split lists for reference training.")
PY
