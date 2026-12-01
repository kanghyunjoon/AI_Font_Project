#!/usr/bin/env bash
set -euo pipefail
python "$(dirname "$0")/convert_to_svg.py" "$@"
