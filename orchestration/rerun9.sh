#!/bin/bash
set -x
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 src/stage9_routing.py --workers 1 || exit 1
python3 src/make_report.py || exit 1
echo "RERUN9_DONE"
