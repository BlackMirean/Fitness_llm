#!/bin/bash
set -x
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 src/stage9_routing.py --workers 6
echo "STAGE9_DONE"
