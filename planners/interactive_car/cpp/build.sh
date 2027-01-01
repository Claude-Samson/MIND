#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
g++ -O3 -march=native -shared -fPIC -std=c++17 \
    "${DIR}/tree_minco_core.cpp" \
    -o "${DIR}/libtree_minco_core.so"
echo "Built ${DIR}/libtree_minco_core.so"
