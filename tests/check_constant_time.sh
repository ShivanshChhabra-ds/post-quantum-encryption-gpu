#!/usr/bin/env bash
# Builds test_constant_time.cpp with each compiler and optimisation level, and runs it under Valgrind.
# The result depends on the compiler, so one build passing says nothing about another.
set -u
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
one() {
  local out="$tmp/$1$2"
  "$1" -std=c++17 "$2" -g -Iinclude tests/test_constant_time.cpp -o "$out" || return 1
  if valgrind -q --error-exitcode=9 "$out" >"$out.log" 2>&1; then
    echo "ok      $1 $2"
  else
    echo "LEAK    $1 $2"
    head -4 "$out.log"
    return 1
  fi
}
command -v valgrind >/dev/null || { echo "valgrind not found"; exit 77; }
pids=()
for cxx in g++ clang++; do
  command -v "$cxx" >/dev/null || continue
  for opt in -O1 -O2 -O3; do one "$cxx" "$opt" & pids+=($!); done
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
exit $status
