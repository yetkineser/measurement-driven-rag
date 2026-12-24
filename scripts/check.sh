#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "==> [1/3] Running unit & CI regression tests"
if python3 -B -c "import measurement_driven_rag" >/dev/null 2>&1; then
  echo "    (using installed measurement_driven_rag package)"
  TEST_OUT="$(python3 -B -m unittest discover -s tests -v 2>&1)"
else
  echo "    (package not installed; falling back to PYTHONPATH=src)"
  TEST_OUT="$(PYTHONPATH=src python3 -B -m unittest discover -s tests -v 2>&1)"
fi
printf '%s\n' "$TEST_OUT"
if ! printf '%s\n' "$TEST_OUT" | grep -qE '^Ran [1-9][0-9]* test'; then
  echo "FAIL: unittest discovered 0 tests (silent-green guard)." >&2
  exit 1
fi

echo "==> [2/3] Running Part 1 reproducible benchmarks"
python3 -B benchmarks/part1/reproduce_rrf_auroc.py
python3 -B benchmarks/part1/demo_chunking_tables.py
python3 -B benchmarks/part1/bench_mmap_blocks.py --rows 8192 --dim 256 --queries 10 --top-n 10

echo "==> [3/3] Running fail-closed public hygiene scan (git-tracked files only)"
if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "FAIL: scripts/check.sh requires a git worktree for tracked-file hygiene scanning." >&2
  exit 2
fi

# Character-class patterns prevent self-matches so even scripts/check.sh is scanned.
FORBIDDEN_PATTERNS=(
  '/[U]sers/'
  '/[h]ome/'
  '[A-Za-z]:\\[U]sers\\'
  'BEGIN [A-Z ]*PRIVATE [K]EY'
  'AKIA[0-9A-Z]{16}'
  'gh[pousr]_[A-Za-z0-9]{20,}'
  'github_[p]at_[A-Za-z0-9_]{20,}'
)

FAILED=0
for pat in "${FORBIDDEN_PATTERNS[@]}"; do
  set +e
  matches="$(git grep -nI -E "$pat" -- 2>&1)"
  rc=$?
  set -e
  if [[ "$rc" -eq 0 ]]; then
    echo "FAIL: Forbidden pattern matched ($pat):" >&2
    printf '%s\n' "$matches" >&2
    FAILED=1
  elif [[ "$rc" -ne 1 ]]; then
    echo "FAIL: git grep error (exit $rc) for pattern ($pat): $matches" >&2
    FAILED=1
  fi
done

if [[ "$FAILED" -ne 0 ]]; then
  exit 1
fi

echo "PASS: All tests, Part 1 reproductions, and fail-closed hygiene scans succeeded."
