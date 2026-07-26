#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT}/build-coverage"
REPORT_DIR="${ROOT}/coverage"
GCOV_OUT="${REPORT_DIR}/gcov"

cd "${ROOT}"

cmake -S . -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Debug \
  -DOWC_ENABLE_COVERAGE=ON \
  -DOWC_BUILD_EXAMPLES=OFF

cmake --build "${BUILD_DIR}" -j"$(nproc)"
ctest --test-dir "${BUILD_DIR}" --output-on-failure

mkdir -p "${GCOV_OUT}"
rm -f "${GCOV_OUT}"/*.gcov "${ROOT}"/*.gcov 2>/dev/null || true

if command -v gcovr >/dev/null 2>&1; then
  gcovr -r "${ROOT}" \
    --object-directory "${BUILD_DIR}" \
    --filter "${ROOT}/src/owc/" \
    --filter "${ROOT}/include/owc/" \
    --exclude "${ROOT}/tests/" \
    --exclude ".*/_deps/.*" \
    --print-summary \
    --txt "${REPORT_DIR}/summary.txt" \
    --html-details "${REPORT_DIR}/index.html"
  echo ""
  echo "HTML report: file://${REPORT_DIR}/index.html"
  echo "Text summary: ${REPORT_DIR}/summary.txt"
  cat "${REPORT_DIR}/summary.txt"
  exit 0
fi

echo "gcovr not installed; summarizing with gcov + python3."
echo "(Optional: pip install gcovr for HTML reports.)"
echo ""

mapfile -t GCDA_FILES < <(find "${BUILD_DIR}/CMakeFiles/owc.dir" -name '*.gcda' | sort)

{
  echo "gcov line coverage (library src/owc only)"
  echo "========================================="
} > "${REPORT_DIR}/summary.txt"

total_exec=0
total_hit=0

for gcda in "${GCDA_FILES[@]}"; do
  (cd "${GCOV_OUT}" && gcov -b "${gcda}" >/dev/null 2>&1) || true
  base="$(basename "${gcda}" .gcda)"
  gcov_file="${GCOV_OUT}/${base}.gcov"
  if [[ ! -f "${gcov_file}" ]]; then
    echo "WARN: missing ${gcov_file}" >&2
    continue
  fi
  rel="${gcda#${BUILD_DIR}/CMakeFiles/owc.dir/}"
  rel="${rel%.gcda}"
  read -r hit exec <<<"$(python3 - "${gcov_file}" <<'PY'
import re, sys
path = sys.argv[1]
text = open(path).read().splitlines()
hit = exec_lines = 0
for line in text:
    m = re.match(r'^\s*(\d+|#####|-+):', line)
    if not m:
        continue
    tok = m.group(1)
    if tok.startswith('-'):
        continue
    exec_lines += 1
    if tok.isdigit() and int(tok) > 0:
        hit += 1
print(hit, exec_lines)
PY
)"
  total_hit=$((total_hit + hit))
  total_exec=$((total_exec + exec))
  if [[ "${exec}" -gt 0 ]]; then
    pct=$(python3 -c "print(f'{100.0 * ${hit} / ${exec}:.1f}')")
  else
    pct="n/a"
  fi
  line="${rel}: ${hit}/${exec} lines (${pct}%)"
  echo "${line}" | tee -a "${REPORT_DIR}/summary.txt"
done

if [[ "${total_exec}" -gt 0 ]]; then
  total_pct=$(python3 -c "print(f'{100.0 * ${total_hit} / ${total_exec}:.2f}')")
else
  total_pct="0.00"
fi
{
  echo "-----------------------------------------"
  echo "TOTAL: ${total_hit}/${total_exec} lines (${total_pct}%)"
} | tee -a "${REPORT_DIR}/summary.txt"

echo ""
echo "Per-file .gcov artifacts: ${GCOV_OUT}/"
echo "Summary: ${REPORT_DIR}/summary.txt"
