#!/bin/sh
# Integration test: calibrate test/Calibration/sm.ms with the sagecal binary,
# using the same options as test/Calibration/dosage.sh, and check the residuals
# against the recorded run (test/Calibration/sm.ms.output).
#
# usage: run_sm_ms.sh <sagecal binary> <test/Calibration dir> <work dir>
# exit 0 pass, 1 fail, 77 skip (binary or data missing)
set -eu

BIN=$1
SRC=$2
WORK=$3

if [ ! -x "$BIN" ]; then echo "SKIP: no binary $BIN"; exit 77; fi
if [ ! -f "$SRC/sm.ms.tar" ]; then echo "SKIP: no $SRC/sm.ms.tar"; exit 77; fi

rm -rf "$WORK"
mkdir -p "$WORK"
cd "$WORK"
tar xf "$SRC/sm.ms.tar"
cp "$SRC/3c196.sky.txt" "$SRC/3c196.sky.txt.cluster" .

if ! "$BIN" -d sm.ms -s 3c196.sky.txt -c 3c196.sky.txt.cluster -n 4 -t 10 \
     -p sm.ms.solutions -e 4 -g 2 -l 10 -m 7 -x 30 -F 1 -j 5 -k -1 -B 1 -W 0 \
     > sm.ms.output 2>&1; then
  cat sm.ms.output
  echo "FAIL: sagecal exited with an error"
  exit 1
fi

# "Timeslot: 2 Residual: initial=0.179869,final=0.00654478, Time spent=..."
# Reference run: first solve 0.18 -> 0.0065, later ones ~0.007 -> ~0.0065.
awk '
  /Residual: initial=/ {
    s = $0
    sub(/.*initial=/, "", s); ini = s; sub(/,.*/, "", ini)
    sub(/.*final=/, "", s);  fin = s; sub(/,.*/, "", fin)
    if (ini ~ /[nN][aA][nN]|[iI][nN][fF]/ || fin ~ /[nN][aA][nN]|[iI][nN][fF]/) { print "non-finite residual: " $0; bad++; next }
    ini += 0; fin += 0
    n++
    if (n == 1) { ini1 = ini; fin1 = fin }
    if (fin > 1.05 * ini) { print "residual increased: " $0; bad++ }
    f[n] = fin
  }
  END {
    if (n < 10) { print "FAIL: only " n " solution intervals"; exit 1 }
    if (!(fin1 < 0.1 * ini1)) { print "FAIL: first solve did not reduce residual 10x (" ini1 " -> " fin1 ")"; exit 1 }
    # median of final residuals (insertion sort, n is small)
    for (i = 2; i <= n; i++) { v = f[i]; j = i - 1; while (j > 0 && f[j] > v) { f[j + 1] = f[j]; j-- } f[j + 1] = v }
    med = (n % 2) ? f[(n + 1) / 2] : 0.5 * (f[n / 2] + f[n / 2 + 1])
    printf("intervals=%d first: %g -> %g, median final=%g\n", n, ini1, fin1, med)
    if (!(med < 0.02)) { print "FAIL: median final residual " med " (reference ~0.0065)"; exit 1 }
    if (bad) { print "FAIL: " bad " bad intervals"; exit 1 }
  }' sm.ms.output || { cat sm.ms.output; exit 1; }

if [ ! -s sm.ms.solutions ]; then echo "FAIL: no solutions written"; exit 1; fi
echo "PASS"
