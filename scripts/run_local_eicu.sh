#!/usr/bin/env bash
# Run HarmoniFL on credentialed eICU-CRD, ON YOUR OWN MACHINE, in your own terminal.
#
#   bash scripts/run_local_eicu.sh /path/to/eicu-crd/2.0 [private_out_dir]
#   SEEDS=1 bash scripts/run_local_eicu.sh ...     # a first look; the default is 5 seeds
#
# Rules (PhysioNet credentialed DUA):
#   - do not run this through an AI agent, remote shell or screen-sharing assistant;
#   - keep the output folder out of git and out of iCloud/Dropbox-synced folders;
#   - the only file meant to leave your machine is <out>/shareable_summary.md.
# Run it again after a failure: steps that already finished are skipped (docs/12).
set -euo pipefail
umask 077
SEEDS="${SEEDS:-5}"
case "$SEEDS" in
  1|5) ;;
  *) echo "SEEDS must be 1 or 5" >&2; exit 2 ;;
esac

EICU_DIR="${1:?usage: run_local_eicu.sh /path/to/eicu-crd/2.0 [private_out_dir]}"
OUT="${2:-$HOME/harmonifl_private/eicu}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"

OUT="$(python -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$OUT")"
if [[ "$OUT" == "$REPO" || "$OUT" == "$REPO/"* ]]; then
  echo "Refusing output inside the repository." >&2
  exit 1
fi
case "$OUT" in
  "$HOME/Desktop"*|"$HOME/Documents"*|*"Mobile Documents"*|*Dropbox*|*"Google Drive"*|*OneDrive*)
    echo "Refusing: '$OUT' may be cloud-synced. Use e.g. \$HOME/harmonifl_private/eicu" >&2; exit 1 ;;
esac
for f in hospital patient lab vitalPeriodic vitalAperiodic; do
  [ -f "$EICU_DIR/$f.csv.gz" ] || { echo "Missing $EICU_DIR/$f.csv.gz" >&2; exit 1; }
done
mkdir -p "$OUT/logs"
export PYTHONUNBUFFERED=1

# step NAME COMMAND...: skipped if the same command already finished here and no earlier step ran this time.
# Its output is shown and kept in logs/NAME.out. Its errors go only to logs/NAME.log, because they can
# quote data values: the screen gets the error's type at most.
ran=""
step() {
  local name="$1" log="$OUT/logs/$1"
  shift
  if [ -z "$ran" ] && [ -f "$log.done" ] && [ "$(cat "$log.done")" = "$*" ]; then
    echo "   already done (delete $log.done to run it again)"
    cat "$log.out" 2>/dev/null || true
    return 0
  fi
  ran=1
  rm -f "$log.done"
  if ! "$@" 2>"$log.log" | tee "$log.out"; then
    local err
    err="$(awk '/^Traceback \(most recent call last\):/ {t = 1; next} t && !/^[[:space:]]/ {print; t = 0}' \
             "$log.log" | tail -n 1 | grep -oE '^[A-Za-z_][A-Za-z0-9_.]*' || true)"
    echo "Step $name failed${err:+ ($err)}." >&2
    [ ! -s "$log.log" ] || echo "Its errors are in $log.log. They may quote data values: read them here only." >&2
    echo "Fix the cause and run this script again." >&2
    exit 1
  fi
  echo "$*" > "$log.done"
}
# A suite that did not finish leaves its ledger aside, so the privacy statement covers one finished run.
suite() {
  [ ! -f "$OUT/ledger.jsonl" ] || mv "$OUT/ledger.jsonl" "$OUT/logs/ledger.unfinished.$(date +%Y%m%d%H%M%S).jsonl"
  harmonifl suite "$@"
}

echo "== 0/5 preflight: the columns harmonize-eicu reads, free disk space, memory"
step 0-preflight harmonifl preflight-eicu --eicu-dir "$EICU_DIR" --out "$OUT" \
  ${MIN_FREE_GIB:+--min-free-gib "$MIN_FREE_GIB"} ${MIN_MEMORY_GIB:+--min-memory-gib "$MIN_MEMORY_GIB"}
ran=""  # steps 0 and 1 are checks: they write nothing a later step reads
echo "== 1/5 patients with stays at >1 hospital (decides whether the cross-site composition experiment is possible)"
step 1-crosssite harmonifl crosssite-check --eicu-dir "$EICU_DIR"
ran=""
echo "== 2/5 eICU -> per-hospital OMOP (staging takes a while: vitalPeriodic is large)"
step 2-harmonize harmonifl harmonize-eicu --eicu-dir "$EICU_DIR" --out "$OUT" --min-stays 500
# Without its network, `calibration` would quietly build a synthetic one: never report that as eICU.
[ "$(cat "$OUT/network/SOURCE" 2>/dev/null)" = "eicu" ] && [ -f "$OUT/network/registry.json" ] || {
  echo "No eICU network in $OUT/network. Delete $OUT/logs/2-harmonize.done and run this script again." >&2; exit 1; }
echo "== 3/5 E13, the core study: what patient-level DP costs each hospital, and what it can repair on site; $SEEDS seed(s)"
calibration() {  # like the suite, a run that did not finish leaves its ledger aside
  [ ! -f "$OUT/calibration_ledger.jsonl" ] || mv "$OUT/calibration_ledger.jsonl" "$OUT/logs/calibration_ledger.unfinished.$(date +%Y%m%d%H%M%S).jsonl"
  harmonifl calibration "$@"
}
step 3-calibration calibration --out "$OUT" --seeds "$SEEDS"
echo "== 4/5 experiments E1-E7, E9-E12, $SEEDS seed(s)"
step 4-suite suite --out "$OUT" --seeds "$SEEDS" --no-faults --no-audits
echo "== 5/5 shareable summary"
step 5-share harmonifl share --run "$OUT"
echo
echo "Done. Shareable (aggregates only): $OUT/shareable_summary.md"
echo "Everything else under $OUT is derived credentialed data: keep it private."
