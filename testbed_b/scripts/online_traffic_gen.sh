#!/usr/bin/env bash
# v8 generic prospective traffic generator (isolated topology only).
# usage: online_traffic_gen.sh <total_s> <root> <victim_ip> <peer_ip> <http_port> <labels_out> <bgseed> <phases_file>
# phases_file lines: label gap_s dur_s round
set -u
TOTAL="$1"; ROOT="$2"; VIP="$3"; PEER="$4"; PORT="$5"; LBL="$6"; BGSEED="$7"; PHASES="$8"
SUDO() { echo "$TB_PI_PASSWORD" | sudo -S -p '' "$@"; }
mkdir -p "$(dirname "$LBL")" "$ROOT/logs"
TMP="$ROOT/logs/online_phases.tsv"
: > "$TMP"
rm -f "$ROOT"/logs/online_inj_events_*.log

T0=$(date +%s.%N)
bash "$ROOT/scripts/background.sh" "$TOTAL" "$VIP" "$PORT" "$BGSEED" \
  >"$ROOT/logs/online_background.log" 2>&1 &
BG_PID=$!

PIDX=0
run_phase() {  # label gap_s dur_s round
  local label="$1" gap="$2" dur="$3" rnd="$4"
  sleep "$gap"
  local s e
  PIDX=$((PIDX + 1))
  s=$(date +%s.%N)
  INJ_EVENTS_OUT="$ROOT/logs/online_inj_events_${PIDX}.log" \
    bash "$ROOT/scripts/attacks.sh" "$label" "$dur" "$ROOT" "$VIP" "$PEER" "$PORT" "$rnd" \
    >>"$ROOT/logs/online_attack_${label}.log" 2>&1 || true
  e=$(date +%s.%N)
  printf '%s\t%s\t%s\t%s\t%s\n' "$label" "$s" "$e" "$dur" "$rnd" >> "$TMP"
}

rm -f "$ROOT"/logs/online_attack_*.log
rm -f "$ROOT/STOP"
while read -r label gap dur rnd; do
  [ -z "$label" ] && continue
  run_phase "$label" "$gap" "$dur" "$rnd"
done < "$PHASES"
wait "$BG_PID" || true
T1=$(date +%s.%N)

python3 - "$LBL" "$T0" "$T1" "$TMP" "$VIP" "$BGSEED" <<'PY'
import json, sys
(path, t0, t1, tmp, vip, bgseed) = sys.argv[1:]
t0, t1 = float(t0), float(t1)
phases = []
with open(tmp, encoding="utf-8") as fh:
    for line in fh:
        p = line.rstrip("\n").split("\t")
        if len(p) >= 5:
            phases.append((p[0], float(p[1]), float(p[2]), int(float(p[3])), int(float(p[4]))))
recs = []
cur = t0
for label, s, e, dur, rnd in phases:
    if s > cur:
        recs.append({"t_start": cur, "t_end": s, "label": "Normal",
                     "tool": "v2 background.sh (curl/ping/nc/udp_probe + ARP refresh) seed" + bgseed,
                     "target": vip})
    recs.append({"t_start": s, "t_end": e, "label": label,
                 "tool": "v2 attacks.sh " + label + " dur=" + str(dur) + " round=" + str(rnd), "target": vip})
    cur = max(cur, e)
if t1 > cur:
    recs.append({"t_start": cur, "t_end": t1, "label": "Normal",
                 "tool": "v2 background.sh (curl/ping/nc/udp_probe + ARP refresh) seed" + bgseed,
                 "target": vip})
with open(path, "w", encoding="utf-8") as fh:
    for r in recs:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
PY
