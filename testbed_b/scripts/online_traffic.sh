#!/usr/bin/env bash
# Trace-2 traffic generator for the ONLINE inference benchmark (isolated topology only).
# Independent trace under the frozen v6 bundle (ONLINE_TRACE2_PLAN.md): rich v2 background
# (seed 409) throughout + nine 16 s attack phases drawn from the deploy fold-0 v6 HELD-OUT
# test group G0, preferring rounds not used in trace 1 (trace 1 used r60,60,72,53,55,62,77,76,77):
#   Info r68 (500-2000, rate 70), Injection r64 (1.4 s, hard sparse), DDoS r66 (443, 30 pps),
#   MITM r74 (0.8/s), DDoS r70 (9000, 100 pps), Injection r73 (0.7 s), Info r58 (1-2048, rate 40),
#   MITM r68 (1.0/s), DDoS r61 (443, 500 pps). Each phase is preceded by a 12 s Normal-only gap.
# Disjoint labels from real tool start/stop instants; Injection request intervals are logged by
# attacks.sh into logs/online_inj_events_<phase>.log (event-grounded labels).
# usage: online_traffic.sh <total_s> <root> <victim_ip> <peer_ip> <http_port> <labels_out>
set -u
TOTAL="$1"; ROOT="$2"; VIP="$3"; PEER="$4"; PORT="$5"; LBL="$6"
SUDO() { echo "$TB_PI_PASSWORD" | sudo -S -p '' "$@"; }
mkdir -p "$(dirname "$LBL")" "$ROOT/logs"
TMP="$ROOT/logs/online_phases.tsv"
: > "$TMP"
rm -f "$ROOT"/logs/online_inj_events_*.log

T0=$(date +%s.%N)
bash "$ROOT/scripts/background.sh" "$TOTAL" "$VIP" "$PORT" 409 \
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
# 9 phases x 16 s attacks, 12 s Normal gap before each; total background 280 s.
run_phase Information_Gathering 12 16 68
run_phase Injection 12 16 64
run_phase DDoS 12 16 66
run_phase MITM 12 16 74
run_phase DDoS 12 16 70
run_phase Injection 12 16 73
run_phase Information_Gathering 12 16 58
run_phase MITM 12 16 68
run_phase DDoS 12 16 61
wait "$BG_PID" || true
T1=$(date +%s.%N)

python3 - "$LBL" "$T0" "$T1" "$TMP" "$VIP" <<'PY'
import json, sys
(path, t0, t1, tmp, vip) = sys.argv[1:]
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
                     "tool": "v2 background.sh (curl/ping/nc/udp_probe + ARP refresh) seed409",
                     "target": vip})
    recs.append({"t_start": s, "t_end": e, "label": label,
                 "tool": "v2 attacks.sh " + label + " dur=" + str(dur) + " round=" + str(rnd), "target": vip})
    cur = max(cur, e)
if t1 > cur:
    recs.append({"t_start": cur, "t_end": t1, "label": "Normal",
                 "tool": "v2 background.sh (curl/ping/nc/udp_probe + ARP refresh) seed409",
                 "target": vip})
with open(path, "w", encoding="utf-8") as fh:
    for r in recs:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print("ONLINE_LABELS_WRITTEN", path, len(recs))
PY
echo "ONLINE_TRAFFIC_DONE total=$TOTAL"
