#!/usr/bin/env bash
# One capture session on the Pi (v2): tcpdump + rich normal background + optional
# per-round randomised attack, with label time windows written as JSONL from real
# tool start/stop instants.
# usage: capture_session.sh <SESSION> <LABEL> <DURATION> <ROOT> <IFACE> <BPF> <SNAP> <VIP> <PEER> <PORT> [ATK_DELAY] [ATK_DUR] [ROUND]
set -u
SESSION="$1"; LABEL="$2"; DUR="$3"; ROOT="$4"; IFACE="$5"; BPF="$6"; SNAP="$7"; VIP="$8"; PEER="$9"; PORT="${10}"
ATK_DELAY="${11:-4}"; ATK_DUR="${12:-$DUR}"; ROUND="${13:-1}"
SUDO() { echo "$TB_PI_PASSWORD" | sudo -S -p '' "$@"; }
PCAP="$ROOT/pcap/$SESSION.pcap"
LBL="$ROOT/labels/$SESSION.jsonl"
mkdir -p "$ROOT/pcap" "$ROOT/labels" "$ROOT/logs" "$ROOT/results"
rm -f "$ROOT/STOP"

SUDO tcpdump -i "$IFACE" -s "$SNAP" -U -w "$PCAP" "$BPF" \
  >"$ROOT/logs/${SESSION}_tcpdump.log" 2>&1 &
SUDO_PID=$!
sleep 1
CAP_START=$(date +%s.%N)
bash "$ROOT/scripts/background.sh" "$DUR" "$VIP" "$PORT" "$ROUND" \
  >"$ROOT/logs/${SESSION}_background.log" 2>&1 &
BG_PID=$!

ATK_START=""; ATK_END=""
if [ "$LABEL" != "Normal" ]; then
  sleep "$ATK_DELAY"
  ATK_START=$(date +%s.%N)
  bash "$ROOT/scripts/attacks.sh" "$LABEL" "$ATK_DUR" "$ROOT" "$VIP" "$PEER" "$PORT" "$ROUND" \
    >"$ROOT/logs/${SESSION}_attack.log" 2>&1 || true
  ATK_END=$(date +%s.%N)
fi
wait "$BG_PID" || true
sleep 1
SUDO pkill -INT -f "tcpdump -i $IFACE -s $SNAP" 2>/dev/null || true
wait "$SUDO_PID" 2>/dev/null || true
CAP_END=$(date +%s.%N)

python3 - "$LBL" "$SESSION" "$LABEL" "$CAP_START" "$CAP_END" "$ATK_START" "$ATK_END" "$BPF" "$IFACE" "$SNAP" "$ROUND" <<'PY'
import json, sys
(path, sess, label, cs, ce, astart, aend, bpf, iface, snap, rnd) = sys.argv[1:]
recs = [{"session": sess, "t_start": float(cs), "t_end": float(ce), "label": "Normal",
         "tool": "v2 background.sh (curl/ping/nc/udp_probe + ARP refresh)",
         "bpf": bpf, "iface": iface, "snaplen": int(snap), "round": int(rnd)}]
if astart:
    recs.append({"session": sess, "t_start": float(astart), "t_end": float(aend),
                 "label": label, "tool": "v2 attacks.sh", "round": int(rnd)})
with open(path, "w", encoding="utf-8") as fh:
    for r in recs:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print("LABELS_WRITTEN", path, len(recs))
PY
python3 -c "
import os
p='$PCAP'
print('PCAP_SIZE', os.path.getsize(p) if os.path.exists(p) else -1)
"
echo "SESSION_DONE $SESSION label=$LABEL round=$ROUND pcap=$PCAP labels=$LBL"
