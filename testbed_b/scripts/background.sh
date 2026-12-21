#!/usr/bin/env bash
# v2 Normal background traffic on the isolated testbed (real system tools).
# Rich + jittered: benign HTTP 404 probes (random path length), ICMP echo, short
# TCP payload, UDP echo probes, occasional 4x concurrent HTTP bursts, and periodic
# neighbour-cache flush (natural ARP request/reply in Normal windows).
# usage: background.sh <duration_s> <victim_ip> <http_port> [seed]
set -u
DUR="$1"; VIP="$2"; PORT="${3:-8080}"; SEED="${4:-1}"
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
END=$((SECONDS + DUR))
RANDOM=$(( (SEED * 7919 + 13) % 32768 ))
SUDO() { echo "$TB_PI_PASSWORD" | sudo -S -p '' "$@"; }
i=0
while [ "$SECONDS" -lt "$END" ]; do
  # benign HTTP probe to a non-existent path (server answers 404, same body as Injection)
  L=$((12 + RANDOM % 48))
  PAD=$(printf 'a%.0s' $(seq 1 "$L"))
  curl -s -m 2 -o /dev/null "http://$VIP:$PORT/item_${PAD}" >/dev/null 2>&1 &
  # ICMP echo (~55% of ticks)
  if [ $((RANDOM % 100)) -lt 55 ]; then ping -c 1 -W 1 "$VIP" >/dev/null 2>&1 & fi
  # short TCP payload every 3rd tick
  if [ $((i % 3)) -eq 0 ]; then printf 'tb-bg-probe\n' | nc -w 1 "$VIP" "$PORT" >/dev/null 2>&1 & fi
  # UDP echo probe every 2nd tick
  if [ $((i % 2)) -eq 0 ]; then python3 "$SD/udp_probe.py" "$VIP" 9999 $((20 + RANDOM % 60)) >/dev/null 2>&1 & fi
  # occasional concurrent burst: 4 parallel HTTP probes
  if [ $((i % 9)) -eq 4 ]; then
    for k in 1 2 3 4; do curl -s -m 2 -o /dev/null "http://$VIP:$PORT/item_b${k}_${PAD}" >/dev/null 2>&1 & done
  fi
  # natural ARP refresh every ~6 ticks: flush host neighbour entry for the victim
  if [ $((i % 6)) -eq 3 ]; then SUDO ip neigh flush 10.200.0.2 dev br-tb >/dev/null 2>&1 || true; fi
  i=$((i + 1))
  sleep "0.$((30 + RANDOM % 60))"
done
wait
echo "BACKGROUND_DONE rounds=$i seed=$SEED"
