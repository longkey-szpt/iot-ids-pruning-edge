#!/usr/bin/env bash
# Pi-side bootstrap. Called over plink stdin by run_all.py.
# TB_MODE = setup | status | cleanup ; TB_PI_PASSWORD injected in-memory by tb_common.pi
set -u
MODE="${TB_MODE:-setup}"
ROOT=/home/lk/testbed_b
BR=br-tb
NS1=tb_victim
NS2=tb_peer
HA=veth-a; VA=veth-vic
HB=veth-b; VB=veth-peer
BMAC=02:5a:5a:00:00:01
AIP=10.200.0.1
VIP=10.200.0.2
PIP=10.200.0.3
SUDO() { echo "$TB_PI_PASSWORD" | sudo -S -p '' "$@"; }

mkdir -p "$ROOT"/{pcap,labels,logs,scripts,results}

status() {
  echo "--- ip_forward ---"; cat /proc/sys/net/ipv4/ip_forward
  echo "--- send_redirects ---"; cat /proc/sys/net/ipv4/conf/all/send_redirects
  echo "--- default routes ---"; ip route | grep '^default' || true
  echo "--- netns ---"; SUDO ip netns list
  echo "--- bridge/veth ---"; ip -brief link show "$BR" 2>/dev/null || echo "no $BR"
  echo "--- apt tools ---"; for t in tcpdump hping3 nmap; do printf '%s: ' "$t"; command -v "$t" || ls -1 "/usr/sbin/$t" 2>/dev/null || echo MISSING; done
  echo "--- http pid ---"; cat "$ROOT/logs/http.pid" 2>/dev/null || echo "none"
}

cleanup() {
  if [ -f "$ROOT/logs/http.pid" ]; then
    SUDO kill "$(cat "$ROOT/logs/http.pid")" 2>/dev/null || true
    rm -f "$ROOT/logs/http.pid"
  fi
  if [ -f "$ROOT/logs/udp.pid" ]; then
    SUDO kill "$(cat "$ROOT/logs/udp.pid")" 2>/dev/null || true
    rm -f "$ROOT/logs/udp.pid"
  fi
  SUDO pkill -f "http.server 8080 --bind $VIP" 2>/dev/null || true
  SUDO pkill -f "udp_echo.py" 2>/dev/null || true
  SUDO ip link del "$HA" 2>/dev/null || true
  SUDO ip link del "$HB" 2>/dev/null || true
  SUDO ip link del "$BR" 2>/dev/null || true
  SUDO ip netns del "$NS1" 2>/dev/null || true
  SUDO ip netns del "$NS2" 2>/dev/null || true
  echo "CLEANUP_DONE bridge=$BR netns=$NS1,$NS2 (eth0/wlan0/routes untouched)"
}

setup() {
  echo "=== pre-state (must be unchanged after setup) ==="
  PRE_FWD=$(cat /proc/sys/net/ipv4/ip_forward)
  PRE_ROUTE=$(ip route | grep '^default' | sort | tr '\n' ';')
  PRE_REDIR=$(cat /proc/sys/net/ipv4/conf/all/send_redirects)
  echo "ip_forward=$PRE_FWD routes=$PRE_ROUTE send_redirects=$PRE_REDIR"

  echo "=== apt whitelist (lightweight capture/attack tools only) ==="
  NEED=""
  for t in tcpdump hping3 nmap; do
    command -v "$t" >/dev/null 2>&1 || [ -x "/usr/sbin/$t" ] || NEED="$NEED $t"
  done
  if [ -n "$NEED" ]; then
    echo "$TB_PI_PASSWORD" | sudo -S -p '' env DEBIAN_FRONTEND=noninteractive \
      apt-get install -y --no-install-recommends $NEED 2>&1 | tail -25
  else
    echo "all whitelisted tools already installed"
  fi
  for t in tcpdump hping3 nmap; do printf '%s: ' "$t"; command -v "$t" || ls -1 "/usr/sbin/$t" 2>/dev/null || echo MISSING; done
  echo "forbidden Python/heavy packages check (must be empty):"
  dpkg -l 2>/dev/null | grep -E '^ii  (python3-(torch|onnxruntime|scapy|shap)|dsniff)\s' \
    || echo "  none (preinstalled system libonnxruntime1.21 shared lib is unused by this testbed)"

  echo "=== isolated bridge + 2 netns (all links self-owned) ==="
  cleanup
  SUDO ip netns add "$NS1"
  SUDO ip netns add "$NS2"
  SUDO ip link add "$BR" type bridge
  SUDO ip link set "$BR" address "$BMAC" up
  SUDO ip addr add "$AIP/24" dev "$BR"
  SUDO ip link add "$HA" type veth peer name "$VA"
  SUDO ip link add "$HB" type veth peer name "$VB"
  SUDO ip link set "$VA" netns "$NS1"
  SUDO ip link set "$VB" netns "$NS2"
  SUDO ip link set "$HA" master "$BR"; SUDO ip link set "$HA" up
  SUDO ip link set "$HB" master "$BR"; SUDO ip link set "$HB" up
  SUDO ip netns exec "$NS1" ip addr add "$VIP/24" dev "$VA"
  SUDO ip netns exec "$NS1" ip link set "$VA" up
  SUDO ip netns exec "$NS1" ip link set lo up
  SUDO ip netns exec "$NS2" ip addr add "$PIP/24" dev "$VB"
  SUDO ip netns exec "$NS2" ip link set "$VB" up
  SUDO ip netns exec "$NS2" ip link set lo up
  VMAC=$(SUDO ip netns exec "$NS1" cat "/sys/class/net/$VA/address")
  PMAC=$(SUDO ip netns exec "$NS2" cat "/sys/class/net/$VB/address")
  echo "MAC_JSON {\"iface\":\"$BR\",\"attacker_mac\":\"$BMAC\",\"victim_mac\":\"$VMAC\",\"peer_mac\":\"$PMAC\",\"victim_ip\":\"$VIP\",\"peer_ip\":\"$PIP\",\"attacker_ip\":\"$AIP\"}"
  echo "bridge: $(ip -brief addr show "$BR")"

  echo "=== toy HTTP service inside victim netns ==="
  # Long-lived helper isolated in the victim netns; paired with cleanup()/http.pid.
  echo "$TB_PI_PASSWORD" | sudo -S -p '' nohup ip netns exec "$NS1" \
      python3 -m http.server 8080 --bind "$VIP" >"$ROOT/logs/http.log" 2>&1 &
  echo $! > "$ROOT/logs/http.pid"
  sleep 1
  echo "=== toy UDP echo service inside victim netns (v2 background UDP flows) ==="
  echo "$TB_PI_PASSWORD" | sudo -S -p '' nohup ip netns exec "$NS1" \
      python3 "$ROOT/scripts/udp_echo.py" "$VIP" 9999 >"$ROOT/logs/udp.log" 2>&1 &
  echo $! > "$ROOT/logs/udp.pid"
  sleep 2
  curl -s -m 3 -o /dev/null -w "http_probe=%{http_code}\n" "http://$VIP:8080/" || echo "http_probe=FAILED"
  python3 "$ROOT/scripts/udp_probe.py" "$VIP" 9999 24 && echo "udp_probe=OK" || echo "udp_probe=NO_REPLY"
  ping -c 2 -W 2 "$VIP" | tail -3
  ping -c 2 -W 2 "$PIP" | tail -3

  echo "=== post-state ==="
  POST_FWD=$(cat /proc/sys/net/ipv4/ip_forward)
  POST_ROUTE=$(ip route | grep '^default' | sort | tr '\n' ';')
  POST_REDIR=$(cat /proc/sys/net/ipv4/conf/all/send_redirects)
  echo "ip_forward=$POST_FWD routes=$POST_ROUTE send_redirects=$POST_REDIR"
  [ "$PRE_FWD" = "$POST_FWD" ] && [ "$PRE_ROUTE" = "$POST_ROUTE" ] && [ "$PRE_REDIR" = "$POST_REDIR" ] \
    && echo "GUARD_OK: forwarding/routes/redirects unchanged" \
    || { echo "GUARD_FAIL: host network state changed"; exit 3; }
  echo "BOOTSTRAP_DONE"
}

case "$MODE" in
  setup)   setup ;;
  status)  status ;;
  cleanup) cleanup ;;
  *) echo "unknown TB_MODE=$MODE"; exit 2 ;;
esac
