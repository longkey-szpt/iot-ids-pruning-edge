#!/usr/bin/env python3
"""v6 audit helper (Pi side, stdlib only): per-window attack-EVENT counters from pcaps.

For every 1 s epoch-aligned window of every pcap, counts:
  n_inj_req   : TCP payloads whose first bytes are b"GET /search?" (Injection request)
  n_arp_spoof : ARP replies whose sender MAC is the attacker's real MAC (02:5a:5a:00:00:01)
  n_peer_pkts : IPv4 packets with source 10.200.0.3 (peer netns, only active during MITM)
Used only to build event-grounded ground-truth labels / audits, never as model features.
usage: scan_events.py <pcap_dir> <out_csv>
"""
import os
import struct
import sys
from collections import defaultdict

ATTACKER_MAC = bytes.fromhex("025a5a000001")


def read_pcap(path):
    with open(path, "rb") as fh:
        b = fh.read()
    magic = struct.unpack("<I", b[:4])[0]
    if magic == 0xa1b2c3d4:
        endian, nano = "<", False
    elif magic == 0xa1b23c4d:
        endian, nano = "<", True
    elif magic == 0xd4c3b2a1:
        endian, nano = ">", False
    elif magic == 0x4d3cb2a1:
        endian, nano = ">", True
    else:
        raise ValueError("bad pcap magic %s in %s" % (hex(magic), path))
    off = 24
    out = []
    n = len(b)
    while off + 16 <= n:
        sec, frac, incl, orig = struct.unpack(endian + "IIII", b[off:off + 16])
        t = sec + frac / (1e9 if nano else 1e6)
        frame = b[off + 16: off + 16 + incl]
        off += 16 + incl
        out.append((t, frame, orig))
    return out


def scan(pcap_path):
    ev = defaultdict(lambda: [0, 0, 0])
    pk = defaultdict(int)
    for t, frame, orig in read_pcap(pcap_path):
        w = int(t)  # floor for positive epoch seconds
        pk[w] += 1
        if len(frame) < 14:
            continue
        et = struct.unpack(">H", frame[12:14])[0]
        if et == 0x0806 and len(frame) >= 42:
            op = struct.unpack(">H", frame[20:22])[0]
            if op == 2 and frame[22:28] == ATTACKER_MAC:
                ev[w][1] += 1
            continue
        if et != 0x0800 or len(frame) < 34:
            continue
        ihl = (frame[14] & 0x0F) * 4
        proto = frame[23]
        if frame[26:30] == bytes([10, 200, 0, 3]):
            ev[w][2] += 1
        if proto == 6 and len(frame) >= 14 + ihl + 20:
            thl = (frame[14 + ihl + 12] >> 4) * 4
            p0 = 14 + ihl + thl
            if orig > ihl + 20 + thl + 14 and len(frame) > p0 + 12:
                if frame[p0:p0 + 12] == b"GET /search?":
                    ev[w][0] += 1
    return ev, pk


def main():
    pcap_dir, out_csv = sys.argv[1], sys.argv[2]
    files = sorted(f for f in os.listdir(pcap_dir) if f.endswith(".pcap"))
    with open(out_csv, "w", encoding="utf-8") as out:
        out.write("session_id,window_start,packet_count,n_inj_req,n_arp_spoof,n_peer_pkts\n")
        for i, fn in enumerate(files):
            sid = fn[:-5]
            ev, pk = scan(os.path.join(pcap_dir, fn))
            for w in sorted(pk):
                e = ev.get(w, [0, 0, 0])
                out.write("%s,%d,%d,%d,%d,%d\n" % (sid, w, pk[w], e[0], e[1], e[2]))
            if (i + 1) % 50 == 0:
                print("scanned", i + 1, "/", len(files), flush=True)
    print("EVENTS_DONE files=%d csv=%s" % (len(files), out_csv))


if __name__ == "__main__":
    main()
