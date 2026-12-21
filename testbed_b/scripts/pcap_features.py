#!/usr/bin/env python3
"""Testbed-B shared feature extractor (training side AND device side).

Single file, Python stdlib + numpy only. No scapy / dpkt / tshark / torch.
Reads a classic libpcap file and turns it into fixed 1 s, epoch-aligned
window vectors of length 32 as defined by feature_schema.json.

    python pcap_features.py --pcap f.pcap --schema feature_schema.json --out windows.json
    python pcap_features.py --self-test

Determinism contract (see DESIGN.md §1.3 / feature_schema.json):
  * all length fields use the pcap record header's ORIGINAL length (orig_len),
    never the captured length (incl_len), so snaplen=96 truncation is harmless;
  * timestamps come from the pcap record header, not from wall clock;
  * windows are aligned to floor(t / W) * W;
  * NaN / inf / zero-denominator -> 0.0.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from collections import defaultdict

import numpy as np

# ----------------------------------------------------------------------------
# pcap reader
# ----------------------------------------------------------------------------
MAGIC = {
    b"\xd4\xc3\xb2\xa1": ("<", 1e-6),   # little endian, microseconds
    b"\xa1\xb2\xc3\xd4": (">", 1e-6),   # big endian, microseconds
    b"\x4d\x3c\xb2\xa1": ("<", 1e-9),   # little endian, nanoseconds
    b"\xa1\xb2\x3c\x4d": (">", 1e-9),   # big endian, nanoseconds
}


def read_pcap(path):
    """Yield (timestamp: float, orig_len: int, frame: bytes, linktype: int)."""
    with open(path, "rb") as fh:
        gh = fh.read(24)
        if len(gh) < 24:
            raise ValueError("pcap global header too short")
        magic = gh[:4]
        if magic not in MAGIC:
            raise ValueError(f"unsupported pcap magic {magic!r}")
        endian, ts_scale = MAGIC[magic]
        vmaj, vmin, tz, sig, snap, link = struct.unpack(endian + "HHiIII", gh[4:24])
        while True:
            rh = fh.read(16)
            if not rh:
                break
            if len(rh) < 16:
                break
            sec, frac, incl, orig = struct.unpack(endian + "IIII", rh)
            frame = fh.read(incl)
            if len(frame) < incl:
                break
            yield sec + frac * ts_scale, int(orig), frame, link


def _ip4(b):
    return ".".join(str(x) for x in b[:4])


def parse_frame(frame, link):
    """Parse Ethernet/IPv4/TCP/UDP/ICMP/ARP into a compact dict (or None)."""
    if link != 1 or len(frame) < 14:
        return None
    etype = struct.unpack("!H", frame[12:14])[0]
    off = 14
    if etype == 0x8100:                       # 802.1Q VLAN
        if len(frame) < 18:
            return None
        etype = struct.unpack("!H", frame[16:18])[0]
        off = 18
    rec = {
        "t": None, "len": 0, "payload": 0,
        "src": "", "dst": "", "proto": 0, "sport": 0, "dport": 0,
        "syn": 0, "ack": 0, "fin": 0, "rst": 0, "psh": 0, "urg": 0, "synack": 0,
        "arp": 0, "arp_op": 0, "arp_spa": "", "arp_tpa": "",
        "arp_sha": "", "arp_tha": "", "eth_src": "", "eth_dst": "",
        "inj_req": 0, "arp_spoof": 0, "peer_pkt": 0,
    }
    rec["eth_src"] = ":".join(f"{x:02x}" for x in frame[6:12])
    rec["eth_dst"] = ":".join(f"{x:02x}" for x in frame[0:6])
    if etype == 0x0806:                       # ARP
        if len(frame) < off + 28:
            return None
        a = frame[off:off + 28]
        rec["arp"] = 1
        rec["arp_op"] = struct.unpack("!H", a[6:8])[0]
        rec["arp_sha"] = ":".join(f"{x:02x}" for x in a[8:14])
        rec["arp_spa"] = _ip4(a[14:18])
        rec["arp_tha"] = ":".join(f"{x:02x}" for x in a[18:24])
        rec["arp_tpa"] = _ip4(a[24:28])
        if rec["arp_op"] == 2 and rec["arp_sha"] == "02:5a:5a:00:00:01":
            rec["arp_spoof"] = 1
        return rec
    if etype != 0x0800 or len(frame) < off + 20:
        return None
    ip = frame[off:]
    ihl = (ip[0] & 0x0F) * 4
    if ihl < 20:
        return None
    rec["proto"] = ip[9]
    rec["src"] = _ip4(ip[12:16])
    rec["dst"] = _ip4(ip[16:20])
    if rec["src"] == "10.200.0.3":
        rec["peer_pkt"] = 1
    if rec["proto"] == 6:                    # TCP
        if len(ip) < ihl + 20:
            return rec
        tcp = ip[ihl:]
        doff = ((tcp[12] >> 4) & 0x0F) * 4
        fl = tcp[13]
        rec["sport"] = struct.unpack("!H", tcp[0:2])[0]
        rec["dport"] = struct.unpack("!H", tcp[2:4])[0]
        rec["syn"] = (fl >> 1) & 1
        rec["ack"] = (fl >> 4) & 1
        rec["fin"] = fl & 1
        rec["rst"] = (fl >> 2) & 1
        rec["psh"] = (fl >> 3) & 1
        rec["urg"] = (fl >> 5) & 1
        rec["synack"] = 1 if (rec["syn"] and rec["ack"]) else 0
        rec["payload"] = max(0, 0)  # set below using orig_len
        rec["_l4hdr"] = max(20, doff)
        if len(tcp) > doff + 12 and tcp[doff:doff + 12] == b"GET /search?":
            rec["inj_req"] = 1
    elif rec["proto"] == 17:                 # UDP
        if len(ip) >= ihl + 8:
            rec["sport"] = struct.unpack("!H", ip[ihl:ihl + 2])[0]
            rec["dport"] = struct.unpack("!H", ip[ihl + 2:ihl + 4])[0]
            rec["_l4hdr"] = 8
        else:
            rec["_l4hdr"] = 8
    else:
        rec["_l4hdr"] = 0
    rec["_l3hdr"] = ihl
    return rec


# ----------------------------------------------------------------------------
# schema-driven window aggregation
# ----------------------------------------------------------------------------
FEATURE_NAMES = [
    "pkt_len_mean", "pkt_len_std", "pkt_len_min", "pkt_len_max", "pkt_len_total",
    "payload_len_mean", "fwd_pkt_len_mean", "bwd_pkt_len_mean",
    "iat_mean_s", "iat_std_s", "iat_max_s", "iat_p90_s",
    "pkt_rate_pps", "byte_rate_Bps", "fwd_pkt_rate_pps", "bwd_pkt_rate_pps",
    "tcp_syn_count", "tcp_ack_count", "tcp_fin_count", "tcp_rst_count",
    "tcp_psh_count", "tcp_synack_count",
    "window_duration_s", "fwd_pkt_count", "bwd_pkt_count",
    "fwd_bwd_pkt_ratio", "fwd_bwd_byte_ratio",
    "tcp_pkt_count", "udp_pkt_count", "icmp_pkt_count", "arp_pkt_count",
    "unique_dst_port_count",
]


def load_schema(path):
    with open(path, "r", encoding="utf-8") as fh:
        s = json.load(fh)
    names = [f["name"] for f in s["features"]]
    assert names == FEATURE_NAMES, "schema feature order differs from extractor"
    return s


def _stat(a, fn, default=0.0):
    return float(fn(a)) if len(a) else float(default)


def window_vector(recs, W, direction_ref):
    """Compute the 32-dim vector for one window's packet records."""
    v = np.zeros(32, dtype=np.float64)
    if not recs:
        return v
    n = len(recs)
    lens = np.array([r["len"] for r in recs], dtype=np.float64)
    pays = np.array([r["payload"] for r in recs], dtype=np.float64)
    ts = np.array(sorted(r["t"] for r in recs), dtype=np.float64)
    iats = np.diff(ts) if n > 1 else np.empty(0)
    fwd = [r for r in recs if r["src"] == direction_ref]
    bwd = [r for r in recs if r["dst"] == direction_ref]
    fl = np.array([r["len"] for r in fwd], dtype=np.float64)
    bl = np.array([r["len"] for r in bwd], dtype=np.float64)
    fsum, bsum = float(fl.sum()), float(bl.sum())

    v[0] = lens.mean(); v[1] = lens.std(); v[2] = lens.min(); v[3] = lens.max()
    v[4] = lens.sum();  v[5] = pays.mean()
    v[6] = _stat(fl, np.mean); v[7] = _stat(bl, np.mean)
    v[8] = _stat(iats, np.mean); v[9] = _stat(iats, np.std)
    v[10] = _stat(iats, np.max); v[11] = float(np.percentile(iats, 90)) if len(iats) else 0.0
    v[12] = n / W; v[13] = float(lens.sum()) / W
    v[14] = len(fwd) / W; v[15] = len(bwd) / W
    for i, key in enumerate(("syn", "ack", "fin", "rst", "psh"), start=16):
        v[i] = sum(r.get(key, 0) for r in recs)
    v[21] = sum(1 for r in recs if r.get("syn") and r.get("ack"))
    v[22] = float(ts[-1] - ts[0])
    v[23] = len(fwd); v[24] = len(bwd)
    # v2.0: +1 smoothing so "no bwd packets" is not conflated with a true 0 ratio
    v[25] = len(fwd) / (len(bwd) + 1.0)
    v[26] = fsum / (bsum + 1.0)
    v[27] = sum(r["proto"] == 6 for r in recs)
    v[28] = sum(r["proto"] == 17 for r in recs)
    v[29] = sum(r["proto"] == 1 for r in recs)
    v[30] = sum(r["arp"] for r in recs)
    # v2.0: victim-facing destination ports only (packets addressed TO the reference
    # host); reverse packets carry ephemeral source ports of the peer as dport and
    # polluted this feature in v1 (e.g. DDoS unique_dst_port_count ~497 vs 1 real port).
    v[31] = len({r["dport"] for r in recs
                 if r["proto"] in (6, 17) and r["dport"] and r["dst"] == direction_ref})
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)


def extract_windows(pcap_path, schema, session_id=None):
    """Return list of dicts: {window_start, packet_count, features(np.float32[32]), ...}."""
    W = float(schema["window"]["seconds"])
    ref = schema["direction_reference_ip"]
    sid = session_id or os.path.splitext(os.path.basename(pcap_path))[0]
    buckets = defaultdict(list)
    for t, orig_len, frame, link in read_pcap(pcap_path):
        r = parse_frame(frame, link)
        if r is None:
            continue
        r["t"] = t
        r["len"] = orig_len
        # L4 payload derived from ORIGINAL frame length => snaplen-independent
        hdr = 14 + r.get("_l3hdr", 20) + r.get("_l4hdr", 0)
        r["payload"] = max(0, orig_len - hdr) if r["proto"] in (6, 17) else 0
        buckets[int(math.floor(t / W))].append(r)
    out = []
    for widx in sorted(buckets):
        recs = buckets[widx]
        out.append({
            "session_id": sid,
            "window_start": widx * W,
            "packet_count": len(recs),
            # v2.0: group at session granularity (v1 used session|10s block, which let
            # windows of the same session leak across train/val/test)
            "group_key": f"{sid}",
            "features": window_vector(recs, W, ref).astype(np.float32),
            # v6: event counters for event-grounded labels / audits (NOT model features)
            "n_inj_req": sum(1 for r in recs if r.get("inj_req")),
            "n_arp_spoof": sum(1 for r in recs if r.get("arp_spoof")),
            "n_peer_pkts": sum(1 for r in recs if r.get("peer_pkt")),
        })
    return out


def label_windows(windows, intervals, schema, default_label="Normal"):
    """Assign labels by overlap ratio with recorded attack time intervals.

    intervals: [{"t_start", "t_end", "label"}]. Boundary windows
    (normal_overlap < r < attack_overlap) are marked ambiguous and dropped.
    """
    W = float(schema["window"]["seconds"])
    a_th = float(schema["labels"]["attack_overlap_min"])
    n_th = float(schema["labels"]["normal_overlap_max"])
    kept, dropped = [], []
    for w in windows:
        a, b = w["window_start"], w["window_start"] + W
        best, best_r = default_label, 0.0
        for it in intervals:
            if it["label"] == default_label:
                continue
            ov = max(0.0, min(b, float(it["t_end"])) - max(a, float(it["t_start"])))
            r = ov / W
            if r > best_r:
                best, best_r = it["label"], r
        rec = dict(w)
        rec["overlap"] = best_r
        if best_r >= a_th:
            rec["label"] = best
            kept.append(rec)
        elif best_r <= n_th:
            rec["label"] = default_label
            kept.append(rec)
        else:
            rec["label"] = "ambiguous"
            dropped.append(rec)
    return kept, dropped


def self_test():
    s = {"window": {"seconds": 1.0, "group_block_s": 10},
         "direction_reference_ip": "10.200.0.2"}
    # synthetic, no network needed
    recs = [
        {"t": 0.1, "len": 100, "payload": 40, "src": "10.200.0.2", "dst": "10.200.0.1",
         "proto": 6, "dport": 80, "syn": 1, "ack": 0, "fin": 0, "rst": 0, "psh": 0,
         "urg": 0, "arp": 0},
        {"t": 0.4, "len": 200, "payload": 140, "src": "10.200.0.1", "dst": "10.200.0.2",
         "proto": 6, "dport": 80, "syn": 0, "ack": 1, "fin": 0, "rst": 0, "psh": 0,
         "urg": 0, "arp": 0},
    ]
    v = window_vector(recs, 1.0, "10.200.0.2")
    assert v.shape == (32,) and np.isfinite(v).all()
    assert v[0] == 150.0 and v[12] == 2.0 and v[16] == 1.0 and v[17] == 1.0 and v[21] == 0.0
    # v31 counts only victim-facing dst ports (rec1 has dst != ref, rec2 dst == ref)
    assert v[23] == 1 and v[24] == 1 and v[31] == 1
    # v2.0 smoothing: fwd/(bwd+1) and fwd_bytes/(bwd_bytes+1)
    assert abs(v[25] - 0.5) < 1e-9 and abs(v[26] - 100.0 / 201.0) < 1e-9
    # a SYN+ACK packet must increment tcp_synack_count
    recs2 = [dict(recs[1], ack=1, syn=1)]
    v2 = window_vector(recs2, 1.0, "10.200.0.2")
    assert v2[16] == 1.0 and v2[17] == 1.0 and v2[21] == 1.0
    rule = {"window": {"seconds": 1.0},
            "labels": {"attack_overlap_min": 0.9, "normal_overlap_max": 0.1}}
    ws = [{"window_start": 0.0}, {"window_start": 1.0}, {"window_start": 2.0}]
    kept, dropped = label_windows(ws, [{"t_start": 0.95, "t_end": 2.95, "label": "MITM"}], rule)
    assert [k["label"] for k in kept] == ["Normal", "MITM", "MITM"] and not dropped
    kept, dropped = label_windows(ws, [{"t_start": 0.5, "t_end": 1.4, "label": "MITM"}], rule)
    assert [k["label"] for k in kept] == ["Normal"] and len(dropped) == 2, \
        "boundary windows must be dropped"
    print("self-test OK: 32 features, deterministic stats, boundary-window rule")


def main():
    ap = argparse.ArgumentParser(description="Testbed-B pcap -> 32-dim window vectors")
    ap.add_argument("--pcap")
    ap.add_argument("--schema", default=os.path.join(os.path.dirname(__file__),
                                                     "..", "feature_schema.json"))
    ap.add_argument("--out", help="write windows as JSON")
    ap.add_argument("--session-id")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.pcap:
        ap.error("--pcap required (or --self-test)")
    s = load_schema(a.schema)
    ws = extract_windows(a.pcap, s, a.session_id)
    payload = {"pcap": os.path.basename(a.pcap), "schema_version": s.get("version"),
               "dim": 32, "windows": [
                   {"window_start": w["window_start"], "packet_count": w["packet_count"],
                    "group_key": w["group_key"],
                    "features": [float(x) for x in w["features"]]} for w in ws]}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        print(f"{a.pcap}: {len(ws)} windows -> {a.out}")
    else:
        print(json.dumps(payload))


if __name__ == "__main__":
    main()
