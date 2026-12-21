#!/usr/bin/env python3
"""Device-side ONLINE inference prototype (Raspberry Pi 5, numpy only).

    tcpdump -U -w - (live pcap stream)
      -> streaming 1 s epoch-aligned window aggregation (pcap_features.py)
      -> schema scaler -> edge_infer.forward -> alert record per window

No torch / onnxruntime / shap / scapy. The extractor and the forward pass are
byte-for-byte the same modules used by the training-side and L0 stages.

    python3 online_infer.py --iface br-tb --weights m2_weights.npz \
        --schema feature_schema.json --duration 55 --out alerts.jsonl --stats stats.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import pcap_features as PF  # noqa: E402
import edge_infer as EI     # noqa: E402

BPF = "(ip or arp) and not (host 192.168.1.102) and not (tcp port 22)"


def rss_kb():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return -1


def cpu_seconds():
    """Process CPU seconds (user + system), portable across Linux/Pi and Windows."""
    return float(time.process_time())


def _readn(out, n, deadline):
    """Read exactly n bytes with a 0.2 s poll; return None on EOF or deadline.

    A plain BufferedReader.read(n) blocks until n bytes arrive, which deadlocks
    the moment the traffic generator stops and no more packets are captured.
    select() keeps the duration check alive during silent periods.
    """
    import select
    try:
        fd = out.fileno()          # BytesIO in local unit checks raises here
    except Exception:              # noqa: BLE001
        fd = None
    buf = bytearray()
    while len(buf) < n:
        if time.monotonic() >= deadline:
            return None
        if fd is not None:
            readable, _, _ = select.select([fd], [], [], 0.2)
            if not readable:
                continue
        chunk = out.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def stream_records(proc, endian, ts_scale, deadline=None):
    """Yield (t, orig_len, frame, linktype) from tcpdump's live pcap stdout."""
    if deadline is None:
        deadline = float("inf")
    out = proc.stdout
    while time.monotonic() < deadline:
        rh = _readn(out, 16, deadline)
        if rh is None:
            break
        sec, frac, incl, orig = struct.unpack(endian + "IIII", rh)
        frame = _readn(out, incl, deadline)
        if frame is None:
            break
        yield sec + frac * ts_scale, int(orig), frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", default="br-tb")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--schema", required=True)
    ap.add_argument("--duration", type=float, default=55.0)
    ap.add_argument("--bpf", default=BPF)
    ap.add_argument("--snaplen", type=int, default=96)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--smooth-k", type=int, default=1,
                    help="causal rolling mean over the last k window logits (1=off)")
    ap.add_argument("--bias-json", default="",
                    help='optional JSON file with {"bias": [5 floats]} added to logits')
    a = ap.parse_args()
    bias = np.zeros(5, dtype=np.float32)
    if a.bias_json:
        with open(a.bias_json, "r", encoding="utf-8") as fh:
            bj = json.load(fh)
        bias = np.array(bj.get("bias", [0.0] * 5), dtype=np.float32)
        assert bias.shape == (5,), "bias must have 5 entries"
    smooth_k = max(1, int(a.smooth_k))

    schema = PF.load_schema(a.schema)
    W = float(schema["window"]["seconds"])
    ref = schema["direction_reference_ip"]
    classes = schema["label_encoding"]["classes"]
    layers, head, meta = EI.load_weights(a.weights)
    assert int(meta["meta_n_features"]) == 32

    pw = os.environ.get("TB_PI_PASSWORD", "")
    cmd = ["tcpdump", "-i", a.iface, "-s", str(a.snaplen), "-U", "-w", "-", a.bpf]
    if os.geteuid() != 0:
        if not pw:
            raise RuntimeError("need root or TB_PI_PASSWORD for tcpdump")
        cmd = ["sudo", "-S", "-p", ""] + cmd
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE if pw else None,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if pw:
        proc.stdin.write((pw + "\n").encode())
        proc.stdin.close()
    gh = proc.stdout.read(24)
    if len(gh) < 24 or gh[:4] not in PF.MAGIC:
        raise RuntimeError("bad pcap global header from tcpdump")
    endian, ts_scale = PF.MAGIC[gh[:4]]
    link = struct.unpack(endian + "HHiIII", gh[4:24])[-1]

    start = time.monotonic()
    cpu0 = cpu_seconds()
    cur_widx, cur_recs = None, []
    alerts, lat = [], []
    logit_hist = []
    total_packets = 0
    rss_peak = rss_kb()

    def flush(widx, recs, partial=False):
        if widx is None or not recs:
            return
        t0 = time.perf_counter()
        v = PF.window_vector(recs, W, ref).astype(np.float32)
        t1 = time.perf_counter()
        s = EI.scale_vectors(v.reshape(1, -1), schema)[0]
        t2 = time.perf_counter()
        logits = EI.forward(s, layers, head)
        t3 = time.perf_counter()
        raw_logits = np.asarray(logits, dtype=np.float32)
        logit_hist.append(raw_logits)
        used = logit_hist[-smooth_k:]
        smoothed = np.mean(np.stack(used), axis=0) + bias
        p_raw = int(raw_logits.argmax())
        p = int(smoothed.argmax())
        rec = {
            "window_start": float(widx * W), "packet_count": len(recs),
            "predicted": classes[p], "predicted_id": p,
            "raw_predicted": classes[p_raw], "raw_predicted_id": p_raw,
            "logits": [float(x) for x in raw_logits],
            "smoothed_logits": [float(x) for x in smoothed],
            "smooth_k": smooth_k, "n_smooth_used": len(used),
            "bias": [float(x) for x in bias],
            "feature_ms": round((t1 - t0) * 1000, 3),
            "scale_ms": round((t2 - t1) * 1000, 3),
            "infer_ms": round((t3 - t2) * 1000, 3),
            "total_ms": round((t3 - t0) * 1000, 3),
            "rss_kb": rss_kb(), "partial_window": partial,
        }
        alerts.append(rec)
        lat.append(rec["total_ms"])

    try:
        for t, orig_len, frame in stream_records(proc, endian, ts_scale,
                                                deadline=start + a.duration):
            if time.monotonic() - start >= a.duration:
                break
            r = PF.parse_frame(frame, link)
            if r is None:
                continue
            r["t"] = t
            r["len"] = orig_len
            hdr = 14 + r.get("_l3hdr", 20) + r.get("_l4hdr", 0)
            r["payload"] = max(0, orig_len - hdr) if r["proto"] in (6, 17) else 0
            widx = int(math.floor(t / W))
            if cur_widx is None:
                cur_widx = widx
            elif widx > cur_widx:
                flush(cur_widx, cur_recs)
                cur_widx, cur_recs = widx, []
            cur_recs.append(r)
            total_packets += 1
            rss_peak = max(rss_peak, rss_kb())
    finally:
        flush(cur_widx, cur_recs, partial=True)
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:                                    # noqa: BLE001
            proc.kill()
        wall = time.monotonic() - start
        cpu = cpu_seconds() - cpu0

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        for rec in alerts:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    a_sorted = sorted(lat)

    def pct(q):
        return float(a_sorted[min(len(a_sorted) - 1, int(q * len(a_sorted)))]) if a_sorted else 0.0
    stats = {
        "stage": "online_inference", "weights": os.path.basename(a.weights),
        "iface": a.iface, "bpf": a.bpf, "snaplen": a.snaplen,
        "window_s": W, "duration_requested_s": a.duration, "wall_s": round(wall, 2),
        "n_windows": len(alerts), "n_partial_windows": sum(x["partial_window"] for x in alerts),
        "total_packets": total_packets,
        "latency_ms": {"p50": pct(0.50), "p95": pct(0.95), "max": max(lat) if lat else 0.0,
                       "mean": float(np.mean(lat)) if lat else 0.0,
                       "feature_mean_ms": float(np.mean([x["feature_ms"] for x in alerts])) if alerts else 0.0,
                       "scale_mean_ms": float(np.mean([x["scale_ms"] for x in alerts])) if alerts else 0.0,
                       "infer_mean_ms": float(np.mean([x["infer_ms"] for x in alerts])) if alerts else 0.0},
        "rss_peak_kb": rss_peak, "rss_end_kb": rss_kb(),
        "cpu_process_s": round(cpu, 3), "cpu_fraction_of_wall": round(cpu / max(wall, 1e-6), 4),
        "predicted_counts": {c: sum(x["predicted"] == c for x in alerts) for c in classes},
        "raw_predicted_counts": {c: sum(x["raw_predicted"] == c for x in alerts) for c in classes},
        "postproc": {"smooth_k": smooth_k,
                     "bias": [float(x) for x in bias],
                     "rule": "causal rolling mean of last k raw window logits + additive bias -> argmax"},
        "python": sys.version.split()[0], "numpy": np.__version__,
    }
    with open(a.stats, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)
    print(f"ONLINE_DONE windows={len(alerts)} packets={total_packets} "
          f"p50={stats['latency_ms']['p50']:.2f}ms p95={stats['latency_ms']['p95']:.2f}ms "
          f"rss_peak={rss_peak}kB cpu={cpu:.2f}s")


if __name__ == "__main__":
    main()
