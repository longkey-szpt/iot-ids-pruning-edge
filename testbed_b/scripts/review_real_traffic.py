#!/usr/bin/env python3
"""Read-only after-action diagnostics for the testbed-B "real traffic" experiment.

Pure Python stdlib (no numpy) so it runs anywhere:
    python scripts/review_real_traffic.py

Sections:
  A split vs session (group granularity / leakage)
  B Normal class composition (pure sessions vs attack-session baselines)
  C attack window actual durations
  D zero-variance features
  E single-feature one-vs-rest AUC on TEST
  F key feature distributions by class
  G perfect-separation checks
  H near-duplicate / 1-NN distance test->train
  I quantized (count-signature) duplicates
  J within-session temporal correlation
  K MITM pcap evidence
  L leave-one-session-per-class-out (5 folds) 1-NN baseline
  M unique_dst_port_count direction pollution (DDoS pcap)
"""
import csv
import json
import os
import struct
from collections import Counter, defaultdict

TB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(TB)

schema = json.load(open("feature_schema.json", encoding="utf-8"))
classes = schema["label_encoding"]["classes"]
fn = [f["name"] for f in schema["features"]]
rows = list(csv.DictReader(open("data/features/testbed_b_windows.csv", encoding="utf-8")))
X = [[float(r[k]) for k in fn] for r in rows]
y = [classes.index(r["label"]) for r in rows]
sess = [r["session_id"] for r in rows]
split = [r["split"] for r in rows]
W = [float(r["window_start"]) for r in rows]


def mean(a):
    return sum(a) / len(a) if a else 0.0


def std(a):
    if not a:
        return 0.0
    m = mean(a)
    return (sum((v - m) ** 2 for v in a) / len(a)) ** 0.5


def med(a):
    a = sorted(a)
    n = len(a)
    if not n:
        return 0.0
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


def pct(a, q):
    a = sorted(a)
    if not a:
        return 0.0
    k = min(len(a) - 1, max(0, int(round((len(a) - 1) * q))))
    return a[k]


def dist(a, b):
    return sum((u - v) ** 2 for u, v in zip(a, b)) ** 0.5


print("==== A. SPLIT vs SESSION (group granularity) ====")
by_split = defaultdict(Counter)
for s, sp in zip(sess, split):
    by_split[sp][s] += 1
sets = {sp: set(c) for sp, c in by_split.items()}
print("sessions per split:", {k: len(v) for k, v in sets.items()})
print("train & test session overlap:", len(sets["train"] & sets["test"]), sorted(sets["train"] & sets["test"]))
print("train & val  session overlap:", len(sets["train"] & sets["val"]))
print("val   & test session overlap:", len(sets["val"] & sets["test"]))
print("test rows with session in train:", sum(1 for s, sp in zip(sess, split) if sp == "test" and s in sets["train"]), "/", split.count("test"))
print("val  rows with session in train:", sum(1 for s, sp in zip(sess, split) if sp == "val" and s in sets["train"]), "/", split.count("val"))
span = [s for s in sorted(set(sess)) if len({sp for ss, sp in zip(sess, split) if ss == s}) > 1]
print("sessions spanning >1 split:", len(span), "/", len(set(sess)))
print("group_key example:", rows[0]["group_key"])

print("\n==== B. NORMAL CLASS COMPOSITION ====")
npairs = [(s, i) for i, (s, r) in enumerate(zip(sess, rows)) if r["label"] == "Normal"]
pure = sum(1 for s, _ in npairs if s.startswith("tb_normal"))
print("Normal total=%d; pure-normal-session=%d; from ATTACK sessions=%d" % (len(npairs), pure, len(npairs) - pure))
for k, v in sorted(Counter(s for s, _ in npairs if not s.startswith("tb_normal")).items()):
    ws = sorted(W[i] for i in range(len(rows)) if sess[i] == k)
    print("  ", k, v, "Normal windows of", len(ws), "total windows")

print("\n==== C. ATTACK WINDOW ACTUAL DURATIONS ====")
man = json.load(open("results/capture_manifest.json", encoding="utf-8"))
for s in man["sessions"]:
    atk = [iv for iv in s["label_intervals"] if iv["label"] != "Normal"]
    if atk:
        print(f"  {s['id']:28s} {s['label']:24s} attack_dur={atk[0]['t_end'] - atk[0]['t_start']:5.2f}s cap_elapsed={s['elapsed_s']}s")

print("\n==== D. ZERO-VARIANCE FEATURES ====")
for i, n in enumerate(fn):
    v = [x[i] for x in X]
    if std(v) == 0:
        print("  ZERO-VAR all rows:", n, "value", v[0])

print("\n==== E. SINGLE-FEATURE ONE-VS-REST AUC ON TEST ====")


def auc(scores, labels):
    n = len(scores)
    idx = sorted(range(n), key=lambda i: scores[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and scores[idx[j + 1]] == scores[idx[i]]:
            j += 1
        avg = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[idx[k]] = avg
        i = j + 1
    n1 = sum(labels)
    n0 = n - n1
    if not n1 or not n0:
        return float("nan")
    return (sum(ranks[k] for k in range(n) if labels[k]) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


te_idx = [i for i, sp in enumerate(split) if sp == "test"]
for ci, c in enumerate(classes):
    yb = [1 if y[i] == ci else 0 for i in te_idx]
    res = []
    for fi, n in enumerate(fn):
        a = auc([X[i][fi] for i in te_idx], yb)
        if a == a:
            res.append((max(a, 1 - a), n, a))
    res.sort(reverse=True)
    print(f"  {c:24s} " + "; ".join(f"{n}={a:.3f}" for _, n, a in res[:5]))

print("\n==== F. KEY FEATURE MEANS [min,p5,p95,max] BY CLASS ====")
for k in ["pkt_rate_pps", "tcp_syn_count", "tcp_ack_count", "tcp_rst_count", "tcp_psh_count",
          "arp_pkt_count", "unique_dst_port_count", "payload_len_mean", "pkt_len_mean",
          "window_duration_s", "pkt_count"]:
    if k not in fn:
        continue
    fi = fn.index(k)
    parts = []
    for ci, c in enumerate(classes):
        v = [X[i][fi] for i in range(len(X)) if y[i] == ci]
        parts.append(f"{c[:4]}={mean(v):.2f}[{min(v):.0f},{pct(v, .05):.0f},{pct(v, .95):.0f},{max(v):.0f}]")
    print(f"  {k:22s} " + " | ".join(parts))

print("\n==== G. PERFECT-SEPARATION (class range vs rest) ====")
for k in ["arp_pkt_count", "unique_dst_port_count", "tcp_syn_count", "tcp_rst_count",
          "window_duration_s", "payload_len_mean"]:
    fi = fn.index(k)
    for ci, c in enumerate(classes):
        v = [X[i][fi] for i in range(len(X)) if y[i] == ci]
        rest = [X[i][fi] for i in range(len(X)) if y[i] != ci]
        if min(v) > pct(rest, .99) or max(v) < pct(rest, .01):
            print(f"  {k:20s} {c:22s} cls[min,max]=[{min(v):.3f},{max(v):.3f}] rest[p1,p99]=[{pct(rest, .01):.3f},{pct(rest, .99):.3f}]")

print("\n==== H. NEAR-DUPLICATE / 1-NN (scaled with schema train scaler) ====")
mu = schema["scaler"]["mean"]
sd = schema["scaler"]["scale"]
Xs = [[(X[i][j] - mu[j]) / sd[j] for j in range(len(fn))] for i in range(len(X))]
tr_idx = [i for i, sp in enumerate(split) if sp == "train"]
mind, nn = [], []
for ti in te_idx:
    d, j = min((dist(Xs[ti], Xs[j]), j) for j in tr_idx)
    mind.append(d)
    nn.append(j)
print("  test->train NN dist: min=%.4f p10=%.3f p50=%.3f p90=%.3f max=%.3f" % (min(mind), pct(mind, .1), med(mind), pct(mind, .9), max(mind)))
for th in [0.01, 0.05, 0.1, 0.25, 0.5]:
    print("  test rows NN dist < %.2f: %d / %d" % (th, sum(1 for d in mind if d < th), len(mind)))
print("  1-NN test accuracy: %.3f" % (sum(1 for k, ti in enumerate(te_idx) if y[nn[k]] == y[ti]) / len(te_idx)))

print("\n==== I. QUANTIZED (COUNT-SIGNATURE) DUPLICATES ====")
intcols = ["packet_count", "tcp_syn_count", "tcp_ack_count", "tcp_fin_count", "tcp_rst_count",
           "tcp_psh_count", "tcp_pkt_count", "udp_pkt_count", "icmp_pkt_count", "arp_pkt_count",
           "unique_dst_port_count", "fwd_pkt_count", "bwd_pkt_count"]
keys = [tuple(int(float(r[k])) for k in intcols if k in r) for r in rows]
kc = Counter(keys)
print("  unique count-signatures:", len(kc), "/", len(keys), "max repeat:", kc.most_common(1)[0][1])
print("  top repeats:", [(c, dict(Counter(classes[y[i]] for i in range(len(rows)) if keys[i] == k))) for k, c in kc.most_common(5)])
trk = set(keys[i] for i in tr_idx)
print("  test rows whose count-signature appears in train:", sum(1 for ti in te_idx if keys[ti] in trk), "/", len(te_idx))

print("\n==== J. WITHIN-SESSION TEMPORAL CORRELATION ====")
sr = defaultdict(list)
for i, s in enumerate(sess):
    sr[s].append(i)
adj, far = [], []
for s, idxs in sr.items():
    idxs = sorted(idxs, key=lambda i: W[i])
    for a, b in zip(idxs, idxs[1:]):
        adj.append(dist(Xs[a], Xs[b]))
    for k in range(0, len(idxs), 5):
        if k + 5 < len(idxs):
            far.append(dist(Xs[idxs[k]], Xs[idxs[k + 5]]))
print("  adjacent-window dist p50=%.3f mean=%.3f" % (med(adj), mean(adj)))
print("  5-window-apart dist  p50=%.3f mean=%.3f" % (med(far), mean(far)))


def read_pcap(path):
    with open(path, "rb") as fh:
        gh = fh.read(24)
        magic = gh[:4]
        if magic == b"\xd4\xc3\xb2\xa1":
            endian, ts_scale = "<", 1e-6
        elif magic == b"\xa1\xb2\xc3\xd4":
            endian, ts_scale = ">", 1e-6
        elif magic == b"\x4d\x3c\xb2\xa1":
            endian, ts_scale = "<", 1e-9
        elif magic == b"\xa1\xb2\x3c\x4d":
            endian, ts_scale = ">", 1e-9
        else:
            raise ValueError("unsupported pcap magic")
        link = struct.unpack(endian + "HHiIII", gh[4:24])[5]
        while True:
            rh = fh.read(16)
            if len(rh) < 16:
                break
            sec, frac, incl, orig = struct.unpack(endian + "IIII", rh)
            frame = fh.read(incl)
            if len(frame) < incl:
                break
            yield sec + frac * ts_scale, orig, frame, link


def parse(frame, link=1):
    if link != 1 or len(frame) < 14:
        return None
    et = struct.unpack("!H", frame[12:14])[0]
    off = 14
    r = {"eth_dst": ":".join(f"{x:02x}" for x in frame[0:6]),
         "eth_src": ":".join(f"{x:02x}" for x in frame[6:12]),
         "arp": 0, "arp_op": 0, "src": "", "dst": "", "proto": 0, "sport": 0, "dport": 0}
    if et == 0x0806:
        if len(frame) < off + 28:
            return None
        r["arp"] = 1
        r["arp_op"] = struct.unpack("!H", frame[off + 6:off + 8])[0]
        return r
    if et != 0x0800 or len(frame) < off + 20:
        return None
    r["proto"] = frame[off + 9]
    r["src"] = ".".join(str(x) for x in frame[off + 12:off + 16])
    r["dst"] = ".".join(str(x) for x in frame[off + 16:off + 20])
    if r["proto"] == 6 and len(frame) >= off + 24:
        r["sport"], r["dport"] = struct.unpack("!HH", frame[off + 20:off + 24])
    elif r["proto"] == 17 and len(frame) >= off + 28:
        r["sport"], r["dport"] = struct.unpack("!HH", frame[off + 20:off + 24])
    return r


print("\n==== K. MITM pcap EVIDENCE ====")
ATT = "02:5a:5a:00:00:01"
for sid in ["tb_mitm_r1", "tb_normal_r1", "tb_ddos_r1"]:
    n = hij = fwd = arpr = 0
    pairs = Counter()
    for t, orig, frame, link in read_pcap(f"data/pcap/{sid}.pcap"):
        r = parse(frame, link)
        if r is None:
            continue
        n += 1
        if r["eth_dst"] == ATT:
            hij += 1
        if r["eth_src"] == ATT and r["proto"] in (6, 17):
            fwd += 1
        if r["arp"] and r["arp_op"] == 2:
            arpr += 1
        if r["eth_dst"] == ATT and r["proto"] in (6, 17):
            pairs[(r["src"], r["dst"])] += 1
    print(f"  {sid}: frames={n} eth_dst=attackerMAC={hij} data_src=attackerMAC={fwd} arp_reply={arpr} top_hijacked_pairs={dict(pairs.most_common(3))}")

print("\n==== L. LEAVE-ONE-SESSION-PER-CLASS-OUT (5 folds) 1-NN ====")
rounds = ["r1", "r2", "r3", "r4", "r5"]
all_t, all_p = [], []
for k in rounds:
    te = [i for i, s in enumerate(sess) if s[-2:] == k]
    tr = [i for i, s in enumerate(sess) if s[-2:] != k]
    d = len(fn)
    m = [sum(X[i][j] for i in tr) / len(tr) for j in range(d)]
    s_ = [(sum((X[i][j] - m[j]) ** 2 for i in tr) / len(tr)) ** 0.5 or 1.0 for j in range(d)]
    Z = [[(X[i][j] - m[j]) / s_[j] for j in range(d)] for i in range(len(X))]
    for ti in te:
        j = min(tr, key=lambda j: dist(Z[ti], Z[j]))
        all_t.append(y[ti])
        all_p.append(y[j])
f1s = []
for ci, c in enumerate(classes):
    tp = sum(1 for t, p in zip(all_t, all_p) if t == ci and p == ci)
    fp = sum(1 for t, p in zip(all_t, all_p) if t != ci and p == ci)
    fnn = sum(1 for t, p in zip(all_t, all_p) if t == ci and p != ci)
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fnn) if tp + fnn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    f1s.append(f1)
    print(f"  {c:24s} support={tp + fnn:3d} recall={rc:.3f} precision={pr:.3f} f1={f1:.3f}")
print("  macro-F1=%.3f acc=%.3f n=%d" % (sum(f1s) / len(f1s), sum(1 for t, p in zip(all_t, all_p) if t == p) / len(all_t), len(all_t)))
print("  fold sizes:", {k: sum(1 for s in sess if s[-2:] == k) for k in rounds})

print("\n==== M. unique_dst_port_count DIRECTION POLLUTION (tb_ddos_r2, 1 window) ====")
bywin = {}
for t, orig, frame, link in read_pcap("data/pcap/tb_ddos_r2.pcap"):
    r = parse(frame, 1)
    if r is None or r["proto"] != 6:
        continue
    bywin.setdefault(int(t), []).append((r["src"], r["sport"], r["dport"]))
k = sorted(bywin)[len(bywin) // 2]
recs = bywin[k]
a1 = {r[2] for r in recs if r[0] == "10.200.0.1"}
a2 = {r[2] for r in recs if r[0] == "10.200.0.2"}
print(f"  window={k} n={len(recs)} srcs={dict(Counter(r[0] for r in recs))}")
print(f"  unique dport from attacker(.1)={len(a1)} {sorted(a1)}; from victim(.2)={len(a2)}; all={len({r[2] for r in recs})}")
