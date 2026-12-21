#!/usr/bin/env python3
"""Read-only after-action diagnostics for the testbed-B v2 experiment (session-level
5-fold leave-one-round-per-class-out). Pure stdlib.

    python scripts/review_real_traffic_v2.py

Sections:
  A fold/session structure (zero session overlap; each session test exactly once)
  B Normal class composition (pure sessions vs attack-session pre/post windows)
  C attack window actual durations
  D zero-variance features
  E single-feature one-vs-rest AUC (all rows; each row is out-of-fold once)
  F key feature distributions by class
  G perfect-separation checks
  H LOSO 1-NN distance / accuracy
  I count-signature duplicates
  J within-session temporal correlation
  K MITM pcap evidence
  L per-round parameter variation (does the generator fingerprint remain?)
  M unique_dst_port_count direction check (DDoS pcap)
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
fold = [int(r["fold_test"]) for r in rows]
rnd = [int(r["round"]) for r in rows]
W = [float(r["window_start"]) for r in rows]
FOLDS = int(schema["fold_protocol"]["folds"])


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


print("==== A. FOLD/SESSION STRUCTURE (session-level LOSO) ====")
all_sess = sorted(set(sess))
print("sessions:", len(all_sess), "rows:", len(rows), "classes:", classes)
seen_test = Counter()
for f in range(FOLDS):
    te_s = {s for s, fo in zip(sess, fold) if fo == f}
    va_s = {s for s, fo in zip(sess, fold) if fo == (f + 1) % FOLDS}
    tr_s = {s for s, fo in zip(sess, fold) if fo not in (f, (f + 1) % FOLDS)}
    for s in te_s:
        seen_test[s] += 1
    print(f"  fold {f}: train_s={len(tr_s):2d} val_s={len(va_s):2d} test_s={len(te_s):2d} "
          f"overlap tr&te={len(tr_s & te_s)} tr&va={len(tr_s & va_s)} va&te={len(va_s & te_s)} "
          f"| rows test={sum(1 for fo in fold if fo == f)} "
          f"classes_test={dict(Counter(classes[y[i]] for i in range(len(y)) if fold[i] == f))}")
print("  each session is test exactly once:", set(seen_test.values()) == {1}, "sessions covered:", len(seen_test))
fr = schema["fold_protocol"].get("fold_rounds")
if fr:
    r2f = {int(r): f for f, rs in enumerate(fr) for r in rs}
    print("  fold_test == fold_rounds map for all rows:", all(fo == r2f[r] for fo, r in zip(fold, rnd)))
    ports = ["443", "8080", "80", "8000", "9000"]
    for f in range(FOLDS):
        tr = {r for r, fo in zip(rnd, fold) if fo not in (f, (f + 1) % FOLDS)}
        print(f"  fold {f} train rounds={sorted(tr)} DDoS ports={sorted({ports[(r - 1) % 5] for r in tr})} "
              f"injection_intervals={sorted({[0.7, 1.0, 0.5, 1.4][(r - 1) % 4] for r in tr})}")
else:
    print("  fold_test == (round-1)%5 for all rows:", all(fo == (r - 1) % FOLDS for fo, r in zip(fold, rnd)))

print("\n==== B. NORMAL CLASS COMPOSITION ====")
npairs = [(s, i) for i, (s, r) in enumerate(zip(sess, rows)) if r["label"] == "Normal"]
pure = sum(1 for s, _ in npairs if s.startswith("tb_normal"))
print("Normal total=%d; pure-normal-session=%d; from attack-session pre/post=%d" % (len(npairs), pure, len(npairs) - pure))
print("  pure Normal windows per session:", dict(Counter(s for s, _ in npairs if s.startswith("tb_normal"))))
print("  attack-session Normal windows per session:", dict(sorted(Counter(s for s, _ in npairs if not s.startswith("tb_normal")).items())))

print("\n==== C. ATTACK WINDOW ACTUAL DURATIONS ====")
man = json.load(open("results/capture_manifest.json", encoding="utf-8"))
durs = defaultdict(list)
for s in man["sessions"]:
    atk = [iv for iv in s["label_intervals"] if iv["label"] != "Normal"]
    if atk:
        durs[s["label"]].append(round(atk[0]["t_end"] - atk[0]["t_start"], 1))
for k, v in durs.items():
    print(f"  {k:24s} n={len(v)} min={min(v)} max={max(v)} mean={mean(v):.1f}")

print("\n==== D. ZERO-VARIANCE FEATURES ====")
z = []
for i, n in enumerate(fn):
    if std([x[i] for x in X]) == 0:
        z.append(n)
        print("  ZERO-VAR:", n, "value", X[0][i])
print("  zero-variance features:", z if z else "none")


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


print("\n==== E. SINGLE-FEATURE ONE-VS-REST AUC (all rows) ====")
for ci, c in enumerate(classes):
    yb = [1 if v == ci else 0 for v in y]
    res = []
    for fi, n in enumerate(fn):
        a = auc([X[i][fi] for i in range(len(X))], yb)
        if a == a:
            res.append((max(a, 1 - a), n, a))
    res.sort(reverse=True)
    print(f"  {c:24s} " + "; ".join(f"{n}={a:.3f}" for _, n, a in res[:5]))

print("\n==== F. KEY FEATURE MEANS [min,p5,p95,max] BY CLASS ====")
for k in ["pkt_rate_pps", "tcp_syn_count", "tcp_ack_count", "tcp_rst_count", "tcp_psh_count",
          "tcp_synack_count", "arp_pkt_count", "udp_pkt_count", "unique_dst_port_count",
          "payload_len_mean", "pkt_len_mean", "window_duration_s"]:
    if k not in fn:
        continue
    fi = fn.index(k)
    parts = []
    for ci, c in enumerate(classes):
        v = [X[i][fi] for i in range(len(X)) if y[i] == ci]
        parts.append(f"{c[:4]}={mean(v):.2f}[{min(v):.0f},{pct(v, .05):.0f},{pct(v, .95):.0f},{max(v):.0f}]")
    print(f"  {k:22s} " + " | ".join(parts))

print("\n==== G. PERFECT-SEPARATION (class range vs rest) ====")
none = True
for k in ["arp_pkt_count", "unique_dst_port_count", "tcp_syn_count", "tcp_rst_count",
          "tcp_synack_count", "window_duration_s", "payload_len_mean", "pkt_rate_pps"]:
    fi = fn.index(k)
    for ci, c in enumerate(classes):
        v = [X[i][fi] for i in range(len(X)) if y[i] == ci]
        rest = [X[i][fi] for i in range(len(X)) if y[i] != ci]
        if min(v) > pct(rest, .99) or max(v) < pct(rest, .01):
            none = False
            print(f"  {k:20s} {c:22s} cls[min,max]=[{min(v):.3f},{max(v):.3f}] rest[p1,p99]=[{pct(rest, .01):.3f},{pct(rest, .99):.3f}]")
if none:
    print("  none of these features separates a class from the rest at p99/p01")

print("\n==== H. LOSO 1-NN (per-fold scaler; fold scaler = train mean/std) ====")
mind, same = [], 0
n_tot = 0
for f in range(FOLDS):
    te = [i for i in range(len(X)) if fold[i] == f]
    tr = [i for i in range(len(X)) if fold[i] not in (f, (f + 1) % FOLDS)]
    d = len(fn)
    m = [mean([X[i][j] for i in tr]) for j in range(d)]
    s_ = [std([X[i][j] for i in tr]) or 1.0 for j in range(d)]
    Z = [[(X[i][j] - m[j]) / s_[j] for j in range(d)] for i in range(len(X))]
    for ti in te:
        j = min(tr, key=lambda j: dist(Z[ti], Z[j]))
        mind.append(dist(Z[ti], Z[j]))
        same += (y[ti] == y[j])
        n_tot += 1
print("  NN dist p10=%.3f p50=%.3f p90=%.3f max=%.3f" % (pct(mind, .1), med(mind), pct(mind, .9), max(mind)))
for th in [0.01, 0.05, 0.1, 0.25, 0.5]:
    print("  rows with NN dist < %.2f: %d / %d" % (th, sum(1 for v in mind if v < th), len(mind)))
print("  LOSO 1-NN accuracy: %.4f (n=%d)" % (same / n_tot, n_tot))

print("\n==== I. QUANTIZED (COUNT-SIGNATURE) DUPLICATES ====")
intcols = ["packet_count", "tcp_syn_count", "tcp_ack_count", "tcp_fin_count", "tcp_rst_count",
           "tcp_psh_count", "tcp_synack_count", "tcp_pkt_count", "udp_pkt_count",
           "icmp_pkt_count", "arp_pkt_count", "unique_dst_port_count", "fwd_pkt_count",
           "bwd_pkt_count"]
keys = [tuple(int(float(r[k])) for k in intcols) for r in rows]
kc = Counter(keys)
print("  unique count-signatures:", len(kc), "/", len(keys), "max repeat:", kc.most_common(1)[0][1])
print("  top repeats:", [(c, dict(Counter(classes[y[i]] for i in range(len(rows)) if keys[i] == k))) for k, c in kc.most_common(5)])
hit = 0
for f in range(FOLDS):
    trk = {keys[i] for i in range(len(keys)) if fold[i] not in (f, (f + 1) % FOLDS)}
    hit += sum(1 for i in range(len(keys)) if fold[i] == f and keys[i] in trk)
print("  rows whose count-signature appears in the same fold's train:", hit, "/", len(keys))

print("\n==== J. WITHIN-SESSION TEMPORAL CORRELATION (z-scored on all rows) ====")
m = [mean([X[i][j] for i in range(len(X))]) for j in range(len(fn))]
s_ = [std([X[i][j] for i in range(len(X))]) or 1.0 for j in range(len(fn))]
Zs = [[(X[i][j] - m[j]) / s_[j] for j in range(len(fn))] for i in range(len(X))]
sr = defaultdict(list)
for i, s in enumerate(sess):
    sr[s].append(i)
adj, far = [], []
for s, idxs in sr.items():
    idxs = sorted(idxs, key=lambda i: W[i])
    for a, b in zip(idxs, idxs[1:]):
        adj.append(dist(Zs[a], Zs[b]))
print("  adjacent-window dist p50=%.3f mean=%.3f" % (med(adj), mean(adj)))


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
    if r["proto"] in (6, 17) and len(frame) >= off + 24:
        r["sport"], r["dport"] = struct.unpack("!HH", frame[off + 20:off + 24])
    return r


print("\n==== K. MITM pcap EVIDENCE ====")
ATT = "02:5a:5a:00:00:01"
for sid in ["tb_mitm_r1", "tb_normal_r1", "tb_ddos_r1", "tb_injection_r1"]:
    n = hij = arpr = 0
    for t, orig, frame, link in read_pcap(f"data/pcap/{sid}.pcap"):
        r = parse(frame, link)
        if r is None:
            continue
        n += 1
        if r["eth_dst"] == ATT and r["proto"] in (6, 17):
            hij += 1
        if r["arp"] and r["arp_op"] == 2:
            arpr += 1
    print(f"  {sid}: frames={n} eth_dst=attackerMAC={hij} arp_reply={arpr}")

print("\n==== L. PER-ROUND PARAMETER VARIATION (class mean of key features by round) ====")
for name, key in [("DDoS", "tcp_syn_count"), ("Information_Gathering", "unique_dst_port_count"),
                  ("Injection", "tcp_psh_count"), ("MITM", "arp_pkt_count"), ("Normal", "pkt_rate_pps")]:
    fi = fn.index(key)
    by_r = defaultdict(list)
    for i in range(len(X)):
        if classes[y[i]] == name and rows[i]["label"] == name:
            by_r[rnd[i]].append(X[i][fi])
    print(f"  {name:22s} {key:22s} " + " ".join(f"r{r}={mean(by_r[r]):.1f}" for r in sorted(by_r)))
    print(f"  {'':22s} {'':22s} distinct round means: {len({round(mean(v), 1) for v in by_r.values()})}/{len(by_r)}")

print("\n==== M. unique_dst_port_count DIRECTION CHECK (DDoS window) ====")
bywin = {}
for t, orig, frame, link in read_pcap("data/pcap/tb_ddos_r2.pcap"):
    r = parse(frame, 1)
    if r is None or r["proto"] != 6:
        continue
    bywin.setdefault(int(t), []).append((r["src"], r["dst"], r["dport"]))
k = sorted(bywin)[len(bywin) // 2]
recs = bywin[k]
to_victim = {r[2] for r in recs if r[1] == "10.200.0.2"}
print(f"  window={k} n={len(recs)} unique dport to victim(dst==10.200.0.2)={len(to_victim)} {sorted(to_victim)[:8]} "
      f"| all dports={len({r[2] for r in recs})}")
