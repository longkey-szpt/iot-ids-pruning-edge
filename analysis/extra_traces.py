#!/usr/bin/env python3
"""Run the pre-registered v8 extra prospective traces (trace 3..10) and the long normal run."""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pi_online as PO  # noqa: E402
import tb_common as C  # noqa: E402

TRACES = [
    ("trace3_s503", 503, "Info:53,Inj:80,DDoS:58,MITM:70,DDoS:62,Inj:66,Info:72,MITM:60,DDoS:76"),
    ("trace4_s507", 507, "DDoS:55,Info:64,MITM:77,Inj:61,DDoS:73,Info:80,MITM:68,Inj:74,DDoS:53"),
    ("trace5_s509", 509, "Inj:62,DDoS:72,MITM:55,Info:66,Inj:58,DDoS:80,MITM:76,Info:53,DDoS:77"),
    ("trace6_s511", 511, "DDoS:60,MITM:64,Inj:68,Info:70,DDoS:74,MITM:58,Inj:61,Info:80,DDoS:55"),
    ("trace7_s513", 513, "Info:73,Inj:53,DDoS:66,MITM:62,DDoS:58,Inj:77,Info:60,MITM:80,DDoS:64"),
    ("trace8_s515", 515, "DDoS:70,Inj:76,MITM:53,Info:61,DDoS:68,MITM:72,Inj:55,Info:74,DDoS:73"),
    ("trace9_s517", 517, "Inj:58,DDoS:64,Info:76,MITM:66,Inj:72,DDoS:80,MITM:60,Info:62,DDoS:70"),
    ("trace10_s519", 519, "DDoS:77,MITM:74,Info:55,Inj:68,DDoS:61,Info:73,MITM:64,Inj:80,DDoS:53"),
]

if __name__ == "__main__":
    cfg = C.load_config()
    which = sys.argv[1] if len(sys.argv) > 1 else "traces"
    if which in ("traces", "all"):
        for tag, seed, phases in TRACES:
            rep_path = os.path.join(PO.OUTROOT, tag, "report.json")
            if os.path.isfile(rep_path):
                print("skip existing", tag, flush=True)
                continue
            t0 = time.time()
            try:
                PO.do_trace(cfg, tag, seed, phases)
            except Exception as e:  # noqa: BLE001
                print("TRACE FAILED", tag, repr(e), flush=True)
            print(f"[{tag}] took {time.time()-t0:.1f}s", flush=True)
    if which in ("normal", "all"):
        tag = "normal_s601"
        rep_path = os.path.join(PO.OUTROOT, tag, "report.json")
        if not os.path.isfile(rep_path):
            PO.do_normal(cfg, tag, 601, seconds=1800)
        else:
            print("skip existing", tag, flush=True)
