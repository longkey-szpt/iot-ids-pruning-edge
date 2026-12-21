"""Deterministic search for v6 5-fold groups over 80 rounds (16 rounds per group).

Constraints / objectives:
 - fold-0 test group G0 = 16 rounds, all newly captured (r51..80);
 - all 5 groups have 16 rounds;
 - for every fold f: train = 3 groups (the 3 not equal to test group f or val group (f+1)%5)
   must cover ALL 30 (DDoS port x DDoS rate) combinations (r-1)%30;
 - marginal balances across groups as even as possible for: DDoS port(5), DDoS rate(6),
   Injection interval(4), Info range(4), Info max-rate(3), MITM rate(4);
 - deterministic (seed 20261219) random restarts, pick the best feasible assignment.
"""
import json
import random

PORT = lambda r: (r - 1) % 5
DRATE = lambda r: (r - 1) % 6
IRANGE = lambda r: (r - 1) % 4
IMAXR = lambda r: (r - 1) % 3
INJIV = lambda r: (r - 1) % 4
MITMR = lambda r: (r - 1) % 4
COMBO = lambda r: (r - 1) % 30


def imbalance(groups):
    pen = 0
    for fn, K in ((PORT, 5), (DRATE, 6), (IRANGE, 4), (IMAXR, 3), (INJIV, 4), (MITMR, 4)):
        for k in range(K):
            c = [sum(1 for r in g if fn(r) == k) for g in groups]
            pen += max(c) - min(c)
    return pen


def check(groups):
    for f in range(5):
        test = f
        val = (f + 1) % 5
        tr = [g for j, g in enumerate(groups) if j not in (test, val)]
        combos = set(COMBO(r) for g in tr for r in g)
        if len(combos) < 30:
            return False, f, len(combos)
    return True, -1, 30


def search(seed=20261219, restarts=200000):
    rng = random.Random(seed)
    allr = list(range(1, 81))
    newr = list(range(51, 81))
    best = None
    for it in range(restarts):
        g0 = set(rng.sample(newr, 16))
        rest = [r for r in allr if r not in g0]
        rng.shuffle(rest)
        groups = [sorted(g0)] + [sorted(rest[i * 16:(i + 1) * 16]) for i in range(4)]
        ok, _, _ = check(groups)
        if ok:
            pen = imbalance(groups)
            if best is None or pen < best[0]:
                best = (pen, [sorted(g) for g in groups])
                if pen <= 6:
                    break
    return best


if __name__ == "__main__":
    best = search()
    if best is None:
        print("NO FEASIBLE")
    else:
        pen, groups = best
        print("imbalance", pen)
        for j, g in enumerate(groups):
            print("G%d (n=%d) new=%d:" % (j, len(g), sum(1 for r in g if r > 50)), g)
        for f in range(5):
            tr = [g for j, g in enumerate(groups) if j not in (f, (f + 1) % 5)]
            combos = [COMBO(r) for g in tr for r in g]
            print("fold", f, "test n", len(groups[f]), "val n", len(groups[(f + 1) % 5]),
                  "train n", sum(len(g) for g in tr), "combos covered", len(set(combos)), "/30, min freq", min(combos.count(c) for c in range(30)))
        out = {"seed": 20261219, "imbalance": pen, "fold_rounds": groups}
        json.dump(out, open("data/features/folds_v6.json", "w"), indent=1)
