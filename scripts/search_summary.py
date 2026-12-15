#!/usr/bin/env python3
"""Summarize a --search-debug log of the vectorized search.

    python3 scripts/search_summary.py data/bp_fine/search_debug/debug.txt

Averages over every search in the log: how often our actual hand checks,
bets or shoves (what we play), the same for our whole range in the search
and in the blueprint, and how often the opponent shoves after our bets.
The pass line compares our lead (bet + all-in) with Slumbot's in big-blind
unopened spots: 15% on the flop, 30% on the turn (--street=flop|turn).
"""
import re
import sys

NUM = re.compile(r"-?\d+\.\d+")


def vec(text):
    return [float(x) for x in NUM.findall(text)]


def kinds(labels):
    """Map root action labels to check / bet / allin columns."""
    out = []
    for a in labels:
        if a.startswith("AllIn"):
            out.append("allin")
        elif a.startswith("Raise"):
            out.append("bet")
        elif a in ("Check", "Call"):
            out.append("check")
        else:
            out.append("fold")
    return out


def bucket(probs, ks):
    d = {"check": 0.0, "bet": 0.0, "allin": 0.0, "fold": 0.0}
    for p, k in zip(probs, ks):
        d[k] += p
    return d


def main(path):
    searches, iters, ms = 0, [], []
    sums = {"hand": {}, "range": {}, "blueprint": {}}
    opp_allin_s, opp_allin_b = [], []
    safe = []
    ks = None
    reply = None
    for line in open(path):
        m = re.match(r"vector search: (\d+) iterations in (\d+) ms.*root \[(.*)\]", line)
        if m:
            searches += 1
            iters.append(int(m.group(1)))
            ms.append(int(m.group(2)))
            ks = kinds(m.group(3).split())
            continue
        if ks is None:
            continue
        if line.startswith("  our hand:"):
            for k, v in bucket(vec(line), ks).items():
                sums["hand"][k] = sums["hand"].get(k, 0) + v
        elif line.startswith("  our range:"):
            s, b = line.split("blueprint")
            for name, part in (("range", s), ("blueprint", b)):
                for k, v in bucket(vec(part), ks).items():
                    sums[name][k] = sums[name].get(k, 0) + v
        elif line.startswith("  safe:"):
            safe.append(float(line.split()[1]))
        elif line.startswith("  after our"):
            m = re.search(r"opponent \[(.*)\]", line)
            reply = kinds(m.group(1).split()) if m and "Raise" in line.split(",")[0] else None
        elif line.startswith("    search") and reply:
            s, b = line.split("blueprint")
            opp_allin_s.append(bucket(vec(s), reply)["allin"])
            opp_allin_b.append(bucket(vec(b), reply)["allin"])
            reply = None
    if not searches:
        print("no vectorized searches in", path)
        return
    print(f"{searches} searches, {sum(iters) / searches:.0f} iterations avg "
          f"(min {min(iters)}), {sum(ms) / searches:.0f} ms avg")
    print(f"{'':12} {'check':>6} {'bet':>6} {'allin':>6}")
    for name, label in (("hand", "our hand"), ("range", "range srch"), ("blueprint", "range bp")):
        d = sums[name]
        print(f"{label:12} " + " ".join(f"{d.get(k, 0) / searches:6.2f}" for k in ("check", "bet", "allin")))
    if opp_allin_s:
        print(f"opponent shoves after our bets: search {sum(opp_allin_s) / len(opp_allin_s):.3f}, "
              f"blueprint {sum(opp_allin_b) / len(opp_allin_b):.3f}")
    if safe:
        print(f"safe search: {sum(safe) / len(safe):.2f} of the opponent's range takes its blueprint value (avg)")
    street = next((a.split("=", 1)[1] for a in sys.argv[2:] if a.startswith("--street=")), "flop")
    target = {"flop": 0.15, "turn": 0.30}[street]
    lead = (sums["hand"].get("bet", 0) + sums["hand"].get("allin", 0)) / searches
    print(f"pass (BB {street}): our lead {lead:.2f} vs Slumbot {target:.2f} -> "
          f"{'OK' if abs(lead - target) <= 0.10 else 'OFF'}")


if __name__ == "__main__":
    main(sys.argv[1])
