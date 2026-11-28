"""Literature recovery: the share of the 697 literature-confirmed splice-altering variants (all splice-altering with
experimental support, none in training) that MetaSplice v2.0 scores at or above the candidate rule's PP3 threshold
(the PP3 Supporting threshold derived by S15_lower_bound_prior.py, read from results/S15_thresholds.tsv), overall and
by region, with the deep-intronic sensitivity set (Deep Intronic 130; sensitivity set 114).

Writes results/literature_recovery.txt.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, REGIONS, Tee, deep_intronic_sensitivity, load_literature, pp3_threshold, score

EXPECTED = {"all regions": 697, "Deep Intronic": 130, "Deep Intronic, sensitivity set": 114}    # recorded counts


def main():
    t = pp3_threshold()
    log = Tee(f"{OUT}/results/literature_recovery.txt")
    log("=" * 88)
    log("LITERATURE RECOVERY -- MetaSplice v2.0 on literature-confirmed splice-altering variants")
    log("=" * 88)
    log(f"PP3 threshold (candidate rule; results/S15_thresholds.tsv): {t!r}")
    lit = load_literature()
    lit["MetaSplice"] = score(lit)
    groups = [("all regions", lit.index == lit.index)]
    for reg in REGIONS:
        groups.append((reg, (lit.region == reg).values))
        if reg == "Deep Intronic":
            groups.append(("Deep Intronic, sensitivity set", deep_intronic_sensitivity(lit).values))
    for name, n in EXPECTED.items():
        got = int(dict(groups)[name].sum())
        if got != n:
            raise SystemExit(f"{name}: {got} variants; recorded {n}")
    log(f"  {'subset':<32}{'n':>6}{'>= PP3 threshold':>20}")
    for name, m in groups:
        s = lit.MetaSplice.values[m]
        log(f"  {name:<32}{len(s):>6}{f'{int((s >= t).sum())} ({(s >= t).mean():.1%})':>20}")
    log.close()


if __name__ == "__main__":
    main()
