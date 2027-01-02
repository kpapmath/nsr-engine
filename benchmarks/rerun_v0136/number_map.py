"""Where each Section 4 number sits in the .docx, and which metric replaces it.

(location, the text as printed in the paper, section, metric key, format)
format: "4" -> 4 decimals, "2" -> 2 decimals, "1" -> 1 decimal, "0" -> integer,
"pct1" -> percent with 1 decimal, "pct0" -> percent, "p" -> p-value (2 sig.),
"x" -> factor with 1 decimal, "s4" -> signed 4 decimals, "s3" -> signed 3.
"""
NUMBERS = [
    # ---------------- 4.2 / Table 4.2 / Findings 1-4
    ("Table 4.2, NSR row", "0.9937", "lib", "nsr.med_r2.10k", "4"),
    ("Table 4.2, NSR row", "0.9509", "lib", "nsr.med_r2.10M", "4"),
    ("Table 4.2, NSR row", "4.77", "lib", "nsr.rank.10k", "2"),
    ("Table 4.2, NSR row", "5.28", "lib", "nsr.rank.10M", "2"),
    ("Table 4.2, NSR row", "6.6", "lib", "nsr.s_fit.10k", "1"),
    ("Table 4.2, NSR row", "30.3", "lib", "nsr.s_fit.10M", "1"),
    ("Table 4.2, NSR row (R2<0)", "0", "lib", "nsr.neg_total", "0"),
    ("Table 4.2, full-data row", "0.9723", "lib", "nsr_full.med_r2.10M", "4"),
    ("Table 4.2, full-data row", "5.22", "lib", "nsr_full.rank.10M", "2"),
    ("Table 4.2, full-data row", "663.3", "lib", "nsr_full.s_fit.10M", "1"),
    ("Table 4.2, PySINDy rank 10k", "2.73", "lib", "pysindy.rank.10k", "2"),
    ("Table 4.2, PySINDy rank 10M", "2.26", "lib", "pysindy.rank.10M", "2"),
    ("Table 4.2, PySR rank 10k", "2.38", "lib", "pysr.rank.10k", "2"),
    ("Table 4.2, PySR rank 10M", "1.97", "lib", "pysr.rank.10M", "2"),
    ("Table 4.2, Operon rank 10k", "3.02", "lib", "operon.rank.10k", "2"),
    ("Table 4.2, Operon rank 10M", "3.41", "lib", "operon.rank.10M", "2"),
    ("Table 4.2, gplearn rank 10k", "2.10", "lib", "gplearn.rank.10k", "2"),
    ("Table 4.2, gplearn rank 10M", "2.87", "lib", "gplearn.rank.10M", "2"),
    ("Finding 1, chi-square 10k", "213.58", "lib", "friedman.chi2.10k", "2"),
    ("Finding 1, p 10k", "4.5e-45", "lib", "friedman.p.10k", "p"),
    ("Finding 1, chi-square 10M", "367.17", "lib", "friedman.chi2.10M", "2"),
    ("Finding 1, p 10M", "3.5e-77", "lib", "friedman.p.10M", "p"),
    ("Finding 2, product at 10M", "0.9918", "lib", "eq.product.nsr.med_r2.10M", "4"),
    ("Finding 2, square at 10M", "0.9918", "lib", "eq.square.nsr.med_r2.10M", "4"),
    ("Finding 2, square_plus_linear", "0.9867", "lib", "eq.square_plus_linear.nsr.med_r2.10M", "4"),
    ("Finding 2, damped_product (full-data)", "0.8766", "lib", "eq.damped_product.nsr_full.med_r2.10M", "4"),
    ("Finding 2, bilinear_plus_linear", "0.6862", "lib", "eq.bilinear_plus_linear.nsr.med_r2.10M", "4"),
    ("Finding 2, poly_trig_mix", "0.8436", "lib", "eq.poly_trig_mix.nsr.med_r2.10M", "4"),
    ("Finding 3, cost factor NSR", "4.6", "lib", "nsr.cost_factor", "x"),
    ("Finding 4, median change full vs subsampled", "0.0000", "lib", "full_vs_sub.median_delta", "s4"),
    ("Finding 4, Wilcoxon p", "0.18", "lib", "full_vs_sub.p", "p"),
    ("Finding 4, cells better", "28", "lib", "full_vs_sub.better", "0"),
    ("Finding 4, cells worse", "30", "lib", "full_vs_sub.worse", "0"),
    ("Finding 4, cost 30.3 -> 663.3 s", "22-fold", "lib", "full_vs_sub.cost_factor", "x"),
    # ---------------- 4.3 / Table 4.3 / Findings 5-7
    ("Table 4.3, boosted row", "0.9930", "ts", "nsr.med_r2.10M", "4"),
    ("Table 4.3, boosted row (support)", "46.7%", "ts", "nsr.support.10M", "pct1"),
    ("Table 4.3, boosted row (function)", "0.0%", "ts", "nsr.fn.10M", "pct1"),
    ("Table 4.3, boosted row (ceiling)", "43.3%", "ts", "nsr.ceiling.10M", "pct1"),
    ("Table 4.3, boosted row (rank)", "2.72", "ts", "nsr.rank.10M", "2"),
    ("Table 4.3, boosted row (s/fit)", "135.5", "ts", "nsr.s_fit.10M", "1"),
    ("Table 4.3, full-data row", "0.9930", "ts", "nsr_full.med_r2.10M", "4"),
    ("Table 4.3, full-data row (support)", "46.7%", "ts", "nsr_full.support.10M", "pct1"),
    ("Table 4.3, full-data row (function)", "0.0%", "ts", "nsr_full.fn.10M", "pct1"),
    ("Table 4.3, full-data row (ceiling)", "26.7%", "ts", "nsr_full.ceiling.10M", "pct1"),
    ("Table 4.3, full-data row (rank)", "3.38", "ts", "nsr_full.rank.10M", "2"),
    ("Table 4.3, full-data row (s/fit)", "2049.5", "ts", "nsr_full.s_fit.10M", "1"),
    ("Table 4.3, PySINDy rank", "1.30", "ts", "pysindy.rank.10M", "2"),
    ("Table 4.3, PySR rank", "4.37", "ts", "pysr.rank.10M", "2"),
    ("Table 4.3, Operon rank", "3.70", "ts", "operon.rank.10M", "2"),
    ("Table 4.3, gplearn rank", "5.53", "ts", "gplearn.rank.10M", "2"),
    ("Finding 5, chi-square", "90.72", "ts", "friedman.chi2.10M", "2"),
    ("Finding 5, p", "4.7e-18", "ts", "friedman.p.10M", "p"),
    ("Finding 5, wins vs PySR (25 to 5)", "25", "ts", "h2h.pysr.wins", "0"),
    ("Finding 5, wins vs Operon (20 to 10)", "20", "ts", "h2h.operon.wins", "0"),
    ("Finding 6, NSR 10k->10M change", "+0.0015", "ts", "scale.nsr.median_delta", "s4"),
    ("Finding 6, its Wilcoxon p", "0.97", "ts", "scale.nsr.p", "p"),
    ("Finding 7, at noise ceiling", "43.3%", "ts", "nsr.ceiling.10M", "pct1"),
    ("Finding 7, support correct", "46.7%", "ts", "nsr.support.10M", "pct1"),
    ("Finding 7, function", "0%", "ts", "nsr.fn.10M", "pct1"),
    # ---------------- 4.4 / Table 4.4 / Findings 8-9
    ("4.4 text + Table 4.4, small-grammar best condition", "+0.0101", "pc", "best_cond.delta", "s4"),
    ("4.4 text + Table 4.4, its p", "0.13", "pc", "best_cond.p", "p"),
    ("4.4 text + Table 4.4, by formula p", "0.73", "pc", "by_formula.p", "p"),
    ("4.4 text, ladder distractor gap (60 iters)", "-0.039", "pc", "ladder.ds_gap.lo", "s3"),
    ("4.4 text, ladder distractor gap (1000 iters)", "-0.149", "pc", "ladder.ds_gap.hi", "s3"),
    ("4.4 text, ladder advantage (60 iters)", "+0.0145", "pc", "ladder.delta.lo", "s4"),
    ("4.4 text, ladder advantage (1000 iters)", "-0.0249", "pc", "ladder.delta.hi", "s4"),
    ("4.4 text, control distinct valid expressions", "53,829", "pc", "ladder.pool_random.hi", "0"),
    ("4.4 text, policy distinct valid expressions", "8,134", "pc", "ladder.pool_nsr.hi", "0"),
    ("Table 4.4, small-grammar redundant-operator gap", "-0.038", "pc", "distractor_gap", "s3"),
    ("Table 4.4 + Finding 8, mean advantage", "+0.0561", "conf", "mean", "s4"),
    ("Table 4.4 + Finding 8, median advantage", "+0.0352", "conf", "median", "s4"),
    ("Table 4.4 + Finding 8, targets won", "41", "conf", "wins", "0"),
    ("Table 4.4 + Finding 8, targets lost", "13", "conf", "losses", "0"),
    ("Finding 8, ties", "one", "conf", "ties", "0"),
    ("Table 4.4 + Finding 8, Wilcoxon p", "2.8e-05", "conf", "p", "p"),
    ("Finding 8, sign test p", "1.8e-04", "conf", "sign_p", "p"),
    ("Finding 8, winsorised 10%", "+0.0510", "conf", "winsor10", "s4"),
    ("Finding 8, excluding top 3", "+0.0382", "conf", "excl_top3", "s4"),
    ("Finding 8, bootstrap CI low", "+0.0268", "conf", "boot_lo", "s4"),
    ("Finding 8, bootstrap CI high", "+0.0867", "conf", "boot_hi", "s4"),
    ("Finding 8, failure rate", "2.0%", "conf", "fail_rate", "pct1"),
    ("Finding 8, failures policy", "five", "conf", "fail.nsr", "0"),
    ("Finding 8, failures control", "six", "conf", "fail.random", "0"),
    ("Finding 9, stratum 0.2-0.5", "+0.1191", "conf", "stratum.0.2-0.5.mean", "s4"),
    ("Finding 9, stratum 0.5-0.8", "+0.0930", "conf", "stratum.0.5-0.8.mean", "s4"),
    ("Finding 9, stratum 0.8-0.95", "+0.0026", "conf", "stratum.0.8-0.95.mean", "s4"),
    ("Finding 9, stratum > 0.95", "+0.0011", "conf", "stratum.>0.95.mean", "s4"),
    ("Table 4.4 + Finding 9, redundant-operator gap", "-0.0154 / 0.0154 fewer", "conf", "ds_gap", "s4"),
    # ---------------- 4.5
    ("4.5 text + Fig 4.4 caption, policy recovery", "49%", "nguyen", "policy.recovery", "pct0"),
    ("4.5 text + Fig 4.4 caption, control recovery", "9%", "nguyen", "random.recovery", "pct0"),
    ("4.5 text, policy mean best R2", "0.970", "nguyen", "policy.mean_r2", "3"),
    ("4.5 text, control mean best R2", "0.940", "nguyen", "random.mean_r2", "3"),
    ("4.5 text, paired cells", "57", "nguyen", "pairs", "0"),
    ("4.5 text, wins", "45", "nguyen", "wins", "0"),
    ("4.5 text, losses", "5", "nguyen", "losses", "0"),
    ("4.5 text, ties", "7", "nguyen", "ties", "0"),
    ("4.5 text, Wilcoxon p", "2e-07", "nguyen", "p", "p"),
    ("4.5 text, Nguyen-11 policy R2", "1.0", "nguyen", "bench.nguyen11.policy.r2", "3"),
    ("4.5 text, Nguyen-11 control R2", "0.64", "nguyen", "bench.nguyen11.random.r2", "2"),
    ("4.5 text, hparam mean R2 at lr 3e-4", "0.80", "nguyen", "hp.lr=0.0003.mean_r2", "2"),
    ("4.5 text, hparam mean R2 at lr 3e-3", "0.90", "nguyen", "hp.lr=0.003.mean_r2", "2"),
    # ---------------- 4.6
    ("Fig 4.5 caption, HV sweep", "0.817", "abl", "hv.sweep.ref1", "3"),
    ("Fig 4.5 caption, HV single-lambda", "0.780", "abl", "hv.single.ref1", "3"),
    ("Fig 4.5 caption, HV random", "0.810", "abl", "hv.random.ref1", "3"),
    ("4.6 text, sweep vs single HV gain", "0.04", "abl", "sweep_vs_single.gain", "s3"),
    ("4.6 text, sweep vs single cells won", "57%", "abl", "sweep_vs_single.win_share", "pct0"),
    ("4.6 text, sweep vs random HV gain", "0.008", "abl", "sweep_vs_random.gain", "s3"),
    ("4.6 text, sweep vs random cells won", "50%", "abl", "sweep_vs_random.win_share", "pct0"),
    ("4.6 text + Fig 4.5 caption + Sec 5, refinement median", "37%", "abl", "refine.median_reduction", "pct0"),
    ("4.6 text, refinement mean", "45%", "abl", "refine.mean_reduction", "pct0"),
    ("4.6 text + Fig 4.5 caption, fronts improved", "91%", "abl", "refine.improved_share", "pct0"),
]


def fmt(v, kind):
    import math
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    if kind == "p":
        return f"{v:.2g}" if v < 0.01 else f"{v:.2f}"
    if kind == "pct1":
        return f"{100*v:.1f}%"
    if kind == "pct0":
        return f"{100*v:.0f}%"
    if kind == "x":
        return f"{v:.1f}x"
    if kind == "0":
        return f"{int(round(v)):,}"
    if kind.startswith("s"):
        return f"{v:+.{int(kind[1:])}f}"
    return f"{v:.{int(kind)}f}"
