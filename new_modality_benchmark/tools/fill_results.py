"""N6 / I7: fill the OURS rows of the result templates, ranks among published methods, derived ISBI means."""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SC = {"VESICLE": "ves", "RECEPTOR": "rec", "MICROTUBULE": "mic"}


def nudt():
    t = pd.read_csv(ROOT / "results_template_nudt_mirsdt.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    ev = json.loads((ROOT / "runs" / "nudt" / "TEST_FROZEN" / "eval.json").read_text())["eval"]
    o = t.method == "OURS"
    t.loc[o, "snr_le3_Pd_x1e-2"] = f"{ev['snr_le3']['Pd_x1e2']:.2f}"
    t.loc[o, "snr_le3_Fa_x1e-5"] = f"{ev['snr_le3']['Fa_x1e5']:.2f}"
    t.loc[o, "all_Pd_x1e-2"] = f"{ev['pooled']['Pd_x1e2']:.2f}"
    t.loc[o, "all_Fa_x1e-5"] = f"{ev['pooled']['Fa_x1e5']:.2f}"
    t.loc[o, "all_AUC"] = "n/a"
    t.to_csv(RES / "results_nudt_mirsdt.csv", index=False, encoding="utf-8-sig")
    pub = t[~o].copy()
    ranks = {}
    for col, better in (("snr_le3_Pd_x1e-2", "high"), ("all_Pd_x1e-2", "high"), ("snr_le3_Fa_x1e-5", "low"), ("all_Fa_x1e-5", "low")):
        v = float(t.loc[o, col].iloc[0])
        p = pub[col].astype(float)
        ranks[col] = int((p > v).sum() + 1) if better == "high" else int((p < v).sum() + 1)
        for g in ("classical", "single-frame deep", "multi-frame deep"):
            pg = pub[pub.group == g][col].astype(float)
            ranks[f"{col} within {g}"] = (int((pg > v).sum() + 1) if better == "high" else int((pg < v).sum() + 1), len(pg))
    return {"ours": t[o].iloc[0].to_dict(), "rank_among_24_published_plus_ours": ranks,
            "counts": {"all": [ev["pooled"]["true"], ev["pooled"]["targets"], ev["pooled"]["false_px"]],
                       "snr_le3": [ev["snr_le3"]["true"], ev["snr_le3"]["targets"], ev["snr_le3"]["false_px"]]},
            "per_sequence": ev["per_sequence"]}


def isbi():
    t = pd.read_csv(ROOT / "results_template_isbi2012_low.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    ev = json.loads((ROOT / "runs" / "isbi" / "TEST_FROZEN" / "eval.json").read_text())["per_sequence"]
    for i, r in t[t.method == "OURS"].iterrows():
        code = f"{SC[r.scenario]}{r.snr}"
        e = ev[code]
        t.loc[i, ["alpha", "beta", "jsc", "jsc_theta"]] = [repr(float(e[k])) for k in ("alpha", "beta", "JSC", "JSC_theta")]
        t.loc[i, "rmse"] = "n/a"
        t.loc[i, ["tp_pos", "fn_pos", "fp_pos"]] = [str(e[k]) for k in ("TP", "FN", "FP")]
        t.loc[i, ["tp_trk", "fn_trk", "fp_trk"]] = [str(e[k]) for k in ("paired_tracks", "missed_tracks", "spurious_tracks")]
        t.loc[i, "source"] = "this work (frozen G5: k 0.75, ghost off, stitch max_gap 10)"
    t.to_csv(RES / "results_isbi2012_low.csv", index=False, encoding="utf-8-sig")
    num = t.copy()
    for c in ("alpha", "beta", "jsc", "jsc_theta", "rmse"):
        num[c] = pd.to_numeric(num[c], errors="coerce")
    num["snr"] = num.snr.astype(int)
    # GT point count check: TP + FN of OURS = published TP + FN of every method
    gt_ok = True
    for (sc, snr), g in num.groupby(["scenario", "snr"]):
        tot = (pd.to_numeric(g.tp_pos, errors="coerce") + pd.to_numeric(g.fn_pos, errors="coerce")).dropna().unique()
        gt_ok &= len(tot) == 1
    per = []
    for (sc, snr), g in num.groupby(["scenario", "snr"]):
        ours = g[g.method == "OURS"].iloc[0]
        pub = g[(g.method != "OURS") & g.alpha.notna()]
        per.append({"scenario": sc, "snr": snr, "n_reported": len(pub),
                    "ours_alpha": ours.alpha, "ours_beta": ours.beta,
                    "rank_alpha": int((pub.alpha > ours.alpha).sum() + 1), "rank_beta": int((pub.beta > ours.beta).sum() + 1),
                    "best_alpha": pub.alpha.max(), "best_beta": pub.beta.max(),
                    "median_published_alpha": float(pub.alpha.median()), "M12_alpha": float(pub[pub.method.str.startswith("M12")].alpha.iloc[0]) if (pub.method.str.startswith("M12")).any() else None})
    complete = [m for m, g in num[num.method != "OURS"].groupby("method") if g.alpha.notna().sum() == 12]
    rows = []
    for m in complete + ["OURS"]:
        g = num[num.method == m]
        rows.append({"method": m, **{f"mean_{c}": float(g[c].mean()) for c in ("alpha", "beta", "jsc", "jsc_theta")},
                     "mean_rmse": float(g.rmse.mean()) if m != "OURS" else None})
    mean_tab = pd.DataFrame(rows).sort_values("mean_alpha", ascending=False)
    snr7 = []
    for m in complete + ["OURS"]:
        g = num[(num.method == m) & (num.snr == 7)]
        snr7.append({"method": m, **{f"mean_{c}": float(g[c].mean()) for c in ("alpha", "beta", "jsc", "jsc_theta")}})
    snr7 = pd.DataFrame(snr7).sort_values("mean_alpha", ascending=False)
    snr74 = []
    for m in complete + ["OURS"]:
        g = num[(num.method == m) & (num.snr >= 4)]
        snr74.append({"method": m, **{f"mean_{c}": float(g[c].mean()) for c in ("alpha", "beta", "jsc", "jsc_theta")}})
    snr74 = pd.DataFrame(snr74).sort_values("mean_alpha", ascending=False)
    mean_tab.to_csv(RES / "isbi_derived_mean_12.csv", index=False)
    snr7.to_csv(RES / "isbi_derived_mean_snr7.csv", index=False)
    snr74.to_csv(RES / "isbi_derived_mean_snr7_4.csv", index=False)
    pd.DataFrame(per).to_csv(RES / "isbi_ranks_per_sequence.csv", index=False)
    return {"gt_counts_consistent": bool(gt_ok), "per_sequence": per, "mean12": rows, "complete_methods": complete,
            "mean_snr7": snr7.to_dict("records"), "mean_snr7_4": snr74.to_dict("records")}


if __name__ == "__main__":
    out = {"nudt": nudt(), "isbi": isbi()}
    (RES / "final_summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"nudt_ours": out["nudt"]["ours"], "nudt_ranks": out["nudt"]["rank_among_24_published_plus_ours"],
                      "isbi_gt_ok": out["isbi"]["gt_counts_consistent"]}, indent=1, default=float))
    print(pd.DataFrame(out["isbi"]["per_sequence"]).round(3).to_string())
    print(pd.DataFrame(out["isbi"]["mean12"]).round(3).to_string())
    print(pd.DataFrame(out["isbi"]["mean_snr7"]).round(3).to_string())
    print(pd.DataFrame(out["isbi"]["mean_snr7_4"]).round(3).to_string())
