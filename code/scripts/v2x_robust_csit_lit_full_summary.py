import csv, glob, json, numpy as np, os
code = r"E:\Graduation_project\mid-term\code"
rows=[]
for f in sorted(glob.glob(os.path.join(code,"results","zhao_robust_csit_lit_full","part_*.csv"))): rows+=list(csv.DictReader(open(f,encoding="utf-8-sig")))
for f in sorted(glob.glob(os.path.join(code,"results","zhao_robust_csit_lit_full_noma","part_*.csv"))): rows+=list(csv.DictReader(open(f,encoding="utf-8-sig")))
out={"n_states":480,"sigmas":[0.01,0.03,0.10,0.20,0.25]}
for a in out["sigmas"]:
    blk={}
    for s in ["rsma","sdma","noma"]:
        for m in ["nominal","robust"]:
            rr=[r for r in rows if float(r["sigma2"])==a and r["scheme"]==s and r["method"]==m]
            v=np.array([float(x["ergodic_sum_c"]) for x in rr])
            blk[f"{s}_{m}"]={"mean":float(v.mean()),"sd":float(v.std(ddof=1)),
                             "feasible":float(np.mean([float(x["feasible_rate"]) for x in rr])),
                             "p_c":float(np.mean([float(x["p_c"]) for x in rr]))}
    g=lambda s,m: blk[f"{s}_{m}"]["mean"]
    blk["gain_rsma_pct"]=(g("rsma","robust")/g("rsma","nominal")-1)*100
    blk["gain_sdma_pct"]=(g("sdma","robust")/g("sdma","nominal")-1)*100
    blk["ratio_nominal"]=g("rsma","nominal")/g("sdma","nominal")
    blk["ratio_robust"]=g("rsma","robust")/g("sdma","robust")
    blk["rsma_robust_over_noma_robust"]=g("rsma","robust")/g("noma","robust")
    out[f"sigma2_{a}"]=blk
with open(os.path.join(code,"results","zhao_robust_csit_lit_full","summary.json"),"w") as f: json.dump(out,f,indent=2)
b=out["sigma2_0.01"]
print("sigma2 0.01: rsma nom %.1f rob %.1f (%.1f%%) feas %.2f->%.2f p_c %.3f->%.3f"%(b["rsma_nominal"]["mean"],b["rsma_robust"]["mean"],b["gain_rsma_pct"],b["rsma_nominal"]["feasible"],b["rsma_robust"]["feasible"],b["rsma_nominal"]["p_c"],b["rsma_robust"]["p_c"]))
print("sdma nom %.1f rob %.1f; ratio %.2f -> %.2f; rsmarob/nomarob %.2f"%(b["sdma_nominal"]["mean"],b["sdma_robust"]["mean"],b["ratio_nominal"],b["ratio_robust"],b["rsma_robust_over_noma_robust"]))
print("sdma 0.01 nom sd %.1f rob sd %.1f"%(b["sdma_nominal"]["sd"],b["sdma_robust"]["sd"]))