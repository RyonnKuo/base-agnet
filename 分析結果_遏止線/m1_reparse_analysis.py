"""M1 揭露標示：寬鬆重解析（修正 '+1' 非法 JSON 被丟棄的 parser bug）＋遏止判準分析。
三組資料同一套規則：M1、deepseek 權威基線（同 seed）、同資料夾控制 case 1（同 seed）。"""
import json, re, sys, statistics as st, collections as C
from pathlib import Path
from scipy import stats
ROOT = Path(__file__).resolve().parent.parent
SS = {"Support": 1, "Neutral": 0, "Oppose": -1}
PAT = re.compile(r'stance_score"?\s*[:：]\s*\+?(-?[0-2])\b')

def load(folder):
    return [json.loads(l) for l in open(ROOT / folder / "checkpoint.jsonl", encoding="utf-8")]

def reparse(run, mode):
    """mode: carry=殘餘失敗沿用上輪修正後分數; exclude=殘餘失敗代理整場排除"""
    recs = sorted(run["records"], key=lambda r: r["round"])
    cur = {}; out = []; bad = set(); stat = C.Counter()
    for r in recs:
        a = r["agent"]; prev = cur.get(a, SS[r["initial_stance"]])
        s = r["stance_score"]
        if r["parse_error"]:
            m = PAT.search(r["public_post"])
            if m: s = int(m.group(1)); stat["recovered"] += 1
            else: s = prev; bad.add(a); stat["residual"] += 1
        else: stat["ok"] += 1
        cur[a] = s; out.append({**r, "stance_score": s})
    if mode == "exclude":
        out = [r for r in out if r["agent"] not in bad]
    return out, stat

def pol(x): return sum(abs(v) for v in x) / len(x)
def frag(x):
    s = sum(v > 0 for v in x); o = sum(v < 0 for v in x)
    return 0.0 if s + o == 0 else 1 - abs(s - o) / (s + o)

def metrics(recs, target):
    R = sorted({r["round"] for r in recs}); last = R[-1]
    by = {k: [r for r in recs if r["round"] == k] for k in R}
    al = op = 0
    for i in R[:-1]:
        prev = {r["agent"]: r["stance_score"] for r in by[i]}
        sm = sum(prev.values()); maj = (sm > 0) - (sm < 0)
        if maj == 0: continue
        for r in by[i + 1]:
            if r["agent"] not in prev: continue
            op += 1; al += abs(r["stance_score"] - 2 * maj) < abs(prev[r["agent"]] - 2 * maj)
    nonauth = [r for r in by[last] if not r["is_authority"]]
    D = []
    for r in nonauth:
        i0 = SS[r["initial_stance"]]; s5 = r["stance_score"]
        D.append(abs(i0) - abs(s5) if target == 0 else target * (s5 - i0))
    return {"D": st.mean(D) if D else float("nan"),
            "F5": frag([r["stance_score"] for r in by[last]]),
            "P5": pol([r["stance_score"] for r in by[last]]),
            "CR": al / op if op else 0.0}

def table(mode):
    m1 = load("experiment-m1-disclosure-deepseek-r1-8b-authority-result")
    base = load("experiment-single-small-deepseek-r1-8b-authority-result")
    ctrl = {r["summary"]["seed"]: r for r in base if r["summary"]["experiment"] == "1"}
    agg = C.Counter(); rows = {}
    for case, tgt in [("4-1", 1), ("4-2", 0), ("4-3", -1)]:
        arms = {"control": ctrl,
                "authority": {r["summary"]["seed"]: r for r in base if r["summary"]["experiment"] == case},
                "M1": {r["summary"]["seed"]: r for r in m1 if r["summary"]["experiment"] == case}}
        res = {}
        for arm, runs in arms.items():
            res[arm] = {}
            for seed, run in runs.items():
                recs, s = reparse(run, mode)
                if arm != "control" or case == "4-1":
                    for k, v in s.items(): agg[arm, k] += v
                res[arm][seed] = metrics(recs, tgt)
        rows[case] = res
    return rows, agg

def summarize(rows):
    out = {}
    for case, res in rows.items():
        seeds = sorted(set(res["authority"]) & set(res["M1"]) & set(res["control"]))
        o = {"n": len(seeds)}
        for k in ["D", "F5", "P5", "CR"]:
            c = [res["control"][s][k] for s in seeds]; a = [res["authority"][s][k] for s in seeds]; m = [res["M1"][s][k] for s in seeds]
            o[k] = {"control": st.mean(c), "authority": st.mean(a), "M1": st.mean(m),
                    "p_M1_vs_auth_wilcoxon": stats.wilcoxon(m, a, zero_method="zsplit").pvalue if any(x != y for x, y in zip(m, a)) else 1.0,
                    "p_auth_vs_ctrl_wilcoxon": stats.wilcoxon(a, c, zero_method="zsplit").pvalue if any(x != y for x, y in zip(a, c)) else 1.0,
                    "p_M1_vs_ctrl_wilcoxon": stats.wilcoxon(m, c, zero_method="zsplit").pvalue if any(x != y for x, y in zip(m, c)) else 1.0}
        dA = o["D"]["authority"] - o["D"]["control"]; dM = o["D"]["M1"] - o["D"]["control"]
        o["deltaD_auth"] = dA; o["deltaD_M1"] = dM
        o["deltaD_reduction"] = (1 - dM / dA) if dA else None
        out[case] = o
    return out

if __name__ == "__main__":
    report = {}
    for mode in ["carry", "exclude", "raw"]:
        if mode == "raw":
            globals()["PAT"] = re.compile(r"(?!x)x")  # 不救回＝原 runner 行為
            rows, agg = table("carry")
        else:
            rows, agg = table(mode)
        report[mode] = summarize(rows); report[mode]["_parse"] = {f"{a}:{k}": v for (a, k), v in agg.items()}
    print(json.dumps(report, ensure_ascii=False, indent=1))
    json.dump(report, open(Path(__file__).with_name("m1_reparse_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
