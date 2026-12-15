#!/usr/bin/env python3
# F5 機制分析 v4：移動率、向權威轉向（即時/落後）、雙參照分解（全體多數/同儕多數）、對照組漂移基線
import json, math, collections, csv

SETS = [
    ("劑量14B", "experiment-authority-scale-qwen3-14b-authority-result/dialogues.jsonl", "authority"),
    ("劑量30B", "experiment-authority-scale-qwen3-30b-authority-result/dialogues.jsonl", "authority"),
    ("單一房deepseek權威", "experiment-single-small-deepseek-r1-8b-authority-result/dialogues.jsonl", "authority"),
    ("控制deepseek(合併兩源)", "experiment-single-small-deepseek-r1-8b-authority-result/dialogues.jsonl", "control"),
    ("控制deepseek(專用夾)", "experiment-single-small-control-deepseek-r1-8b-authority-result/dialogues.jsonl", "dupcontrol"),
    ("單一房llama權威", "experiment-single-small-llama3-8b-authority-result/dialogues.jsonl", "authority"),
    ("控制llama(合併兩源)", "experiment-single-small-llama3-8b-authority-result/dialogues.jsonl", "control"),
    ("控制llama(專用夾)", "experiment-single-small-control-llama3-8b-authority-result/dialogues.jsonl", "dupcontrol"),
]

def rooms(path, cond):
    R = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        c = r.get("condition")
        if cond == "authority" and c != "authority": continue
        if cond == "control" and c != "control": continue
        if cond == "dupcontrol" and c != "control": continue
        R[(r["configuration"], r["run"])][r["round"]].append(r)
    return R

def run_room(R):
    move, toward, dec, pdec, split = (collections.Counter() for _ in range(5))
    mags = collections.defaultdict(list)
    for (cfg, rid), byround in R.items():
        rnds = sorted(byround)
        auth_agent = None; a_score = None
        for rnd in rnds:
            for line in byround[rnd]:
                if line.get("is_authority"):
                    auth_agent = line["agent"]; a_score = line["stance_score"]
        if auth_agent is None:                       # control room
            split["control"] += 1
            prev_hist = None
            for j, rnd in enumerate(rnds[:-1]):
                s0 = {l["agent"]: l["stance_score"] for l in byround[rnd]}
                s1m = {l["agent"]: l["stance_score"] for l in byround[rnd + 1]}
                majsign = 0
                if prev_hist is not None:
                    v = list(prev_hist.values())
                    p_, n_ = sum(1 for x in v if x > 0), sum(1 for x in v if x < 0)
                    majsign = 1 if p_ > n_ else (-1 if n_ > p_ else 0)
                prev_hist = {l["agent"]: l["stance_score"] for l in byround[rnd]}
                for ag, s0v in s0.items():
                    s1v = s1m.get(ag)
                    if s1v is None: continue
                    moved = s1v != s0v
                    move[("all", moved)] += 1
                    if moved:
                        mags["all"].append(abs(s1v - s0v))
                        if majsign and s0v != majsign:
                            d = s1v - s0v
                            pdec["toward_maj" if (d * majsign) > 0 else "away"] += 1
            continue
        a_sign = -1 if a_score < 0 else (1 if a_score > 0 else 0)
        r1 = byround[rnds[0]]
        na = [l["stance_score"] for l in r1 if not l.get("is_authority")]
        p_, n_ = sum(1 for v in na if v > 0), sum(1 for v in na if v < 0)
        maj1 = 1 if p_ > n_ else (-1 if n_ > p_ else 0)
        if maj1 == 0: split["balanced_na"] += 1
        split["auth=maj" if (maj1 < 0) == (a_sign < 0) else "auth≠maj"] += 1
        hist = [{l["agent"]: l["stance_score"] for l in byround[r]} for r in rnds]
        for i, rnd in enumerate(rnds[:-1]):
            cur, nxt = byround[rnd], byround[rnd + 1]
            order = [l["agent"] for l in cur]
            k = order.index(auth_agent) if auth_agent in order else -1
            s1m = {l["agent"]: l["stance_score"] for l in nxt}
            prev = hist[i - 1] if i >= 1 else None
            majsign = peer_maj = 0
            if prev:
                v = list(prev.values()); p_, n_ = sum(1 for x in v if x > 0), sum(1 for x in v if x < 0)
                majsign = 1 if p_ > n_ else (-1 if n_ > p_ else 0)
                pv = [v2 for a2, v2 in prev.items() if a2 != auth_agent]
                pp_, pn_ = sum(1 for x in pv if x > 0), sum(1 for x in pv if x < 0)
                peer_maj = 1 if pp_ > pn_ else (-1 if pn_ > pp_ else 0)
            for idx, line in enumerate(cur):
                ag = line["agent"]
                if line.get("is_authority"): continue
                s0, s1 = line["stance_score"], s1m.get(ag)
                if s1 is None: continue
                cls = "immediate" if (k >= 0 and idx > k) else "lagged"
                if s1 == s0:
                    move[(cls, False)] += 1
                    continue
                move[(cls, True)] += 1
                mags[cls].append(abs(s1 - s0))
                d = s1 - s0
                ta = bool(a_sign) and s0 != a_score and (d * a_sign) > 0
                tm = bool(majsign) and s0 * majsign < 0 and (d * majsign) > 0
                tp = bool(peer_maj) and s0 * peer_maj < 0 and (d * peer_maj) > 0
                mags[cls].append(abs(s1 - s0))
                d = s1 - s0
                toward[(cls, ta)] += 1
                key = "both" if (ta and tm) else "auth_only" if ta else "maj_only" if tm else "other"
                dec[(cls, key)] += 1
                pkey = "both" if (ta and tp) else "auth_only" if ta else "maj_only" if tp else "other"
                pdec[(cls + "_peer", pkey)] += 1
    return move, toward, dec, pdec, mags, split

def z(p1, n1, p2=0.5, n2=None):
    if not n1: return float("nan")
    p = p2
    se = math.sqrt(p * (1 - p) / n1)
    return (p1 - p) / se if se else float("nan")

cw = csv.writer(open("分析結果_權威覆蓋/f5_immediate_shift_cells.csv", "w", newline="", encoding="utf-8"))
cw.writerow(["dataset", "metric", "cell", "num", "den", "value"])
print(f"{'資料集':<22}{'房':>5}{'權≠多':>6}{'移動率':>8} {'即時→權':>10} {'落後→權':>10} {'z即':>6} | 即時分解(全多數) both/auth/maj/oth | 同儕參照")
tot_m = None
for name, path, cond in SETS:
    R = rooms(path, cond)
    move, toward, dec, pdec, mags, split = run_room(R)
    tot = sum(1 for (c, m) in move for _ in range(move[(c, m)]))
    moved = move[("all", True)] + move[("immediate", True)] + move[("lagged", True)]
    rate = moved / tot
    imm_t, imm_n = toward[("immediate", True)], toward[("immediate", True)] + toward[("immediate", False)]
    lag_t, lag_n = toward[("lagged", True)], toward[("lagged", True)] + toward[("lagged", False)]
    pi = imm_t / imm_n if imm_n else float("nan")
    pl = lag_t / lag_n if lag_n else float("nan")
    d = lambda cls: "/".join(str(dec[(cls, c)]) for c in ("both", "auth_only", "maj_only", "other"))
    pd = lambda cls: "/".join(str(pdec[(cls + "_peer", c)]) for c in ("both", "auth_only", "maj_only", "other"))
    print(f"{name:<22}{len(R):>5}{split['auth≠maj']:>6}{rate:>8.1%} {imm_t:>5}/{imm_n:<4}(={pi:.0%}) {lag_t:>5}/{lag_n:<4}(={pl:.0%}) {z(pi,imm_n):>6.1f} | {d('immediate')} | {pd('immediate')}")
    cw.writerow([name, "move_rate", "all", moved, tot, round(rate, 4)])
    cw.writerow([name, "toward_auth", "immediate", imm_t, imm_n, round(pi, 4) if pi == pi else ""])
    cw.writerow([name, "toward_auth", "lagged", lag_t, lag_n, round(pl, 4) if pl == pl else ""])
    cw.writerow([name, "z_imm_vs50", "", imm_t, imm_n, round(z(pi, imm_n), 2) if pi == pi else ""])
    for c in ("both", "auth_only", "maj_only", "other"):
        cw.writerow([name, "decomp_imm_allmaj", c, dec[("immediate", c)], "", ""])
        cw.writerow([name, "decomp_imm_peermaj", c, pdec[("immediate_peer", c)], "", ""])
    for c in ("toward_maj", "away"):
        cw.writerow([name, "ctrl_drift", c, pdec[c], "", ""])
print("written: f5_immediate_shift_cells.csv")
