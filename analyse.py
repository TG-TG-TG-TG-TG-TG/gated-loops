"""Batch-1 analysis: paired comparisons with the spec's verdict rule (|mean| > 2 sd of the paired differences AND the
same sign on every seed). LM: full validation loss (lower is better). Capo: stored bits re-scored in FP32 (higher is better).
Loaders and the paired decision rule used by paper/make_all.py."""
import glob, json, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")


def lm(tag, tok="40M"):
    out = {}
    for f in glob.glob(os.path.join(R, f"*_seed[0-9]_{tok}_{tag}.json")):
        m = re.match(rf"(.+)_seed(\d)_{tok}_{tag}\.json", os.path.basename(f))
        d = json.load(open(f))
        out.setdefault(m.group(1), {})[int(m.group(2))] = dict(v=d["val_full"], ood=d.get("ood_pl"), div=d.get("diverged"),
                                                              scale_dev=d.get("scale_dev"), wall=d.get("wall_s"), gates=d.get("gates"))
    return out


def capo(d="capo_bf16", fp32=True):
    rv = json.load(open(os.path.join(R, d, "reeval.json"))) if os.path.exists(os.path.join(R, d, "reeval.json")) else {}
    out = {}
    for f in glob.glob(os.path.join(R, d, "*_s[0-9].json")):
        name = os.path.basename(f)[:-5]; v, s = name.rsplit("_s", 1); j = json.load(open(f))
        out.setdefault(v, {})[int(s)] = dict(v=rv.get(name, {}).get("fp32", j["bits"]) if fp32 else j["bits"], trained=j["bits"],
                                             fp32=name in rv, scale_dev=j.get("scale_dev"), gates=j.get("gates"))
    return out


def paired(tab, a, b, sign):
    """a - b on shared seeds; sign=+1 means larger is better for a (Capo), -1 means smaller is better (loss)."""
    if a not in tab or b not in tab:
        return None
    seeds = sorted(set(tab[a]) & set(tab[b]))
    dl = np.array([tab[a][s]["v"] - tab[b][s]["v"] for s in seeds])
    if len(dl) == 0:
        return None
    mean = float(dl.mean()); sd = float(dl.std(ddof=1)) if len(dl) > 1 else float("nan")
    same = bool(np.all(dl > 0) or np.all(dl < 0))
    if len(dl) < 3:
        verdict = f"n={len(dl)}: no verdict"
    elif abs(mean) > 2 * sd and same:
        verdict = f"{a} BETTER" if mean * sign > 0 else f"{a} WORSE"
    else:
        verdict = "TIE"
    return dict(a=a, b=b, seeds=seeds, deltas=dl.tolist(), mean=mean, sd=sd, verdict=verdict)


def fmt(r, unit, k=1.0, dp=3):
    if r is None:
        return None
    ds = ", ".join(f"{x * k:+.{dp}f}" for x in r["deltas"])
    return f"| {r['a']} − {r['b']} | {r['mean'] * k:+.{dp}f} | {r['sd'] * k:.{dp}f} | {ds} | **{r['verdict']}** |"
