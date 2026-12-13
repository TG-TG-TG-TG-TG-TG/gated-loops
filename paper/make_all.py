"""Every number, table and figure of the Gated Loops paper, from results/*.json.
Run from anywhere (Windows Python): PYTHONIOENCODING=utf-8 python paper_gated/make_all.py
Writes numbers.tex (\\V{key} macros), tables/*.tex, figs/*.pdf|png, numbers.json."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
import analyse as A   # lm(), capo(), paired()

FIG = os.path.join(HERE, "figs"); TAB = os.path.join(HERE, "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7.5, "figure.dpi": 150,
                     "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False})
C_LOOP, C_GATE, C_BASE, C_OTHER = "#1f77b4", "#d62728", "#7f7f7f", "#9e9e9e"


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf")); fig.savefig(os.path.join(FIG, name + ".png"), dpi=170); plt.close(fig)


L, C, LL = A.lm("screen"), A.capo("capo_bf16", fp32=True), A.lm("long", "160M")
L3 = A.lm("lr3e4")
RAW = {}   # full json per (tag, variant, seed)
for tag, tok, tab in (("screen", "40M", L), ("long", "160M", LL)):
    for v in tab:
        for s in tab[v]:
            RAW[(tag, v, s)] = json.load(open(os.path.join(ROOT, "results", f"{v}_seed{s}_{tok}_{tag}.json")))
CRAW = {}
for v in C:
    for s in C[v]:
        CRAW[(v, s)] = json.load(open(os.path.join(ROOT, "results", "capo_bf16", f"{v}_s{s}.json")))

NAME = {"base": "base (6 layers)", "loop": "loop", "untied": "untied (12 blocks)", "scale": "scale", "scale_fast": "scale, 30$\\times$ LR",
        "loop_mup": "loop, Loop-$\\mu$P 1/2", "permute": "permute", "rotate_h": "rotate-H", "rotate_q": "rotate-Q",
        "sign": "random signs", "roth_attn": "rotate-H, attention only", "roth_mlp": "rotate-H, MLP only",
        "gate_roth": "gated rotate-H", "gate_loop": "\\textbf{gated loop}", "gate_loop_lr1": "gated loop, 1$\\times$ LR",
        "gate1_loop": "gated loop, gates start at 1", "base_init12": "base, 12-layer init",
        "base_gate1": "base + scalars (start 1, 30$\\times$ LR)"}
PLAIN = {k: v.replace("$\\times$", "x").replace("$\\mu$", "mu").replace("\\textbf{", "").replace("}", "") for k, v in NAME.items()}
GROUPS = [("references", ["base", "loop", "untied"]),
          ("rescale the second pass", ["scale", "scale_fast", "loop_mup"]),
          ("fixed basis change", ["permute", "rotate_q", "rotate_h", "sign", "roth_attn", "roth_mlp"]),
          ("learned zero-init gates", ["gate_roth", "gate_loop"])]
V = {}   # macro key -> text


def put(k, x):
    V[k] = x


def f3(x):
    return f"{x:+.3f}".replace("-", "$-$") if x < 0 else f"+{abs(x):.3f}"


def k0(x):  # thousands of bits, signed
    s = f"{x / 1e3:+.0f}"
    return s.replace("-", "$-$")


def vshort(r, good="better", bad="worse"):
    if r is None:
        return "--"
    v = r["verdict"]
    return good if v.endswith("BETTER") else bad if v.endswith("WORSE") else "tie"


def pair_macros(tab, a, b, sign, key, kind="lm"):
    r = A.paired(tab, a, b, sign)
    if r is None:
        return None
    if kind == "lm":
        put(f"{key}", f3(r["mean"])); put(f"{key}-sd", f"{r['sd']:.3f}")
        put(f"{key}-seeds", ", ".join(f3(x) for x in r["deltas"]))
    else:
        put(f"{key}", k0(r["mean"])); put(f"{key}-sd", f"{r['sd'] / 1e3:.0f}")
        put(f"{key}-seeds", ", ".join(k0(x) for x in r["deltas"]))
    put(f"{key}-v", vshort(r)); put(f"{key}-t", f"{abs(r['mean']) / r['sd']:.1f}")
    return r


def mean_sd(tab, v):
    xs = [tab[v][s]["v"] for s in sorted(tab[v])]
    return float(np.mean(xs)), float(np.std(xs, ddof=1)), len(xs)


# ------------------------------------------------------------------ numbers: 40M screen and Capo
R40, RC = {}, {}
for _, vs in GROUPS:
    for v in vs:
        m, sd, n = mean_sd(L, v); put(f"L40-{v}", f"{m:.3f}"); put(f"L40-{v}-sd", f"{sd:.3f}")
        if v != "loop":
            R40[v] = pair_macros(L, v, "loop", -1, f"D40-{v}")
            RC[v] = pair_macros(C, v, "loop", +1, f"DC-{v}", "capo")
        if v in C:
            m, sd, n = mean_sd(C, v); put(f"C-{v}", f"{m / 1e3:,.0f}"); put(f"C-{v}-sd", f"{sd / 1e3:.0f}")
for v in ("gate_loop_lr1", "gate1_loop"):
    m, sd, n = mean_sd(L, v); put(f"L40-{v}", f"{m:.3f}"); put(f"L40-{v}-sd", f"{sd:.3f}")
    R40[v] = pair_macros(L, v, "loop", -1, f"D40-{v}")
for a, b in [("gate_loop", "base"), ("base", "loop"), ("gate_loop_lr1", "gate_loop"), ("gate1_loop", "gate_loop"),
             ("gate_loop_lr1", "base"), ("gate1_loop", "base"), ("gate_roth", "gate_loop"), ("gate_roth", "rotate_h"),
             ("roth_attn", "rotate_h"), ("roth_mlp", "rotate_h"), ("untied", "base"), ("gate_loop", "untied")]:
    pair_macros(L, a, b, -1, f"D40-{a}-{b}")
for a, b in [("gate_loop", "base"), ("gate_roth", "gate_loop"), ("base", "loop"), ("roth_mlp", "rotate_h"), ("untied", "loop")]:
    pair_macros(C, a, b, +1, f"DC-{a}-{b}", "capo")
pc = {v: CRAW[(v, 0)]["trainable_params"] for v in C}
put("capo-params-loop", f"{pc['loop']:,}"); put("capo-params-gate", f"{pc['gate_loop']:,}"); put("capo-params-untied", f"{pc['untied']:,}")
put("capo-max", f"{CRAW[('loop', 0)]['max_bits'] / 1e6:.3f}")
for v in ("loop", "gate_loop", "base", "untied"):
    put(f"C-{v}-bpp", f"{np.mean([CRAW[(v, s)]['bits_per_trainable'] for s in C[v]]):.2f}")
    put(f"C-{v}-bpp", f"{np.mean([C[v][s]['v'] for s in C[v]]) / pc[v]:.2f}")

CM = A.capo("capo", fp32=False)
put("capomx-loop", f"{np.mean([CM['loop'][s]['v'] for s in (0, 1, 2)]) / 1e6:.2f}")
put("capobf-loop", f"{np.mean([C['loop'][s]['v'] for s in C['loop']]) / 1e6:.2f}")
rmx = A.paired(CM, "gate_loop", "loop", +1)
put("capomx-gate-loop", k0(rmx["mean"])); put("capomx-gate-loop-seeds", ", ".join(k0(x) for x in rmx["deltas"]))

# ------------------------------------------------------------------ numbers: 160M
for v in ("base", "loop", "gate_loop"):
    m, sd, n = mean_sd(LL, v); put(f"L160-{v}", f"{m:.3f}"); put(f"L160-{v}-sd", f"{sd:.3f}")
    put(f"ood160-{v}", f"{np.mean([RAW[('long', v, s)]['ood_pl'] for s in LL[v]]):.3f}")
    put(f"ood40-{v}", f"{np.mean([RAW[('screen', v, s)]['ood_pl'] for s in L[v]]):.3f}")
    put(f"wall160-{v}", f"{np.mean([RAW[('long', v, s)]['wall_s'] for s in LL[v]]) / 60:.0f}")
    put(f"tok160-{v}", f"{np.median([RAW[('long', v, s)]['tok_s'] for s in LL[v]]) / 1e3:.0f}")
    put(f"spk160-{v}", ", ".join(str(RAW[('long', v, s)]['spikes']) for s in sorted(LL[v])))
for t, tab in (("40", L), ("160", LL)):
    for a_, b_ in (("base_init12", "base"), ("base_gate1", "base"), ("gate_loop", "base_init12"), ("gate_loop", "base_gate1"),
                   ("base_gate1", "base_init12"), ("gate_loop_lr1", "base_init12")):
        if a_ in tab and b_ in tab:
            pair_macros(tab, a_, b_, -1, f"D{t}c-{a_}-{b_}")
    for a_, b_ in (("gate_loop", "base_init12"), ("gate_loop", "base_gate1")):
        d_ = [tab[a_][s_]["ood"] - tab[b_][s_]["ood"] for s_ in sorted(tab[a_])]
        put(f"ood{t}c-{a_}-{b_}-seeds", ", ".join(f3(x) for x in d_))
R160 = {}
for a, b in [("gate_loop", "loop"), ("gate_loop", "base"), ("base", "loop")]:
    R160[(a, b)] = pair_macros(LL, a, b, -1, f"D160-{a}-{b}")
for a, b in [("gate_loop", "loop"), ("gate_loop", "base"), ("base", "loop")]:
    d = [RAW[("long", a, s)]["ood_pl"] - RAW[("long", b, s)]["ood_pl"] for s in sorted(LL[a])]
    put(f"ood160-{a}-{b}", f3(float(np.mean(d)))); put(f"ood160-{a}-{b}-seeds", ", ".join(f3(x) for x in d))


def curve(tag, v):
    ss = sorted({s for (t, vv, s) in RAW if t == tag and vv == v})
    tok = np.array([p["tokens"] for p in RAW[(tag, v, ss[0])]["curve"]]) / 1e6
    y = np.array([[p["val_sub"] for p in RAW[(tag, v, s)]["curve"]] for s in ss])
    return tok, y


tok, yg = curve("long", "gate_loop"); _, yl = curve("long", "loop"); _, yb = curve("long", "base")
gap = (yg - yl).mean(0); gapb = (yg - yb).mean(0); gbl = (yb - yl).mean(0)
put("gap-first-tok", f"{tok[0]:.0f}"); put("gap-first", f3(gap[0])); put("gap-last", f3(gap[-1]))
i3 = int(np.argmin(np.abs(tok - tok[-1] * 2 / 3)))
put("gap-23-tok", f"{tok[i3]:.0f}"); put("gap-23", f3(gap[i3]))
put("gapb-first", f3(gapb[0])); put("gapb-last", f3(gapb[-1])); put("gbl-first", f3(gbl[0])); put("gbl-last", f3(gbl[-1]))
imax = int(np.argmin(gapb)); put("gapb-max", f3(gapb[imax])); put("gapb-max-tok", f"{tok[imax]:.0f}")

# throughput / compute / params
r0 = RAW[("screen", "loop", 0)]; rb = RAW[("screen", "base", 0)]; rg = RAW[("screen", "gate_loop", 0)]
put("flops-loop", f"{r0['fwd_flops_per_token'] / 1e6:.1f}"); put("flops-base", f"{rb['fwd_flops_per_token'] / 1e6:.1f}")
put("flops-ratio", f"{r0['fwd_flops_per_token'] / rb['fwd_flops_per_token']:.2f}")
# training compute per long run: 3 x analytical forward FLOPs x tokens (an estimate: backward ~ 2 x forward)
_rl = RAW[("long", "loop", 0)]; _rgl = RAW[("long", "gate_loop", 0)]; _rbl = RAW[("long", "base", 0)]
from model import ModelConfig as _MC
_c = _MC(); put("flops-pass", f"{(24 * _c.d_model ** 2 + 4 * _c.seq_len * _c.d_model) / 1e6:.1f}")
put("flops-head", f"{2 * _c.d_model * _c.vocab_size / 1e6:.1f}")
put("pf160-base", f"{3 * _rbl['fwd_flops_per_token'] * _rbl['tokens'] / 1e15:.0f}")
put("pf160-loop", f"{3 * _rgl['fwd_flops_per_token'] * _rgl['tokens'] / 1e15:.0f}")
put("eqtok160-base", f"{_rgl['fwd_flops_per_token'] * _rgl['tokens'] / _rbl['fwd_flops_per_token'] / 1e6:.0f}")
put("params-loop", f"{r0['trainable_params']:,}"); put("params-gate", f"{rg['trainable_params']:,}"); put("params-base", f"{rb['trainable_params']:,}")
put("params-untied", f"{RAW[('screen', 'untied', 0)]['trainable_params']:,}")
put("params-blocks", f"{r0['trainable_block_params'] / 1e6:.1f}")
put("params-emb", f"{(r0['trainable_params'] - r0['non_embed_trainable_params']) / 1e6:.1f}")
for v in ("loop", "gate_loop", "base", "untied"):
    put(f"tok40-{v}", f"{np.median([RAW[('screen', v, s)]['tok_s'] for s in L[v]]) / 1e3:.0f}")
tg = np.median([RAW[("long", "gate_loop", s)]["tok_s"] for s in LL["gate_loop"]] + [RAW[("screen", "gate_loop", s)]["tok_s"] for s in L["gate_loop"]])
tl = np.median([RAW[("long", "loop", s)]["tok_s"] for s in LL["loop"]] + [RAW[("screen", "loop", s)]["tok_s"] for s in L["loop"]])
tb = np.median([RAW[("long", "base", s)]["tok_s"] for s in LL["base"]] + [RAW[("screen", "base", s)]["tok_s"] for s in L["base"]])
put("speed-base-over-gate", f"{tb / tg:.2f}"); put("speed-gate-over-loop", f"{100 * (tg / tl - 1):+.0f}\\%".replace("-", "$-$"))

# LR 3e-4 check
for v in ("loop", "base", "rotate_h"):
    if v in L3:
        d = [L3[v][s]["v"] - L[v][s]["v"] for s in sorted(L3[v])]
        put(f"lr3-{v}", f"{min(d):+.2f} to {max(d):+.2f}")

# diagnostics: cosine and norm ratio of the two updates of each block
def diag(tag, v):
    ss = sorted({s for (t, vv, s) in RAW if t == tag and vv == v})
    c = np.array([RAW[(tag, v, s)]["diag"]["cos"] for s in ss]); n = np.array([RAW[(tag, v, s)]["diag"]["norm_ratio"] for s in ss])
    return c.mean(0), n.mean(0)


for tag, t in (("screen", "40"), ("long", "160")):
    for v in ("loop", "gate_loop"):
        c, n = diag(tag, v)
        put(f"cos{t}-{v}-mid", f"{c[1:5].min():.2f} to {c[1:5].max():.2f}".replace("-0", "$-$0"))
        put(f"nr{t}-{v}-mid", f"{n[1:5].min():.2f} to {n[1:5].max():.2f}")
        put(f"cos{t}-{v}-b6", f"{c[5]:.2f}".replace("-", "$-$")); put(f"nr{t}-{v}-b6", f"{n[5]:.2f}")
for v in ("gate_loop_lr1", "gate1_loop", "rotate_h"):
    c, n = diag("screen", v)
    put(f"cos40-{v}-mid", f"{c[1:5].min():.2f} to {c[1:5].max():.2f}".replace("-0", "$-$0")); put(f"nr40-{v}-all", f"{n.min():.2f} to {n.max():.2f}")


# gates
def gates(tab_raw, keys):
    return np.array([[[g["attn"], g["mlp"]] for g in tab_raw[k]["gates"]] for k in keys])   # seeds x blocks x 2


G40 = gates(RAW, [("screen", "gate_loop", s) for s in sorted(L["gate_loop"])])
G160 = gates(RAW, [("long", "gate_loop", s) for s in sorted(LL["gate_loop"])])
GC = gates(CRAW, [("gate_loop", s) for s in sorted(C["gate_loop"])])
GR = gates(RAW, [("screen", "gate_roth", s) for s in sorted(L["gate_roth"])])
GL1 = gates(RAW, [("screen", "gate_loop_lr1", s) for s in sorted(L["gate_loop_lr1"])])
G1 = gates(RAW, [("screen", "gate1_loop", s) for s in sorted(L["gate1_loop"])])
put("g40-mlp-mid", f"{G40[:, 1:5, 1].min():.2f} to {G40[:, 1:5, 1].max():.2f}".replace("-", "$-$"))
put("g160-mlp-mid", f"{G160[:, 1:5, 1].min():.2f} to {G160[:, 1:5, 1].max():.2f}".replace("-", "$-$"))
put("g40-mlp-b6", f"{G40[:, 5, 1].min():.2f} to {G40[:, 5, 1].max():.2f}")
put("g160-mlp-b6", f"{G160[:, 5, 1].min():.2f} to {G160[:, 5, 1].max():.2f}")
put("gC-mlp", f"{GC[:, :, 1].min():.2f} to {GC[:, :, 1].max():.2f}".replace("-", "$-$"))
put("gR-absmax", f"{np.abs(GR).max():.2f}"); put("gR-mlp-absmax", f"{np.abs(GR[:, :, 1]).max():.2f}")
put("g1-mlp-b23", f"{G1[:, 1:3, 1].max():.2f} to {G1[:, 1:3, 1].min():.2f}".replace("-", "$-$"))
put("g1-b56", f"{G1[:, 4:6, :].min():.2f} to {G1[:, 4:6, :].max():.2f}")
put("gL1-absmax", f"{np.abs(GL1).max():.2f}")
put("g40-attn-range", f"{G40[:, :, 0].min():.2f} to {G40[:, :, 0].max():.2f}".replace("-", "$-$"))
put("g160-attn-b1", f"{G160[:, 0, 0].min():.2f} to {G160[:, 0, 0].max():.2f}".replace("-", "$-$"))

# ------------------------------------------------------------------ tables
rows = []
for gname, vs in GROUPS:
    rows.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{gname}}}}}\\\\")
    for v in vs:
        m, sd, n = mean_sd(L, v)
        r = R40.get(v); rc = RC.get(v)
        cm, csd, cn = mean_sd(C, v)
        lmd = "--" if r is None else f"{f3(r['mean'])} $\\pm$ {r['sd']:.3f}"
        cd = "--" if rc is None else f"{k0(rc['mean'])} $\\pm$ {rc['sd'] / 1e3:.0f}"
        rows.append(f"\\quad {NAME[v]} & {m:.3f} & {lmd} & {vshort(r)} & {cm / 1e3:,.0f} & {cd} & {vshort(rc, 'more', 'fewer')}\\\\")
open(os.path.join(TAB, "main.tex"), "w", encoding="utf8").write("\n".join(rows) + "\n")

rows = []
for v, init, lr in (("gate_loop", "0", "30$\\times$"), ("gate_loop_lr1", "0", "1$\\times$"), ("gate1_loop", "1", "30$\\times$")):
    m, sd, n = mean_sd(L, v)
    rl = A.paired(L, v, "loop", -1); rb_ = A.paired(L, v, "base", -1)
    gl = "--" if v == "gate_loop" else f"{f3(A.paired(L, v, 'gate_loop', -1)['mean'])}"
    rows.append(f"{NAME[v]} & {init} & {lr} & {m:.3f} $\\pm$ {sd:.3f} & {f3(rl['mean'])} ({vshort(rl)}) & {f3(rb_['mean'])} ({vshort(rb_)}) & {gl}\\\\")
m, sd, n = mean_sd(L, "loop")
rows.append(f"loop (no gate) & -- & -- & {m:.3f} $\\pm$ {sd:.3f} & -- & {f3(A.paired(L, 'loop', 'base', -1)['mean'])} (worse) & --\\\\")
open(os.path.join(TAB, "controls.tex"), "w", encoding="utf8").write("\n".join(rows) + "\n")

rows = []
for v in ("base", "loop", "gate_loop"):
    ss = sorted(LL[v]); m, sd, n = mean_sd(LL, v)
    rows.append(f"{NAME[v]} & " + " & ".join(f"{LL[v][s]['v']:.3f}" for s in ss) + f" & {m:.3f} $\\pm$ {sd:.3f} & {V['ood160-' + v]}"
                + f" & {V['tok160-' + v]}k\\\\")
open(os.path.join(TAB, "long.tex"), "w", encoding="utf8").write("\n".join(rows) + "\n")
rows = []
for (a, b), r in R160.items():
    rows.append(f"{PLAIN[a]} $-$ {PLAIN[b]} & {f3(r['mean'])} $\\pm$ {r['sd']:.3f} & {', '.join(f3(x) for x in r['deltas'])} & "
                f"{abs(r['mean']) / r['sd']:.0f} & {vshort(r, PLAIN[a].split(' (')[0] + ' better')}\\\\")
open(os.path.join(TAB, "longpairs.tex"), "w", encoding="utf8").write("\n".join(rows) + "\n")


def gate_rows(G, label):
    out = []
    for s in range(G.shape[0]):
        out.append(f"{label} s{s} & " + " & ".join(f"{G[s, i, 0]:+.2f} / {G[s, i, 1]:+.2f}".replace("-", "$-$") for i in range(G.shape[1]))
                   + (" & " * (6 - G.shape[1])) + "\\\\")
    return out


rows = (gate_rows(G40, "LM 40M") + ["\\midrule"] + gate_rows(G160, "LM 160M") + ["\\midrule"] + gate_rows(GC, "Capo")
        + ["\\midrule"] + gate_rows(GR, "gated rotate-H 40M") + ["\\midrule"] + gate_rows(GL1, "1$\\times$ LR 40M")
        + ["\\midrule"] + gate_rows(G1, "start at 1, 40M"))
open(os.path.join(TAB, "gates.tex"), "w", encoding="utf8").write("\n".join(rows) + "\n")

rows = []
for _, vs in GROUPS:
    for v in vs:
        rows.append(f"{NAME[v]} & " + " & ".join(f"{L[v][s]['v']:.3f}" for s in sorted(L[v])) + " & "
                    + " & ".join(f"{C[v][s]['v'] / 1e3:,.0f}" for s in sorted(C[v])) + "\\\\")
for v in ("gate_loop_lr1", "gate1_loop", "base_init12", "base_gate1"):
    rows.append(f"{NAME[v]} & " + " & ".join(f"{L[v][s]['v']:.3f}" for s in sorted(L[v])) + " & -- & -- & --\\\\")
open(os.path.join(TAB, "perseed.tex"), "w", encoding="utf8").write("\n".join(rows) + "\n")

# ------------------------------------------------------------------ stronger 6-layer baselines (run 2026-12-11 evening)
BC = ("base", "base_init12", "base_gate1", "gate_loop")
rows = []
for v in BC:
    m40, sd40, _ = mean_sd(L, v); m160, sd160, _ = mean_sd(LL, v)
    vb = lambda t: "--" if v == "base" else V[f"D{t}-gate_loop-base"] if v == "gate_loop" else V[f"D{t}c-{v}-base"]
    vg = lambda t: "--" if v == "gate_loop" else V[f"D{t}-gate_loop-base"] if v == "base" else V[f"D{t}c-gate_loop-{v}"]
    cells = [f"{m40:.3f}", vb("40"), vg("40"), f"{m160:.3f}", vb("160"), vg("160")]
    rows.append(f"{NAME[v]} & " + " & ".join(cells) + "\\\\")
open(os.path.join(TAB, "basectl.tex"), "w", encoding="utf8").write("\n".join(rows) + "\n")
GB = gates(RAW, [("long", "base_gate1", s) for s in sorted(LL["base_gate1"])])
put("gB-range", f"{GB.min():.2f} to {GB.max():.2f}")
put("gB-attn", f"{GB[:, :, 0].min():.2f} to {GB[:, :, 0].max():.2f}"); put("gB-mlp", f"{GB[:, :, 1].min():.2f} to {GB[:, :, 1].max():.2f}")

# ------------------------------------------------------------------ learning-rate check (run 2026-12-11/12, after review)
LR40 = {"3e-4": L3, "6e-4": L, "9e-4": A.lm("lr9e4"), "1.2e-3": A.lm("lr12e4")}
LR160 = {"6e-4": LL, "9e-4": A.lm("long9e4", "160M")}
rows = []
for v in ("base", "loop", "gate_loop"):
    cells = []
    for tabs in (LR40, LR160):  # loop was not run at 160M / 9e-4 (time)
        for lr, t in tabs.items():
            if v in t and len(t[v]) == 3:
                m, sd, _ = mean_sd(t, v); cells.append(f"{m:.3f}")
            elif v in t:
                cells.append(f"({', '.join(f'{t[v][s][chr(118)]:.3f}' for s in sorted(t[v]))})")
            else:
                cells.append("--")
    rows.append(f"{NAME[v]} & " + " & ".join(cells) + "\\\\")
open(os.path.join(TAB, "lr.tex"), "w", encoding="utf8").write("\n".join(rows) + "\n")
for tk, tabs in (("40", LR40), ("160", LR160)):
    for lr, t in tabs.items():
        k = lr.replace(".", "").replace("-", "m")
        for a_, b_ in (("gate_loop", "base"), ("gate_loop", "loop"), ("base", "loop")):
            if all(len(t.get(x, {})) == 3 for x in (a_, b_)):
                pair_macros(t, a_, b_, -1, f"LR{tk}-{k}-{a_}-{b_}")
    # each model at its best learning rate (by mean), then paired across learning rates
    best = {}
    for v in ("base", "loop", "gate_loop"):
        c = [(mean_sd(t, v)[0], lr) for lr, t in tabs.items() if len(t.get(v, {})) == 3]
        if c:
            best[v] = min(c)[1]; put(f"LR{tk}-best-{v}", best[v].replace("e-4", "$\\times10^{-4}$").replace("e-3", "$\\times10^{-3}$"))
    for a_, b_ in (("gate_loop", "base"), ("gate_loop", "loop")):
        if a_ in best and b_ in best:
            mix = {a_: tabs[best[a_]][a_], b_: tabs[best[b_]][b_]}
            pair_macros(mix, a_, b_, -1, f"LR{tk}-best-{a_}-{b_}")
# each model at 9e-4 against itself at 6e-4 (same seeds, so paired)
for tk, tabs in (("40", LR40), ("160", LR160)):
    for v in ("base", "loop", "gate_loop"):
        if len(tabs["9e-4"].get(v, {})) == 3 and len(tabs["6e-4"].get(v, {})) == 3:
            pair_macros({"x": tabs["9e-4"][v], "y": tabs["6e-4"][v]}, "x", "y", -1, f"LR{tk}-{v}-9vs6")
# does gated loop gain more than base from 9e-4? per seed (g9 - g6) - (b9 - b6), our rule
_d = {}
for v in ("gate_loop", "base"):
    _d[v] = {sd: LR40["9e-4"][v][sd]["v"] - LR40["6e-4"][v][sd]["v"] for sd in LR40["9e-4"][v]}
pair_macros({"x": {k: {"v": x} for k, x in _d["gate_loop"].items()}, "y": {k: {"v": x} for k, x in _d["base"].items()}},
            "x", "y", -1, "LR40-did")
# the cross comparison that worried us: gated loop at 6e-4 against base at 9e-4
pair_macros({"gate_loop": L["gate_loop"], "base": LR40["9e-4"]["base"]}, "gate_loop", "base", -1, "LR40-g6-b9")

# ------------------------------------------------------------------ figures
# Fig 1: schematic
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
def box(ax, x, y, w, h, t, fc, fs=8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02", fc=fc, ec="k", lw=0.8))
    ax.text(x, y, t, ha="center", va="center", fontsize=fs)
def arrow(ax, x0, y0, x1, y1, c="k"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=0.9, color=c))
for ax, gated in zip(axs, (False, True)):
    ax.set_xlim(0, 11.5); ax.set_ylim(0, 6.2); ax.axis("off")
    ax.set_title("(b) gated loop" if gated else "(a) loop", fontsize=9)
    ax.plot([1, 1], [0.3, 5.9], color="k", lw=1.2); ax.text(0.55, 5.9, "$x$", fontsize=9)
    ys = [(4.9, "Attn", "$B_i$"), (3.7, "MLP", "$B_i$"), (2.3, "Attn", "$B_i'$"), (1.1, "MLP", "$B_i'$")]
    for k, (y, t, b) in enumerate(ys):
        p2 = k >= 2
        box(ax, 4.0, y, 2.8, 0.85, t, "#cfe2f3" if not p2 else "#fde0dd")
        arrow(ax, 1, y, 2.6, y)
        if gated and p2:
            ax.add_patch(matplotlib.patches.Ellipse((6.6, y), 0.84, 0.6, fc="#fff2cc", ec="k", lw=0.8))
            ax.text(6.6, y, "$\\alpha_i$" if t == "Attn" else "$\\beta_i$", ha="center", va="center", fontsize=8)
            arrow(ax, 5.4, y, 6.18, y); arrow(ax, 6.6, y - 0.3, 6.6, y - 0.62); ax.plot([6.6, 1.0], [y - 0.62, y - 0.62], color="k", lw=0.9)
        else:
            ax.plot([5.4, 5.8, 5.8, 1.0], [y, y, y - 0.62, y - 0.62], color="k", lw=0.9)
        ax.text(1.12, y - 0.62, "+", fontsize=9, va="center")
    ax.text(11.5, 4.3, "first pass", ha="right", fontsize=7.5, color="#3d6fa5")
    ax.text(11.5, 1.7, "second pass\n(same weights)", ha="right", fontsize=7.5, color="#b03a2e")
    if gated:
        ax.text(5.0, 0.05, "$\\alpha_i,\\beta_i$ start at 0, 30$\\times$ LR", ha="center", fontsize=7.5)
save(fig, "fig1_schematic")

# Fig 2: the evolution, paired difference to loop on LM and Capo
order = [v for _, vs in GROUPS for v in vs if v != "loop"]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.6), sharey=True)
for ax, tab, rr, k, xl in ((axs[0], L, R40, 1.0, "$\\Delta$ validation loss vs loop (nats; left = better)"),
                           (axs[1], C, RC, 1e-3, "$\\Delta$ Capo bits vs loop (k; right = more)")):
    for i, v in enumerate(order):
        r = rr.get(v)
        if r is None:
            continue
        col = C_GATE if v == "gate_loop" else C_BASE if v in ("base", "untied") else C_LOOP if v.startswith("gate") else C_OTHER
        ds = np.array(r["deltas"]) * k
        ax.plot(ds, [i] * len(ds), "o", ms=3, color=col, alpha=0.6)
        ax.errorbar(r["mean"] * k, i, xerr=2 * r["sd"] * k, fmt="D", ms=4.5, color=col, capsize=2, lw=1)
    ax.axvline(0, color="k", lw=0.7); ax.set_xlabel(xl)
axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels([PLAIN[v].replace("Loop-mu", "Loop-\u03bc") for v in order]); axs[0].invert_yaxis()
n0 = 0
for gname, vs in GROUPS[:-1]:
    n0 += len([v for v in vs if v != "loop"])
    for ax in axs:
        ax.axhline(n0 - 0.5, color="k", lw=0.4, ls=":")
save(fig, "fig2_evolution")

# Fig 3: 160M curves and gaps
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7)); fig.subplots_adjust(wspace=0.38)
for v, y, col in (("loop", yl, C_LOOP), ("base", yb, C_BASE), ("gate_loop", yg, C_GATE)):
    axs[0].plot(tok, y.mean(0), color=col, label=PLAIN[v], lw=1.3)
    axs[0].fill_between(tok, y.min(0), y.max(0), color=col, alpha=0.2)
axs[0].set_xlabel("training tokens (M)"); axs[0].set_ylabel("validation loss (first 1M tokens)"); axs[0].legend(fontsize=6.5, loc="upper right")
axs[0].set_ylim(min(yg.min(), yb.min()) - 0.05, 5.0)
for d, lab, col in (((yg - yl), "gated loop $-$ loop", C_GATE), ((yg - yb), "gated loop $-$ base", "#e377c2"), ((yb - yl), "base $-$ loop", C_BASE)):
    axs[1].plot(tok, d.mean(0), color=col, label=lab, lw=1.3); axs[1].fill_between(tok, d.min(0), d.max(0), color=col, alpha=0.2)
axs[1].axhline(0, color="k", lw=0.7); axs[1].set_xlabel("training tokens (M)"); axs[1].set_ylabel("paired difference (nats)")
axs[1].legend()
save(fig, "fig3_long")

# Fig 4: learned gates and what the second pass does
fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.6)); fig.subplots_adjust(wspace=0.35)
bl = np.arange(1, 7)
for G, mk, lab in ((G40, "o", "40M"), (G160, "s", "160M")):
    for j, col in ((0, "#2ca02c"), (1, "#9467bd")):
        axs[0].plot(bl + (0.12 if mk == "s" else -0.12), G[:, :, j].mean(0), mk + "-", color=col, ms=3.5, lw=0.8,
                    label=f"{'attn' if j == 0 else 'MLP'}, {lab}")
        for s in range(G.shape[0]):
            axs[0].plot(bl + (0.12 if mk == "s" else -0.12), G[s, :, j], mk, color=col, ms=2, alpha=0.35)
axs[0].axhline(0, color="k", lw=0.6); axs[0].set_xlabel("block"); axs[0].set_ylabel("learned gate"); axs[0].set_title("(a) gates of gated loop")
axs[0].legend(fontsize=6, ncol=1)
for v, col in (("loop", C_LOOP), ("gate_loop", C_GATE)):
    for tag, ls in (("screen", "--"), ("long", "-")):
        c, n = diag(tag, v)
        axs[1].plot(bl, c, ls, marker="o", ms=3, color=col, label=f"{PLAIN[v]}, {'40M' if tag == 'screen' else '160M'}")
        axs[2].plot(bl, n, ls, marker="o", ms=3, color=col)
axs[1].axhline(0, color="k", lw=0.6); axs[1].set_xlabel("block"); axs[1].set_title("(b) cosine of the two updates")
axs[1].legend(fontsize=6)
axs[2].set_xlabel("block"); axs[2].set_title("(c) norm ratio, second / first")
save(fig, "fig4_gates")

open(os.path.join(HERE, "numbers.tex"), "w", encoding="utf8").write(
    "% generated by make_all.py from results/*.json -- do not edit\n"
    + "".join(f"\\expandafter\\def\\csname v@{k}\\endcsname{{{x}}}\n" for k, x in sorted(V.items())))
json.dump(V, open(os.path.join(HERE, "numbers.json"), "w"), indent=0, sort_keys=True)
print(len(V), "macros;", "gap", V["gap-first"], "->", V["gap-last"], "| gate-loop 160M", V["D160-gate_loop-loop"])
