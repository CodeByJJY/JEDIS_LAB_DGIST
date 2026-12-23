"""Configs shared by prune_quality.py (accuracy) and prune_bench.py (throughput)."""
import os

from .engine import Request

PROMPTS64 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts64.txt")


def add_prune_args(p):
    p.add_argument("--cfgs", type=str, default="local:9:0.75,local:9:0.5,local:11:0.5,local:11:0.25,local:12:0.5,local:12:0.25",
                   help="pruning configs  selection:first_pruned_scale:kept_fraction[:fill]   selection = local | mean, fill = zero | prev")
    return p


def configs_of(args):
    """[(name, keep, fill, sel, late_from)]; the first one is the unpruned reference.
    "pk:<scale>:<prune keep>:<kv keep>" = pruning + KV compression with separate fractions (kv keep defaults to the prune keep)."""
    out = [("full", 1.0, "zero", "local", 99)]
    for c in [x for x in args.cfgs.split(",") if x]:
        t = c.split(":")
        sel, lf, k, fill = t[0], int(t[1]), float(t[2]), "zero"
        if sel == "pk":
            kvk = float(t[3]) if len(t) > 3 else k
            name = f"pk-S{lf}-{k}" if kvk == k else f"pk-S{lf}-p{k}-k{kvk}"
            out.append((name, k, fill, f"pk@{kvk}", lf))
            continue
        if len(t) > 3:
            fill = t[3]
        out.append((f"{sel}-S{lf}-{k}" + ("" if fill == "zero" else f"-{fill}"), k, fill, sel, lf))
    return out


def prune_requests(conds, sched, args, cfg, seed0=None):
    _, keep, fill, sel, lf = cfg
    lst = None if keep >= 1.0 else [1.0 if i < lf else keep for i in range(len(sched))]
    # "kv"    : all tokens computed, only the FIRST part of every scale stays in the KV cache (timing-only approximation)
    # "kvsel" : REAL KV compression: the most important tokens of every scale (local detail) stay in the cache
    # "pk@f"  : REAL pruning (local selection, scales >= lf, fraction `keep`) + REAL KV compression (every scale, fraction f)
    pr, kv = (None, lst) if sel in ("kv", "kvsel") else (lst, None)
    kv_sel = "local" if (sel == "kvsel" or sel.startswith("pk")) else None
    if sel.startswith("pk"):
        kv = [float(sel.split("@")[1]) if "@" in sel else keep] * len(sched)
    if sel in ("kv", "kvsel") or sel.startswith("pk"):
        sel = "local"
    s0 = args.seed if seed0 is None else seed0
    return [Request(rid=i, text_cond=c, scale_schedule=sched, cfg=args.cfg, tau=args.tau, seed=s0 + i,
                    top_k=args.top_k, top_p=args.top_p, prune=pr, prune_fill=fill, prune_sel=sel, kv_keep=kv, kv_sel=kv_sel)
            for i, c in enumerate(conds)]
