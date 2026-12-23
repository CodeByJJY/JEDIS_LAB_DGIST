"""ORIGINAL Infinity, ONE image (B=1): latency of every operation + data for the real-time usage graph (ver15, ver16: --reps fix, ver17: --mode usage3).

The original code is NOT modified.  Everything is read with hooks / wrappers that are attached at run time and removed
afterwards.  Every time stamp is taken after torch.cuda.synchronize() (the GPU has finished what it was told to do),
so a time really belongs to the operation in front of it.  Because every synchronize costs a little, three separate
passes are used, each with as few time stamps as it needs:

  --mode lat    (plain run)
      pre     Preprocessing: Tokenization / Text H2D / T5 Text Encoder / Text Packing
      P1      per scale: total, Transformer (40 blocks);  E2E: Infinity Conditioning, Scale Loop, VAE Decode,
              GPU Postprocess, D2H Transfer                                              -> the reference latencies
      P2      per scale: Transformer / Logits(IVC) / Sampling / Codes / Next-Scale Prep / Word Embedding / Other
      P3      Transformer per scale: Self-Attention / Cross-Attention / FFN / AdaLN / Other
  --mode usage  (run under nsys)
      P1 time stamps only, an idle gap before every image (to line up the clocks), GPU memory at every scale.
  --mode usage3 (run under nsys)
      the time window [start, end] and the peak GPU memory of every SECTION of the structure, for every scale:
      AdaLN(SA) / Self-Attention / Cross-Attention / AdaLN(FFN) / FFN in each of the 40 blocks, Logits(IVC) head,
      Sampling, Codes, Scale Transition, VAE Decode.  The report averages the nsys samples inside these windows.

    python -m pfw.profile_orig_ops $ARGS8B --mode lat   --reps 5 --out_dir ops/lat
"""
import json
import os
import statistics as st
import time

import torch
import torch.nn.functional as F

from . import usagelog
from .common import build_parser, cleanup, finalize_args, gib, load_all, orig_infer, read_prompts

EV = []


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


def ev(label):
    EV.append((label, tick()))


@torch.no_grad()
def preprocess(tok, enc, prompt):
    """the same statements as common.encode_one (= tools/run_infinity.encode_prompt), with a time stamp between them"""
    t0 = tick()
    t = tok(text=[prompt], max_length=512, padding="max_length", truncation=True, return_tensors="pt")
    t1 = tick()
    ids, mask = t.input_ids.cuda(non_blocking=True), t.attention_mask.cuda(non_blocking=True)
    t2 = tick()
    feats = enc(input_ids=ids, attention_mask=mask)["last_hidden_state"].float()
    t3 = tick()
    lens = mask.sum(dim=-1).tolist()
    cu = F.pad(mask.sum(dim=-1).to(dtype=torch.int32).cumsum_(0), (1, 0))
    kv = torch.cat([f[:l] for l, f in zip(lens, feats.unbind(0))], 0)
    t4 = tick()
    return (kv, lens, cu, max(lens)), dict(tokenization=(t1 - t0) * 1e3, text_h2d=(t2 - t1) * 1e3, t5_encoder=(t3 - t2) * 1e3,
                                           text_packing=(t4 - t3) * 1e3)


class Hooks:
    """attach / remove; level 1 = scale boundaries, 2 = + scale-level operations, 3 = + inside the transformer blocks"""

    def __init__(self, model, vae, level):
        import infinity.models.infinity as IM
        self.model, self.vae, self.IM, self.level = model, vae, IM, level
        self.h, self.blocks = [], list(model.unregistered_blocks)
        self.acc, self.si = {}, -1
        self.wins, self._n_adaln = None, 0
        b0, bl = self.blocks[0], self.blocks[-1]
        self.h.append(b0.register_forward_pre_hook(lambda m, i: self._blk_pre()))
        self.h.append(bl.register_forward_hook(lambda m, i, o: ev("blk_post")))
        self.h.append(model.word_embed.register_forward_hook(lambda m, i, o: ev("we_post")))
        self._codes, self._decode = vae.quantizer.lfq.indices_to_codes, vae.decode

        def codes(*a, **k):
            if level >= 2:
                ev("codes_pre")
            out = self._codes(*a, **k)
            ev("codes_post")
            return out

        def decode(*a, **k):
            ev("vae_pre")
            out = self._decode(*a, **k)
            ev("vae_post")
            return out
        vae.quantizer.lfq.indices_to_codes, vae.decode = codes, decode
        if level >= 2:
            self._gl, self._samp = model.get_logits, IM.sample_with_top_k_top_p_also_inplace_modifying_logits_

            def gl(*a, **k):
                ev("logits_pre")
                out = self._gl(*a, **k)
                ev("logits_post")
                return out

            def samp(*a, **k):
                ev("samp_pre")
                out = self._samp(*a, **k)
                ev("samp_post")
                return out
            model.get_logits, IM.sample_with_top_k_top_p_also_inplace_modifying_logits_ = gl, samp
            self.h.append(model.norm0_ve.register_forward_pre_hook(lambda m, i: ev("ve_pre")))
        if level >= 3:
            self._fused = []
            for b in self.blocks:
                for name, mod_pre, mod_post in (("sa", b.sa, b.sa), ("ca", b.ca_norm, b.ca), ("ffn", b.ffn, b.ffn)):
                    self.h.append(mod_pre.register_forward_pre_hook(lambda m, i, n=name: self._start(n)))
                    self.h.append(mod_post.register_forward_hook(lambda m, i, o, n=name: self._stop(n)))
                f0 = getattr(b, "fused_norm_func", None)
                if f0 is not None:
                    def w(*a, _f=f0, **k):
                        self._start("adaln")
                        out = _f(*a, **k)
                        self._stop("adaln")
                        return out
                    b.fused_norm_func = w
                    self._fused.append((b, f0))
                else:
                    self.h.append(b.ln_wo_grad.register_forward_pre_hook(lambda m, i: self._start("adaln")))
                    self.h.append(b.ln_wo_grad.register_forward_hook(lambda m, i, o: self._stop("adaln")))

    def _blk_pre(self):
        self.si += 1
        ev("blk_pre")

    def _start(self, name):
        if self.wins is not None:
            torch.cuda.reset_peak_memory_stats()
        self._t = tick()

    def _stop(self, name):
        t1 = tick()
        d = self.acc.setdefault(self.si, {})
        d[name] = d.get(name, 0.0) + (t1 - self._t) * 1e3
        if self.wins is not None:                                             # usage3: keep every window
            if name == "adaln":                                               # 1st call in a block = before SA, 2nd = before FFN
                self._n_adaln += 1
                name = "adaln_sa" if self._n_adaln % 2 == 1 else "adaln_ffn"
            self.wins.append((name, self.si, self._t, t1, torch.cuda.max_memory_allocated()))

    def reset(self, keep_windows=False):
        EV.clear()
        self.acc, self.si = {}, -1
        self.wins, self._n_adaln = ([] if keep_windows else None), 0

    def remove(self):
        for x in self.h:
            x.remove()
        self.vae.quantizer.lfq.indices_to_codes, self.vae.decode = self._codes, self._decode
        if self.level >= 2:
            self.model.get_logits = self._gl
            self.IM.sample_with_top_k_top_p_also_inplace_modifying_logits_ = self._samp
        if self.level >= 3:
            for b, f0 in self._fused:
                b.fused_norm_func = f0


def one_image(model, vae, sched, cond, seed, args):
    """returns (events, t_start, t_return, t_after_d2h)"""
    t0 = tick()
    img = orig_infer(model, vae, sched, cond, 1, seed, args)
    t1 = tick()
    _ = img.cpu()
    t2 = tick()
    return list(EV), t0, t1, t2


def split(events, t0, t1, t2, S, level):
    """events of ONE image -> dict of ms.  scale k = [end of scale k-1 .. end of scale k]; end of scale k = word embedding of the
    next scale's input (k < S-1) or the codes of the last scale."""
    lab = [l for l, _ in events]
    T = lambda name: [t for l, t in events if l == name]
    bp, bq, we, cq, vp, vq = T("blk_pre"), T("blk_post"), T("we_post"), T("codes_post"), T("vae_pre"), T("vae_post")
    assert len(bp) == S and len(bq) == S and len(we) == S - 1 and len(cq) == S and len(vp) == 1, \
        f"unexpected hook counts: blk_pre {len(bp)} blk_post {len(bq)} word_embed {len(we)} codes {len(cq)} vae {len(vp)} (scales {S})"
    start = [bp[0]] + we
    end = we + [cq[-1]]
    out = dict(e2e=dict(infinity_conditioning=(bp[0] - t0) * 1e3, scale_loop=(cq[-1] - bp[0]) * 1e3, vae_decode=(vq[0] - vp[0]) * 1e3,
                        gpu_postprocess=(t1 - vq[0]) * 1e3 + (vp[0] - cq[-1]) * 1e3, d2h=(t2 - t1) * 1e3),
               scale=[(end[k] - start[k]) * 1e3 for k in range(S)],
               transformer=[(bq[k] - bp[k]) * 1e3 for k in range(S)],
               t_scale_start=start, t_scale_end=end, t0=t0, t_vae=(vp[0], vq[0]), t_end=t2)
    if level >= 2:
        lp, lq, sp, sq, cp, vep = T("logits_pre"), T("logits_post"), T("samp_pre"), T("samp_post"), T("codes_pre"), T("ve_pre")
        assert len(lp) == S and len(sp) == S and len(cp) == S and len(vep) == S - 1, \
            f"unexpected hook counts: logits {len(lp)} sampling {len(sp)} codes {len(cp)} norm0_ve {len(vep)}"
        ops = []
        for k in range(S):
            d = dict(transformer=(bq[k] - bp[k]) * 1e3, logits=(lq[k] - lp[k]) * 1e3, sampling=(sq[k] - sp[k]) * 1e3,
                     codes=(cq[k] - cp[k]) * 1e3,
                     next_scale_prep=(vep[k] - cq[k]) * 1e3 if k < S - 1 else 0.0,
                     word_embedding=(we[k] - vep[k]) * 1e3 if k < S - 1 else 0.0)
            d["other"] = (end[k] - start[k]) * 1e3 - sum(d.values())
            ops.append(d)
        out["ops"] = ops
    return out


def median_of(dicts):
    """element-wise median of a list of (nested) dict / list / number structures"""
    a = dicts[0]
    if isinstance(a, dict):
        return {k: median_of([d[k] for d in dicts]) for k in a}
    if isinstance(a, (list, tuple)):
        return [median_of([d[i] for d in dicts]) for i in range(len(a))]
    return st.median(dicts)


def main():
    p = build_parser()
    p.add_argument("--mode", type=str, default="lat", choices=["lat", "usage", "usage3"])
    p.add_argument("--gap", type=float, default=0.5)
    p.set_defaults(out_dir="ops/lat", reps=5)                                 # --reps already exists in the common parser (ver16)
    args = finalize_args(p.parse_args())
    args.n_req = 1
    os.makedirs(args.out_dir, exist_ok=True)
    tok, enc, vae, model, sched = load_all(args)
    prompt = read_prompts(args)[0]
    S = len(sched)
    total = torch.cuda.get_device_properties(0).total_memory
    meta = dict(gpu=torch.cuda.get_device_name(0), total_bytes=total, prompt=prompt, reps=args.reps, gap=args.gap,
                tokens=[int(t * h * w) for t, h, w in sched], blocks=len(model.unregistered_blocks))
    print(f"[ops] GPU={meta['gpu']} total={gib(total):.1f} GiB mode={args.mode} reps={args.reps} scales={S} blocks={meta['blocks']}", flush=True)

    pre = []
    for i in range(args.reps + 1):                                            # the first one is a warm-up
        cond, d = preprocess(tok, enc, prompt)
        if i:
            pre.append(d)
    del enc, tok
    cleanup()
    orig_infer(model, vae, sched, cond, 1, 0, args)                           # warm-up (torch.compile of the fused norm, allocator)
    cleanup(model)
    out = dict(meta=meta, preprocessing=median_of(pre))

    if args.mode == "lat":
        for level, key in ((1, "p1"), (2, "p2"), (3, "p3")):
            hk = Hooks(model, vae, level)
            try:
                res, accs = [], []
                for r in range(args.reps + 1):
                    hk.reset()
                    e, t0, t1, t2 = one_image(model, vae, sched, cond, 100 + r, args)
                    if r:
                        res.append(split(e, t0, t1, t2, S, min(level, 2)))
                        if level == 3:
                            accs.append([dict(hk.acc.get(k, {})) for k in range(S)])
                keep = ("e2e", "scale", "transformer") + (("ops",) if level >= 2 else ())
                out[key] = median_of([{k: x[k] for k in keep} for x in res])
                if level == 3:
                    blk = median_of(accs)
                    for k in range(S):
                        blk[k]["other"] = out[key]["transformer"][k] - sum(blk[k].values())
                    out[key]["blocks"] = blk
            finally:
                hk.remove()
            cleanup(model)
            print(f"[ops] pass {key} done: image total {sum(out[key]['scale']):.0f} ms (scale loop)", flush=True)
            json.dump(out, open(os.path.join(args.out_dir, "ops.json"), "w"), indent=1)
    else:
        usagelog.start()
        lvl = 3 if args.mode == "usage3" else 1
        hk = Hooks(model, vae, lvl)
        imgs = []
        try:
            for r in range(args.reps + 1):
                hk.reset(keep_windows=(lvl == 3))
                torch.cuda.synchronize()
                time.sleep(args.gap)                                          # GPU idle: alignment mark for nsys
                e, t0, t1, t2 = one_image(model, vae, sched, cond, 100 + r, args)
                x = split(e, t0, t1, t2, S, 1)
                x["rep"] = r
                if lvl == 3:
                    T = lambda name: [t for l, t in e if l == name]
                    lp, lq, sp, sq, cp, cq, we = T("logits_pre"), T("logits_post"), T("samp_pre"), T("samp_post"), T("codes_pre"), T("codes_post"), T("we_post")
                    w = [list(v) for v in hk.wins]
                    for k in range(S):
                        w += [["logits", k, lp[k], lq[k], 0], ["sampling", k, sp[k], sq[k], 0], ["codes", k, cp[k], cq[k], 0]]
                        if k < S - 1:
                            w.append(["transition", k, cq[k], we[k], 0])
                    w.append(["vae_decode", S - 1, x["t_vae"][0], x["t_vae"][1], 0])
                    x["windows"] = w
                imgs.append(x)
        finally:
            hk.remove()
        torch.cuda.synchronize()
        time.sleep(args.gap)
        out["images"] = imgs
        json.dump(out, open(os.path.join(args.out_dir, "usage.json"), "w"), indent=1)
    print(f"N=1 ops profiling DONE mode={args.mode}", flush=True)


if __name__ == "__main__":
    main()
