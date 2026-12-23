"""Scheduling policies: which requests are admitted, and which advance one scale in the next packed step.

All requests are waiting at t=0 (scenario (a)). Every policy only decides ADMISSION timing; every
admitted request advances one scale per step, so the *phase* (which scale each request is at) is what
differs between policies:

  lockstep       waves of `slots` requests move through the 13 scales together (= static batching, but
                 inside our engine: same-scale items are packed, M is small early and large late).
  stagger:K      admit one request every K steps while a KV slot is free -> requests sit at different
                 scales, every step mixes scales (the professor's picture). K=auto -> ceil(n_scales/slots),
                 i.e. evenly spread phases over the 13 scales.
  cap:R          like stagger:auto-less greedy admission (admit whenever a slot is free), but each step
                 packs at most R rows (2*tokens per item), most-advanced request first.
"""
import math


class Policy:
    name = "base"

    def n_admit(self, step, active, waiting, n_free):
        raise NotImplementedError

    def select(self, step, active):
        raise NotImplementedError

    def __repr__(self):
        return self.name


class Lockstep(Policy):
    name = "lockstep"

    def n_admit(self, step, active, waiting, n_free):
        return 0 if active else min(n_free, len(waiting))

    def select(self, step, active):
        return list(active)


class Stagger(Policy):
    def __init__(self, k=None, n_scales=13, slots=1):
        self.k = int(k) if k else max(1, math.ceil(n_scales / max(1, slots)))
        self.name = f"stagger:{self.k}"
        self._last = None

    def n_admit(self, step, active, waiting, n_free):
        if not waiting or not n_free:
            return 0
        if self._last is None or step - self._last >= self.k:
            self._last = step
            return 1
        return 0

    def select(self, step, active):
        return list(active)


class RowCap(Policy):
    def __init__(self, rows):
        self.rows = int(rows)
        self.name = f"cap:{self.rows}"

    def n_admit(self, step, active, waiting, n_free):
        return min(n_free, len(waiting))

    def select(self, step, active):
        run, used = [], 0
        for r in sorted(active, key=lambda r: (-r.si, r.rid)):     # most advanced first -> frees slots sooner
            cost = 2 * r.next_tokens()
            if not run or used + cost <= self.rows:
                run.append(r)
                used += cost
        return run


class Prime(Policy):
    """'primary + backfill': the most advanced active request (the PRIMARY) advances every step at full speed.
    Every other active request may only advance while it is still in its cheap early scales (si < K): those small
    steps are launch-bound, so they ride along in the primary's step almost for free.  Once a request has reached
    scale K it WAITS (holding only the small early KV) until it becomes the primary.
      prime:K  others advance whenever si < K            (pool of pre-warmed requests refilled continuously)
      gap:K    others advance only while the PRIMARY itself is in its early phase (primary.si < K)  (= fill the idle gaps of A only)
    """

    def __init__(self, k=7, gap_only=False):
        self.k, self.gap_only = int(k), gap_only
        self.name = f"{'gap' if gap_only else 'prime'}:{self.k}"

    def n_admit(self, step, active, waiting, n_free):
        return min(n_free, len(waiting))

    def select(self, step, active):
        primary = min(active, key=lambda r: (-r.si, r.rid))
        run = [primary]
        if not self.gap_only or primary.si < self.k:
            run += [r for r in active if r is not primary and r.si < self.k]
        return run


class Fit(Policy):
    """'primary first, fill only what does not slow the primary'.  The most advanced request (PRIMARY) runs every step.
    Other requests, most advanced first, ride along if the SUM of their measured marginal step cost (calib.calibrate)
    stays within eps * (primary's step time alone).  When the primary saturates the GPU every marginal cost exceeds the
    budget, so nothing is added; when it is small (launch-bound) several small steps fit.  fit:0.05 -> eps = 5%."""

    def __init__(self, eps, alone, marg):
        self.eps, self.alone, self.marg = float(eps), alone, marg
        self.name = f"fit:{self.eps:g}"

    def n_admit(self, step, active, waiting, n_free):
        return min(n_free, len(waiting))

    def select(self, step, active):
        order = sorted(active, key=lambda r: (-r.si, r.rid))
        primary, run = order[0], [order[0]]
        t0 = self.alone.get(primary.si)
        if t0 is None:                                   # no calibration for this scale (last scale) -> primary alone
            return run
        budget, used = self.eps * t0, 0.0
        for r in order[1:]:
            m = self.marg.get((primary.si, r.si))
            if m is not None and used + m <= budget:
                run.append(r)
                used += m
        return run


class Lut(Policy):
    """ver19, framework 1 (Lookup Table scheduling).
    The most advanced request (MAIN, scale p) runs in every step.  Another request (scale s) is put into the same step
    only when the Lookup Table says that this saves time:
        saving = alone[s] - added[p][s]  >=  margin_ms
      alone[s]     : measured time of a step that holds scale s only
      added[p][s]  : measured time (scale p and scale s in one step) - alone[p]
    A request that is not put in keeps its KV slot and waits; it is judged again in the next step.
    With more than one candidate the candidates are judged one after another, most advanced first (see marginal)."""

    def __init__(self, lut, margin_ms=5.0):
        self.alone = {int(k): float(v) for k, v in lut["fit_alone"].items()}
        self.added = {tuple(int(x) for x in k.split(",")): float(v) for k, v in lut["fit_marg"].items()}
        self.margin = float(margin_ms)
        self.name = f"lut:{self.margin:g}"

    def n_admit(self, step, active, waiting, n_free):
        return min(n_free, len(waiting))

    def saving(self, p, s):
        a = self.added.get((p, s))
        return None if a is None else self.alone[s] - a

    def marginal(self, p, s, present):
        """ver23: time one more scale-s request adds to a step whose Main is at scale p.
        If a scale-s request is already in the step, the newcomer joins its group: the table's same-scale value
        added[s][s] (measured with two requests).  Otherwise the table's added[p][s].
        The table only holds PAIRS; for three or more requests in a step this is an estimate, and the measured step
        times of the usage run (csv/steps) are what checks it."""
        key = (s, s) if s in present else (p, s)
        return self.added.get(key)

    def select(self, step, active):
        order = sorted(active, key=lambda r: (-r.si, r.rid))
        main, run, present = order[0], [order[0]], {order[0].si}
        for r in order[1:]:
            a = self.marginal(main.si, r.si, present)
            if a is not None and self.alone[r.si] - a >= self.margin:
                run.append(r)
                present.add(r.si)
        return run


class LutPct(Lut):
    """ver24, framework 1 with a PERCENT limit.
    The most advanced request (MAIN, scale p) runs in every step.  Other requests are put into the same step, most
    advanced first, while the step grows by at most  pct %  of the time MAIN's scale needs alone:
        (sum of the added times of everything put in)  <=  pct/100 * alone[p]
    The added time of one more request is Lut.marginal (table value; an estimate for 3 or more requests in a step).
    One more condition: a request is only put in when that is faster than running its scale alone later
    (added time < alone[s]).  Without it a big MAIN (S12: 1379 ms, 10 % = 138 ms) would take in a scale that costs more
    to add than to run alone."""

    def __init__(self, lut, pct=5.0):
        super().__init__(lut, 0.0)
        self.pct = float(pct)
        self.name = f"lutpct:{self.pct:g}"

    def select(self, step, active):
        order = sorted(active, key=lambda r: (-r.si, r.rid))
        main, run, present, used = order[0], [order[0]], {order[0].si}, 0.0
        budget = self.pct / 100.0 * self.alone[main.si]
        for r in order[1:]:
            a = self.marginal(main.si, r.si, present)
            if a is None:
                continue
            a = max(a, 0.0)
            if used + a <= budget and a < self.alone[r.si]:
                run.append(r)
                present.add(r.si)
                used += a
        return run


_LUT = None


def set_lut(path):
    """ver19: called once by common.finalize_args when --lut FILE is given; 'lut:MARGIN' policies then read this table."""
    global _LUT
    import json
    _LUT = json.load(open(path))
    return _LUT


def make_policy(spec: str, n_scales: int, slots: int, calib=None):
    """'lockstep' | 'stagger' | 'stagger:K' | 'cap:ROWS' | 'prime:K' | 'gap:K' | 'fit:EPS' (needs calib=(alone, marg))
    | 'lut' | 'lut:MARGIN_MS' (ver19, needs --lut FILE) | 'lutpct:PERCENT' (ver24, needs --lut FILE)"""
    p = spec.split(":")
    if p[0] == "lutpct":                                                      # ver24
        assert _LUT is not None, "policy 'lutpct' needs  --lut <lut.json>"
        return LutPct(_LUT, p[1] if len(p) > 1 else 5.0)
    if p[0] == "lut":
        assert _LUT is not None, "policy 'lut' needs  --lut <lut.json>  (made by lut_report_ver03.py)"
        return Lut(_LUT, p[1] if len(p) > 1 else 5.0)
    if p[0] == "fit":
        assert calib is not None, "fit:EPS needs calibration (sweep.py does it automatically)"
        return Fit(p[1] if len(p) > 1 else 0.05, *calib)
    if p[0] == "lockstep":
        return Lockstep()
    if p[0] == "stagger":
        return Stagger(p[1] if len(p) > 1 and p[1] != "auto" else None, n_scales, slots)
    if p[0] == "cap":
        return RowCap(int(p[1]))
    if p[0] in ("prime", "gap"):
        return Prime(p[1] if len(p) > 1 else 7, gap_only=(p[0] == "gap"))
    raise ValueError(spec)
