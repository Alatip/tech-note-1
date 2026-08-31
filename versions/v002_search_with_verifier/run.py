"""v002 — поиск с идеальным верификатором."""
import math
import numpy as np
from .world import SearchWorld, SPAN, HI

META = {
    "id": "v002",
    "title": "Поиск с идеальным верификатором",
    "date": "2026-08-30",
    "status": "стабильна",
    "object": "загаданное число в [1,100]; агенты предлагают варианты, верификатор отвечает да/нет; цикл до попадания",
    "adds": "апостериорный отбор в идеальном пределе: время до решения, суммарная работа, мёртвые зоны от смещений",
    "operators": ["апостериорный отбор (идеальный верификатор)"],
    "not_yet": ["верификатор с собственной ошибкой ρ_v", "априорная маршрутизация по входу"],
    "evidence_level": "measured_polygon",
}

DEFAULTS = {"trials": 20000, "agents": 9, "sigma_b": 0.0, "seed": 5}
NS = [1, 2, 3, 5, 9, 20, 50]
SIGMAS = [0.0, 5.0, 15.0, 30.0, 50.0]


def _stats(w, ticks):
    first = ticks.min(1)
    every = ticks.max(1)
    reach = w.reachable()
    k = reach.sum(1)
    solvable = np.isfinite(first)
    return {
        "n_agents": int(w.n_agents),
        "sigma_b": float(w.sigma_b),
        "bias_mode": w.bias_mode,
        "bias_floor": float(w.bias_floor),
        "min_abs_bias": int(np.abs(w.b).min()),
        "mean_reachable_agents": float(k.mean()),
        "unsolvable_fraction": float((~solvable).mean()),
        "ticks_to_first_mean": float(first[solvable].mean()) if solvable.any() else float("inf"),
        "ticks_to_first_median": float(np.median(first[solvable])) if solvable.any() else float("inf"),
        "work_to_first_mean": float((first[solvable] * w.n_agents).mean()) if solvable.any() else float("inf"),
        "ticks_to_all_mean": float(every[np.isfinite(every)].mean()) if np.isfinite(every).any() else float("inf"),
        "consensus_impossible_fraction": float((~np.isfinite(every)).mean()),
    }


def _predicted_first(k):
    """1 / (1 - (1 - 1/SPAN)^k) — expected ticks to first hit with k reachable agents."""
    if k <= 0:
        return float("inf")
    return 1.0 / (1.0 - (1.0 - 1.0 / SPAN) ** k)


def run(**kw):
    p = dict(DEFAULTS); p.update(kw)
    out = {"params": p, "scaling_no_bias": [], "bias_sweep": [], "onesided_vs_symmetric": []}

    # 1. scaling in N with no bias: the clean coupon-collector regime
    for n in NS:
        w = SearchWorld(p["trials"], n, sigma_b=0.0, seed=p["seed"])
        s = _stats(w, w.simulate(seed=p["seed"] + n))
        s["predicted_ticks_to_first"] = _predicted_first(n)
        s["predicted_work"] = _predicted_first(n) * n
        out["scaling_no_bias"].append(s)

    # 2. bias sweep at fixed N: how offsets carve out dead zones
    for sg in SIGMAS:
        w = SearchWorld(p["trials"], p["agents"], sigma_b=sg, seed=p["seed"])
        s = _stats(w, w.simulate(seed=p["seed"] + 1))
        s["predicted_ticks_at_mean_k"] = _predicted_first(s["mean_reachable_agents"])
        out["bias_sweep"].append(s)

    # 3. the headline contrast: same spread, offsets sharing a sign or not
    for mode in ("symmetric", "onesided"):
        for sg in (15.0, 30.0):
            w = SearchWorld(p["trials"], p["agents"], sigma_b=sg, bias_mode=mode, seed=p["seed"])
            out["onesided_vs_symmetric"].append(_stats(w, w.simulate(seed=p["seed"] + 2)))
    # 4. the dead zone, made to bite: the whole pool pushed off zero
    out["dead_zone"] = []
    for floor in (0, 5, 10, 20, 40):
        w = SearchWorld(p["trials"], p["agents"], sigma_b=5.0, bias_mode="onesided",
                        bias_floor=floor, seed=p["seed"])
        s = _stats(w, w.simulate(seed=p["seed"] + 3))
        s["predicted_unsolvable"] = float(min(w.b.min(), HI) / SPAN) if w.b.min() > 0 else 0.0
        out["dead_zone"].append(s)
    return out


def key_metrics(r):
    m = {}
    for s in r["scaling_no_bias"]:
        n = s["n_agents"]
        m["scale.N%d.ticks_first" % n] = s["ticks_to_first_mean"]
        m["scale.N%d.work" % n] = s["work_to_first_mean"]
        m["scale.N%d.ticks_all" % n] = s["ticks_to_all_mean"]
    for s in r["bias_sweep"]:
        sg = s["sigma_b"]
        m["bias.s%02d.unsolvable" % sg] = s["unsolvable_fraction"]
        m["bias.s%02d.mean_k" % sg] = s["mean_reachable_agents"]
        m["bias.s%02d.ticks_first" % sg] = s["ticks_to_first_mean"]
    for s in r["dead_zone"]:
        m["dead.floor%02d.unsolvable" % s["bias_floor"]] = s["unsolvable_fraction"]
        m["dead.floor%02d.min_bias" % s["bias_floor"]] = s["min_abs_bias"]
    for s in r["onesided_vs_symmetric"]:
        m["mode.%s.s%02d.unsolvable" % (s["bias_mode"], s["sigma_b"])] = s["unsolvable_fraction"]
    return m
