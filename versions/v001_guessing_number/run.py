"""v001 entry point. Every version exposes the same contract:

    META           dict describing the version
    DEFAULTS       dict of parameters
    run(**params)  -> dict of results (JSON-serialisable, deterministic)
"""
from .world import World
from .analyze import report

META = {
    "id": "v001",
    "title": "Мир угадывания числа",
    "date": "2026-08-30",
    "status": "стабильна",
    "object": "цель в [1,100]; агент выдаёт случайное число плюс свой константный приор",
    "adds": "базовая проверка: восстанавливают ли оценщики известную ρ; что гасят тики против агентов",
    "operators": ["агрегация (голосование)", "априорный отбор (охват оракула)"],
    "not_yet": ["апостериорный отбор с собственным ρ_v", "ρ_context / смертность агентов"],
    "evidence_level": "measured_polygon",
}

DEFAULTS = {"tasks": 6000, "agents": 9, "var_c": 1.0, "var_b": 1.0, "var_e": 1.0,
            "p": 0.70, "seed": 7}


def run(**kw):
    p = dict(DEFAULTS); p.update(kw)
    w = World(p["tasks"], p["agents"], p["var_c"], p["var_b"], p["var_e"], seed=p["seed"])
    out = {"params": p, "conditions": {}}
    for name, twosided in (("onesided_control", False), ("twosided", True)):
        out["conditions"][name] = report(w, p["p"], twosided=twosided)
    out["sweep_recovery"] = _sweep(p)
    return out


def _sweep(p):
    """Does the tetrachoric estimator recover rho across the whole range?"""
    import numpy as np
    from core.stats import mean_pairwise, kish_neff
    rows = []
    for vc in (0.15, 0.4, 1.0, 2.5, 6.0):
        w = World(8000, p["agents"], var_c=vc, var_b=0.0, var_e=1.0, seed=11)
        err = w.errors(1, seed=5)[:, :, 0]
        t = w.threshold_for(0.70, seed=99)
        M = (err <= t).astype(int)
        rows.append({"var_c": vc, "rho_true": vc / (vc + 1.0),
                     "phi": mean_pairwise(M, "phi"),
                     "tetrachoric": mean_pairwise(M, "tetrachoric")})
    return rows


def key_metrics(r):
    """The numbers this version exists to produce. Drift here is a real event —
    either the core changed or something broke. Everything else is detail."""
    o = r["conditions"]["onesided_control"]; t = r["conditions"]["twosided"]
    m = {
        "onesided.rho_variance": o["rho"]["variance_decomposition"],
        "onesided.phi": o["rho"]["phi_bar"],
        "onesided.tetrachoric": o["rho"]["tetrachoric_bar"],
        "onesided.n_eff_phi": o["n_eff"]["phi"],
        "onesided.n_eff_tetrachoric": o["n_eff"]["tetrachoric"],
        "onesided.n_eff_true": o["n_eff"]["true"],
        "onesided.p1": o["accuracy"]["p1"],
        "onesided.ceiling_pool": o["voting"]["ceiling_detail"]["pool"],
        "onesided.ceiling_population": o["voting"]["ceiling_detail"]["population"],
        "twosided.phi": t["rho"]["phi_bar"],
        "twosided.tetrachoric": t["rho"]["tetrachoric_bar"],
        "twosided.ceiling_pool": t["voting"]["ceiling_detail"]["pool"],
        "twosided.ceiling_population": t["voting"]["ceiling_detail"]["population"],
        "twosided.ceiling_from_tetrachoric": t["voting"]["ceiling_from_tetrachoric"],
        "twosided.ceiling_from_variance_rho": t["voting"]["ceiling_from_variance_rho"],
        "twosided.ceiling_from_phi": t["voting"]["ceiling_from_phi"],
    }
    for row in r["sweep_recovery"]:
        m["sweep.vc%.2f.tetrachoric" % row["var_c"]] = row["tetrachoric"]
        m["sweep.vc%.2f.phi" % row["var_c"]] = row["phi"]
    return m
