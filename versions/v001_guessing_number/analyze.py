"""Full report on a World: theory vs measurement, every number auditable."""
import math
import numpy as np
from core import model as M
from core.stats import (phi_coefficient, tetrachoric, mean_pairwise, kish_neff,
                    Phi_inv, phi_scalar, bootstrap_ci)


def rho_definitions(w):
    """Three different rho's live in this world. Conflating them is a real
    failure mode, so the rig names all three."""
    vc, vb, ve = w.var_c, w.var_b, w.var_e
    return {
        "rho_variance_decomposition": vc / (vc + ve),
        "rho_marginal_over_agent_draws": vc / (vc + vb + ve),
        "note": ("Two traps, both found by this polygon. (1) An agent's prior b_i "
                 "is a CONSTANT offset, not variance across tasks: it moves that "
                 "agent's accuracy but not its correlation with another agent, so "
                 "the marginal rho is NOT what an error matrix measures. (2) The "
                 "variance-decomposition rho sets the averaging ceiling only when "
                 "correctness is a ONE-SIDED threshold on the latent. Under a "
                 "two-sided |err|<=tol criterion the latent is folded, the mapping "
                 "breaks, and the ceiling must be measured, not derived."),
    }


def measure_binary(Mtx):
    """phi, tetrachoric, and the n_eff each implies."""
    k = Mtx.shape[1]
    phi = mean_pairwise(Mtx, "phi")
    tet = mean_pairwise(Mtx, "tetrachoric")
    return {
        "k": k,
        "p1_mean": float(Mtx.mean()),
        "p1_per_config": [round(float(x), 4) for x in Mtx.mean(0)],
        "phi_bar": phi, "tetrachoric_bar": tet,
        "attenuation": tet - phi,
        "n_eff_phi": kish_neff(k, phi), "n_eff_tetrachoric": kish_neff(k, tet),
    }


def vote_curve(err, tol, Bs, twosided=True, seed=0, n_draw=400):
    """Empirical accuracy of averaging B agents' guesses, by resampling which
    agents are in the pool. err: (n_tasks, n_agents)."""
    rng = np.random.default_rng(seed)
    n_tasks, k = err.shape
    out = {}
    for B in Bs:
        if B > k:
            continue
        accs = []
        reps = 1 if B == k else n_draw
        for _ in range(reps):
            idx = rng.choice(k, B, replace=False) if B < k else np.arange(k)
            m = err[:, idx].mean(1)
            ok = (np.abs(m) <= tol) if twosided else (m <= tol)
            accs.append(float(ok.mean()))
        out[B] = float(np.mean(accs))
    return out


def tick_curve(w, tol, Ns, twosided=True, seed=11):
    """Averaging ONE agent over N ticks (self-consistency). Kills e only —
    the shared component and the agent's own prior survive untouched."""
    rng = np.random.default_rng(seed)
    out = {}
    maxN = max(Ns)
    e = rng.normal(0, math.sqrt(w.var_e), (w.n_tasks, w.n_agents, maxN))
    base = w.c[:, None] + w.b[None, :]
    for N in Ns:
        m = base + e[:, :, :N].mean(2)
        ok = (np.abs(m) <= tol) if twosided else (m <= tol)
        out[N] = float(ok.mean())
    return out


def oracle_curve(err, tol, Bs, twosided=True, seed=1, n_draw=400):
    """O(B): at least one of B agents inside tolerance — the routing envelope."""
    rng = np.random.default_rng(seed)
    n_tasks, k = err.shape
    ok = (np.abs(err) <= tol) if twosided else (err <= tol)
    out = {}
    for B in Bs:
        if B > k:
            continue
        vals = []
        reps = 1 if B == k else n_draw
        for _ in range(reps):
            idx = rng.choice(k, B, replace=False) if B < k else np.arange(k)
            vals.append(float(ok[:, idx].any(1).mean()))
        out[B] = float(np.mean(vals))
    return out


def empirical_ceiling(w, tol, twosided=True, B=4000, seed=77):
    """Two different asymptotes, and confusing them is a live trap.

    pool:       average ever more draws FROM THIS POOL of agents. Converges to
                c_t + mean(b_pool) — the pool's own bias does not average away.
                This is the ceiling of the swarm you actually have.
    population: fresh agents from the population. Converges to c_t + 0.
                This is the ceiling of a swarm you could hire.

    Reporting the population figure as "the ceiling" flatters a biased pool,
    which is exactly what an LLM pool sharing an RLHF bias would do.
    """
    rng = np.random.default_rng(seed)
    e = rng.normal(0, math.sqrt(w.var_e), (w.n_tasks, B))
    out = {}
    for name, bias in (("pool", float(w.b.mean())), ("population", 0.0)):
        m = w.c + bias + e.mean(1)
        ok = (np.abs(m) <= tol) if twosided else (m <= tol)
        out[name] = float(ok.mean())
    out["pool_mean_bias"] = float(w.b.mean())
    return out


def report(w, p_target=0.70, twosided=True, n_boot=400):
    err = w.errors(1, seed=101)[:, :, 0]
    tol = (w.tolerance_for(p_target, seed=1234) if twosided
           else w.threshold_for(p_target, seed=1234))
    Mtx = (np.abs(err) <= tol).astype(int) if twosided else (err <= tol).astype(int)

    defs = rho_definitions(w)
    rho_true = defs["rho_variance_decomposition"]
    binm = measure_binary(Mtx)

    # empirical latent correlation straight off the continuous errors
    C = np.corrcoef(err.T)
    rho_emp_continuous = float(np.mean(C[np.triu_indices(w.n_agents, 1)]))

    p1 = binm["p1_mean"]
    mu = Phi_inv(min(max(p1, 1e-4), 1 - 1e-4))
    Bs = [1, 2, 3, 5, 7, 9]
    pred_vote = {B: M.p_vote(B, rho_true, mu) for B in Bs}
    act_vote = vote_curve(err, tol, Bs, twosided)
    pred_oracle = {B: M.oracle_coverage(B, rho_true, mu) for B in Bs}
    act_oracle = oracle_curve(err, tol, Bs, twosided)
    ticks = tick_curve(w, tol, [1, 2, 5, 10, 50], twosided)

    lo, hi = bootstrap_ci(Mtx, lambda X: mean_pairwise(X, "phi"), n_boot=n_boot)
    lo_t, hi_t = bootstrap_ci(Mtx, lambda X: mean_pairwise(X, "tetrachoric"),
                              n_boot=max(60, n_boot // 5))

    return {
        "world": {"n_tasks": w.n_tasks, "n_agents": w.n_agents,
                  "var_c": w.var_c, "var_b": w.var_b, "var_e": w.var_e,
                  "criterion": "|err| <= tol (two-sided)" if twosided else "err <= t (one-sided, model-exact)",
                  "tol": round(tol, 4)},
        "rho": {"variance_decomposition": rho_true,
                "true_marginal": defs["rho_marginal_over_agent_draws"],
                "empirical_continuous": rho_emp_continuous,
                "phi_bar": binm["phi_bar"], "phi_ci95": [lo, hi],
                "tetrachoric_bar": binm["tetrachoric_bar"], "tetrachoric_ci95": [lo_t, hi_t],
                "note": defs["note"]},
        "n_eff": {"phi": binm["n_eff_phi"], "tetrachoric": binm["n_eff_tetrachoric"],
                  "true": kish_neff(w.n_agents, rho_true)},
        "accuracy": {"p1": p1, "mu": mu, "per_config": binm["p1_per_config"]},
        "voting": {"predicted": pred_vote, "actual": act_vote,
                   "ceiling_from_variance_rho": M.p_vote_ceiling(rho_true, mu),
                   "ceiling_from_tetrachoric": M.p_vote_ceiling(max(binm["tetrachoric_bar"], 1e-3), mu),
                   "ceiling_from_phi": M.p_vote_ceiling(max(binm["phi_bar"], 1e-3), mu),
                   "ceiling_measured": empirical_ceiling(w, tol, twosided)["pool"],
                   "ceiling_detail": empirical_ceiling(w, tol, twosided)},
        "routing_oracle": {"predicted": pred_oracle, "actual": act_oracle},
        "ticks_self_consistency": ticks,
    }
