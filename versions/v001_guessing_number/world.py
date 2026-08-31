"""The guessing world.

Task: a hidden number in [1, 100].
Agent: on each tick emits a random number plus its own constant prior (bias).

The error of agent i on task t at tick n decomposes into exactly three parts:

    err = c_t          shared component  — every agent carries it on this task
        + b_i          agent prior       — constant for the agent, fixed at birth
        + e_{i,t,n}    tick noise        — fresh every draw

This is the whole point of the polygon: the TRUE latent correlation is known
by construction,

    rho = var_c / (var_c + var_b + var_e)

so the rig's estimators can be checked against a number nobody had to measure.
It also separates the three operators cleanly:

    repeat one agent over ticks  -> kills e only          (self-consistency)
    average over agents          -> kills e and b, floor at var_c   (voting)
    select by outcome            -> a different operator entirely   (verification)
"""
import math
import numpy as np

LO, HI = 1, 100


class World:
    def __init__(self, n_tasks=500, n_agents=9, var_c=1.0, var_b=1.0, var_e=1.0,
                 prior_clip=50.0, seed=0):
        self.n_tasks, self.n_agents = n_tasks, n_agents
        self.var_c, self.var_b, self.var_e = var_c, var_b, var_e
        # Independent streams per quantity. One shared stream would make the
        # agents' priors depend on n_tasks — changing how much you measure would
        # change what you are measuring. Found the hard way, 2026-08-30.
        ss = np.random.SeedSequence(seed)
        r_t, r_b, r_c, self.rng = [np.random.default_rng(s) for s in ss.spawn(4)]
        self.targets = r_t.integers(LO, HI + 1, n_tasks)
        # each agent's prior: a constant, drawn once, clipped to [-50, +50]
        self.b = np.clip(r_b.normal(0, math.sqrt(var_b), n_agents), -prior_clip, prior_clip)
        # shared component: one per task, identical for every agent
        self.c = r_c.normal(0, math.sqrt(var_c), n_tasks)

    @property
    def rho_true(self):
        """Latent error correlation between two agents, by construction."""
        return self.var_c / (self.var_c + self.var_b + self.var_e)

    @property
    def sigma(self):
        return math.sqrt(self.var_c + self.var_b + self.var_e)

    def errors(self, n_ticks=1, seed=None):
        """(n_tasks, n_agents, n_ticks) array of signed errors."""
        rng = self.rng if seed is None else np.random.default_rng(seed)
        e = rng.normal(0, math.sqrt(self.var_e), (self.n_tasks, self.n_agents, n_ticks))
        return self.c[:, None, None] + self.b[None, :, None] + e

    def guesses(self, n_ticks=1, seed=None):
        return self.targets[:, None, None] + self.errors(n_ticks, seed)

    # ---- correctness criteria -------------------------------------------
    def correct_twosided(self, err, tol):
        """|err| <= tol. The natural criterion — and it VIOLATES the one-factor
        probit assumption, because the latent (-|err|) is not normal. Kept on
        purpose: the polygon should show where the model bends."""
        return (np.abs(err) <= tol).astype(int)

    def correct_onesided(self, err, thresh=0.0):
        """err <= thresh. Artificial as a notion of 'correct', but the latent IS
        normal with a single threshold, so this is the control condition where
        the theory must hold exactly."""
        return (err <= thresh).astype(int)

    def tolerance_for(self, p_target, n_ticks=1, seed=1234):
        """Tolerance giving marginal accuracy ~= p_target under |err| <= tol."""
        err = self.errors(n_ticks, seed)[:, :, 0].ravel()
        return float(np.quantile(np.abs(err), p_target))

    def threshold_for(self, p_target, n_ticks=1, seed=1234):
        err = self.errors(n_ticks, seed)[:, :, 0].ravel()
        return float(np.quantile(err, p_target))
