"""Search with a perfect verifier.

    1. a number is picked in [1, 100]
    2. N agents are created
    3. each carries its own constant offset b_i
    4. every tick each agent proposes round(uniform[1,100] + b_i); the verifier
       answers yes/no
    5. repeat
    6. stop on first hit (time-to-solution) and, separately, when every agent
       has hit at least once (time-to-consensus)

Why this world is different from v001: there the question was *accuracy*, here
it is *search*. A perfect verifier turns the problem into coupon collecting,
and the operator being measured is a-posteriori selection at its ideal limit.

The structural fact that makes it interesting: an agent with offset b can only
ever propose values in [1+b, 100+b]. So target t is reachable by agent i iff

    t - 100 <= b_i <= t - 1

An offset is therefore not a handicap but a BLIND SPOT: no amount of sampling
fixes it, and a pool whose offsets all share a sign cannot reach one whole edge
of the target space. Time does not cure a shared prior; only diverse priors do.
"""
import math
import numpy as np

LO, HI = 1, 100
SPAN = HI - LO + 1


class SearchWorld:
    def __init__(self, n_trials=20000, n_agents=9, sigma_b=0.0, bias_mode="symmetric",
                 prior_clip=50, bias_floor=0.0, seed=0):
        """bias_mode: 'symmetric' (offsets both signs) or 'onesided' (all >= 0).
        The contrast between the two is the whole point of the world."""
        ss = np.random.SeedSequence(seed)
        r_t, r_b, self.rng = [np.random.default_rng(s) for s in ss.spawn(3)]
        self.n_trials, self.n_agents, self.sigma_b = n_trials, n_agents, sigma_b
        self.bias_mode, self.prior_clip, self.bias_floor = bias_mode, prior_clip, bias_floor
        self.targets = r_t.integers(LO, HI + 1, n_trials)
        if sigma_b == 0:
            b = np.zeros(n_agents)
        elif bias_mode == "onesided":
            # bias_floor pushes the WHOLE pool away from zero. Without it the
            # minimum of the pool sits near zero and rescues everyone, which is
            # itself the finding: a dead zone is governed by the pool's minimum
            # offset, not its mean.
            b = bias_floor + np.abs(r_b.normal(0, sigma_b, n_agents))
        else:
            b = r_b.normal(0, sigma_b, n_agents)
        self.b = np.clip(np.round(b), -prior_clip, prior_clip).astype(int)

    def reachable(self):
        """(n_trials, n_agents) bool: can agent i ever propose target t?"""
        t = self.targets[:, None]
        return (t - HI <= self.b[None, :]) & (self.b[None, :] <= t - LO)

    def hit_prob(self):
        """Per-tick probability of a hit, per (trial, agent). 1/SPAN or zero."""
        return self.reachable().astype(float) / SPAN

    def simulate(self, max_ticks=100000, seed=None):
        """Ticks until each agent's first hit. Drawn exactly from the geometric
        law rather than looped tick by tick — same process, no sampling error in
        the loop itself. Unreachable pairs get inf, which is the honest value:
        that agent never finds that target, however long the world runs."""
        rng = self.rng if seed is None else np.random.default_rng(seed)
        p = self.hit_prob()
        u = rng.random(p.shape)
        with np.errstate(divide="ignore", invalid="ignore"):
            ticks = np.ceil(np.log(u) / np.log1p(-p))
        ticks[p == 0] = np.inf
        ticks[ticks < 1] = 1.0
        ticks[ticks > max_ticks] = np.inf
        return ticks
