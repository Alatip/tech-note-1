"""The one-factor theory from the note. Pure functions, no data."""
import math
import numpy as np
from .stats import Phi_inv, phi_scalar, Phi


def g(B, rho):
    """Gain factor: the ensemble equals one agent with margin multiplied by g."""
    return 1.0 / math.sqrt(rho + (1.0 - rho) / B)


def g_max(rho):
    return 1.0 / math.sqrt(rho)


def B_eff(rho):
    return 1.0 / rho


def p_vote(B, rho, mu):
    """Predicted accuracy of averaging B agents."""
    return phi_scalar(mu * g(B, rho))


def p_vote_ceiling(rho, mu):
    return phi_scalar(mu / math.sqrt(rho))


def oracle_coverage(B, rho, mu, n=2001, lim=6.0):
    """O(B): P(at least one of B correct) under the one-factor model.
    This is the a-priori selection (routing) envelope — NOT bounded by 1/rho."""
    h = 2 * lim / (n - 1)
    c = -lim + np.arange(n) * h
    w = np.exp(-c * c / 2) / math.sqrt(2 * math.pi)
    pj = Phi((mu + math.sqrt(rho) * c) / math.sqrt(1 - rho))
    return float(np.sum(w * (1 - (1 - pj) ** B)) * h)


def mu_select(B, rho, mu, rho_v=0.0):
    """A-posteriori selection: effective margin under best-of-B with a verifier."""
    B = max(B, 1.0001)
    return mu + math.sqrt(1 - rho) * math.sqrt(1 - rho_v) * math.sqrt(2 * math.log(B))


def p_select(B, rho, mu, rho_v=0.0):
    return phi_scalar(mu_select(B, rho, mu, rho_v))


def T50(p):
    """Task horizon: steps survived with probability 0.5."""
    p = min(max(p, 1e-9), 1 - 1e-12)
    return math.log(0.5) / math.log(p)


def mu_from_p(p):
    return Phi_inv(p)
