"""The rig must recover known truth before it is pointed at anything unknown."""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
from versions.v001_guessing_number.world import World
from core.stats import tetrachoric, phi_coefficient, mean_pairwise, kish_neff, Phi_inv, bvn_upper
from core import model as M


def _world(vc, ve, seed=3):
    return World(n_tasks=8000, n_agents=9, var_c=vc, var_b=0.0, var_e=ve, seed=seed)


@pytest.mark.parametrize("vc,ve", [(0.25, 1.0), (1.0, 1.0), (3.0, 1.0)])
def test_tetrachoric_recovers_latent_rho(vc, ve):
    w = _world(vc, ve)
    rho_true = vc / (vc + ve)
    err = w.errors(1, seed=5)[:, :, 0]
    t = w.threshold_for(0.70, seed=99)
    Mtx = (err <= t).astype(int)
    tet = mean_pairwise(Mtx, "tetrachoric")
    assert abs(tet - rho_true) < 0.04, (tet, rho_true)


@pytest.mark.parametrize("vc,ve", [(0.25, 1.0), (1.0, 1.0), (3.0, 1.0)])
def test_phi_underestimates(vc, ve):
    """phi is attenuated by dichotomisation — the whole point of P7."""
    w = _world(vc, ve)
    rho_true = vc / (vc + ve)
    err = w.errors(1, seed=5)[:, :, 0]
    t = w.threshold_for(0.70, seed=99)
    Mtx = (err <= t).astype(int)
    phi = mean_pairwise(Mtx, "phi")
    assert phi < rho_true - 0.02, (phi, rho_true)
    assert kish_neff(9, phi) > kish_neff(9, rho_true)  # overstates independence


def test_continuous_variance_law():
    """Var of the mean of B errors = var_c + var_e/B, i.e. rho*s^2+(1-rho)s^2/B."""
    w = _world(1.0, 1.0)
    err = w.errors(1, seed=17)[:, :, 0]
    s2 = w.var_c + w.var_e
    rho = w.var_c / s2
    for B in (2, 3, 9):
        v = float(np.var(err[:, :B].mean(1)))
        pred = rho * s2 + (1 - rho) * s2 / B
        assert abs(v - pred) / pred < 0.08, (B, v, pred)


def test_bvn_edges():
    assert abs(bvn_upper(0.0, 0.0, 0.0) - 0.25) < 1e-3
    assert abs(bvn_upper(0.0, 0.0, 1.0) - 0.5) < 1e-3


def test_tetrachoric_roundtrip():
    """tetrachoric(phi(r)) == r for a synthetic 2x2."""
    from core.stats import Phi_inv as PI
    for r in (0.2, 0.5, 0.8):
        p = 0.7
        h = PI(1 - p)
        p11 = bvn_upper(h, h, r)
        phi = (p11 - p * p) / (p * (1 - p))
        assert abs(tetrachoric(phi=phi, p1=p, p2=p) - r) < 1e-3


def test_model_identities():
    assert abs(M.g(1, 0.5) - 1.0) < 1e-9
    assert abs(M.g(10**9, 0.25) - 2.0) < 1e-4
    assert abs(M.B_eff(0.25) - 4.0) < 1e-12
    assert M.oracle_coverage(1, 0.4, 0.5) < M.oracle_coverage(9, 0.4, 0.5)
    assert M.T50(0.5) == pytest.approx(1.0)


def test_vectorised_tetrachoric_matches_reference():
    """v004 needs ~4e5 tetrachoric solves, so core grew a vectorised path with a
    64-node Gauss-Legendre quadrature instead of the scalar 2000-node midpoint
    rule. It is an ADDITION: the scalar function stays the reference, and this
    test is the contract that the fast path did not quietly become a different
    estimator."""
    import itertools
    from core.stats import tetrachoric_vec, pair_margins, mean_tetrachoric
    rng = np.random.default_rng(11)
    c = rng.normal(size=(600, 1))
    Mtx = ((c * 0.8 + rng.normal(size=(600, 12)) * 0.6) + rng.normal(size=(1, 12)) * 0.6 > 0).astype(int)
    ref = np.array([tetrachoric(Mtx[:, i], Mtx[:, j])
                    for i, j in itertools.combinations(range(12), 2)])
    fast = tetrachoric_vec(*pair_margins(Mtx))
    assert np.nanmax(np.abs(ref - fast)) < 1e-4, np.nanmax(np.abs(ref - fast))
    assert abs(mean_tetrachoric(Mtx) - mean_pairwise(Mtx, "tetrachoric")) < 1e-5


def test_vectorised_tetrachoric_recovers_latent_rho():
    """Same recovery contract as the scalar estimator, on the fast path."""
    from core.stats import mean_tetrachoric
    w = _world(1.0, 1.0)
    err = w.errors(1, seed=5)[:, :, 0]
    t = w.threshold_for(0.70, seed=99)
    Mtx = (err <= t).astype(int)
    assert abs(mean_tetrachoric(Mtx) - 0.5) < 0.04
