"""Run:  python -m pytest tests -q     (or: python tests/test_solvers.py)
Checks that every solver returns a LEGAL squad and that our branch and bound
matches the HiGHS optimum (within the 0.01% gap tolerance both use)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config as C          # noqa: E402
import model as M           # noqa: E402
import solvers as S         # noqa: E402


def pools():
    real = M.load_pool(verbose=False)
    rng = np.random.default_rng(C.SEED)
    yield real
    for n in (50, 90, 130):
        yield real.subset(rng.choice(real.n, n, replace=False))
    yield M.synthetic_pool(300, seed=1)


def test_all_solvers_legal_and_bnb_exact():
    for P in pools():
        ex = M.solve_milp(P)
        assert ex.feasible, ex.violations
        g = S.greedy_repair(P)
        bb = S.branch_and_bound(P, incumbent=g)
        for s in (g, bb):
            assert s.feasible, (s.method, s.violations)
            assert s.obj <= ex.obj * (1 + 1e-4) + 1e-6, (s.method, "beats the optimum?")
        assert bb.obj >= ex.obj * (1 - 1e-4) - 1e-6


def test_dp_matches_ilp_xi():
    P = M.load_pool(verbose=False)
    ex = M.solve_milp(P)
    v, _ = M.best_xi(P, np.flatnonzero(ex.x))
    assert abs(v - ex.xi_value) < 1e-6


if __name__ == "__main__":
    test_all_solvers_legal_and_bnb_exact(); test_dp_matches_ilp_xi(); print("all tests passed")
