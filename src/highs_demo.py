"""
highs_demo.py - a 5-player toy auction that shows, step by step, what HiGHS does.

Problem: buy exactly 3 players, spend at most 10 cr, include at least 1 bowler,
maximise total rating.

Run:  python src/highs_demo.py
"""
import itertools

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

names = ["Rahul", "Buttler", "Chahal", "Shami", "Brar"]
rating = np.array([9, 7, 6, 5, 1.0])
price = np.array([6, 4, 5, 3, 1.0])
bowler = np.array([0, 0, 1, 1, 1.0])
BUDGET, SIZE = 10, 3


def fmt(x):
    return ", ".join(f"{n} {abs(float(v)):.2f}" for n, v in zip(names, x))


def lp(extra_rows=(), fixed=None):
    """LP relaxation (0 <= x <= 1) with optional extra '<=' rows and fixed variables."""
    A = [price, -bowler] + [row for row, _ in extra_rows]
    b = [BUDGET, -1] + [rhs for _, rhs in extra_rows]
    bounds = [(fixed or {}).get(i, (0, 1)) for i in range(5)]
    r = linprog(-rating, A_ub=np.array(A), b_ub=b, A_eq=np.ones((1, 5)), b_eq=[SIZE],
                bounds=bounds, method="highs")
    return (-r.fun, r.x.round(2)) if r.status == 0 else (None, None)


print("STEP 0  brute force (only possible because the problem is tiny)")
for combo in itertools.combinations(range(5), SIZE):
    c = list(combo)
    ok = price[c].sum() <= BUDGET and bowler[c].sum() >= 1
    if ok:
        print(f"   legal: {[names[i] for i in c]}  cost {price[c].sum():.0f}  rating {rating[c].sum():.0f}")

print("\nSTEP 1  LP relaxation (fractions allowed)")
v, x = lp()
print(f"   bound {v:.2f}   x = {fmt(x)}")

print("\nSTEP 2  add the cut  Rahul + Buttler <= 1   (6 + 4 = 10 cr leaves nothing for a 3rd player)")
v, x = lp(extra_rows=[(np.array([1, 1, 0, 0, 0.0]), 1)])
print(f"   bound {v:.2f}   x = {fmt(x)}")

print("\nSTEP 3  branching instead of cutting (what our own B&B would do)")
for val in (1, 0):
    v, x = lp(fixed={0: (val, val)})
    print(f"   Rahul = {val}:  bound {v:.2f}   x = {fmt(x)}")

print("\nSTEP 4  the real HiGHS MIP solver, with its log switched on")
res = milp(-rating,
           constraints=[LinearConstraint(np.array([price, bowler]), [-np.inf, 1], [BUDGET, np.inf]),
                        LinearConstraint(np.ones((1, 5)), SIZE, SIZE)],
           integrality=np.ones(5), bounds=Bounds(0, 1), options={"disp": True})
print("   HiGHS picks:", [n for n, xi in zip(names, res.x) if xi > 0.5], " rating", -res.fun)
