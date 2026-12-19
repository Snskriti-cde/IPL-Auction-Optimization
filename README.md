# IPL Auction Optimization

**Question:** with a ₹120 crore purse, which players should an IPL franchise buy, and which XI should it play, to field the strongest team?

We answer it with an **integer linear program** built on real IPL data (ball-by-ball 2008–2026, auctions 2013–2026). We solve it three ways (exact solver, our own branch & bound, greedy), study what money and each rule are worth through **duality**, and test the chosen squads **out of sample** against what the players actually did the next season.

---

## Run everything in one click

**Windows:** double-click **`run_all.bat`**

**Any terminal** (run it from this folder):

```
python -m pip install -r requirements.txt     # first time only
python src/run_all.py                         # about 30 seconds
python src/run_all.py --scaling               # also runs the slow scaling test (+1.5 min)
```

It prints one short summary, saves it to `results/SUMMARY.md`, and writes every table and chart to `results/`.

```
[1] Optimal squad (2025 pool, 120 cr purse)
    Best objective      364.63   (XI value 361.23 + 0.25 x bench)
    Money spent         119.95 of 120 cr   |   squad of 18
    LP bound            365.39   (integrality gap 0.21%)
[2] Solver comparison         greedy 6.15% below optimum, our B&B exact in 40 nodes
[3] Sensitivity and duality   1 extra crore = 0.66 rating; lambda* = 0.662
[4] Backtest                  robust model beats random squads in all 4 auctions
[5] Self-tests                all passed
```

> First time on a new computer, if `data/processed/players_2025.csv` is missing, build the data first:
> `python src/data_prep.py` and then `python src/valuation.py`

---

## The model

For each player *i* in the 2025 auction pool: price (what he actually sold for, in crore), role, overseas flag, and a **rating** (expected runs above an average player over a season).

```
x_i = 1  buy player i         (squad)
y_i = 1  player i plays       (XI),    y_i <= x_i

maximize   sum r_i*y_i  +  rho * sum r_i*(x_i - y_i)      rho = 0.25 (bench weight)
```

| Squad (auction) | XI (match day) |
|---|---|
| total price ≤ 120 cr | exactly 11 players |
| 18 ≤ size ≤ 25 | overseas ≤ 4 |
| overseas ≤ 8 | keeper ≥ 1 |
| keepers ≥ 2 | batting options ≥ 5 |
| batting options ≥ 8, bowling options ≥ 8 | bowling options ≥ 5 |

**Scope:** this is a *price-taker* model. Prices are fixed at the observed hammer prices, and there is no bidding against rival teams.

---

## What each file does

| File | Job |
|---|---|
| `src/config.py` | All rules, paths and units (everything in crore) |
| `src/data_prep.py` | Ball-by-ball → player-season stats; 14 auction files → one table; name matching |
| `src/valuation.py` | Ratings with season normalisation, recency weights and empirical-Bayes shrinkage → `players_2025.csv` |
| `src/model.py` | The ILP, the independent rule checker, the DP for the best XI, LP relaxation and shadow prices |
| `src/solvers.py` | Exact ILP (HiGHS), greedy, **our own branch & bound**, scaling test |
| `src/sensitivity.py` | Purse sweep, shadow prices, **Lagrangian relaxation**, rule and ρ sensitivity |
| `src/backtest.py` | Out-of-sample test on the 2022–2025 auctions, robust (uncertainty-penalised) model |
| `src/highs_demo.py` | 5-player toy example showing step by step how HiGHS solves an ILP |
| `src/run_all.py` | **One-click runner**: runs all of the above and prints the summary |
| `tests/test_solvers.py` | Checks every solver returns a legal squad, B&B = HiGHS, DP = ILP |

Each script can also be run on its own, e.g. `python src/solvers.py` or `python src/sensitivity.py`.

---

## Key results

| | Result |
|---|---|
| Optimal squad | 364.63 objective, 119.95 of 120 cr, 18 players |
| LP relaxation | bound 365.39, integrality gap 0.21% |
| Greedy (value for money) | 6.15% below optimum; up to 13% on larger pools |
| Our branch & bound | same optimum as HiGHS, proven in 40 nodes |
| Value of 1 crore | 0.66 rating (LP shadow price) = λ* 0.662 (Lagrangian dual) |
| Costliest rule | 5-bowler XI minimum (a 6th bowler costs −16.0) |
| Backtest | robust model beats random squads in all 4 auctions (mean 87th percentile) |

## Outputs in `results/`

| File | Contents |
|---|---|
| `SUMMARY.md` | The one-page summary printed by `run_all.py` |
| `sens_purse.png` | Value vs purse (diminishing returns) and the marginal value of money |
| `sens_lagrangian.png` | Lagrangian bound L(λ) and λ* |
| `backtest.png` | Where each strategy landed among 300 random legal squads |
| `*.csv` | Every table behind the charts |
| `logs/` | Full printed output of each step |

## Limitations

- Price-taker model: no rival bidding, and prices are fixed.
- Retained players are not in the auction data.
- ρ = 0.25 is an assumption (tested in `sensitivity.py`).
- Bowling ratings are compressed relative to batting.
- Ratings predict next-season performance only weakly.
