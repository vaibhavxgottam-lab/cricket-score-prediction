"""Predict the final innings score in a limited-overs cricket match.

Run:  python main.py
"""

import argparse
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

FEATURES = ["overs_done", "runs", "wickets", "run_rate", "last5_runs", "dot_ball_pct", "venue_avg", "batting_strength"]
TOTAL_OVERS = 20


def make_dataset(n=3000, seed=71):
    rng = np.random.default_rng(seed)
    overs = rng.uniform(4, 19, n)
    rr = np.clip(rng.normal(8.2, 1.6, n), 4.5, 13.5)
    runs = np.round(overs * rr).astype(int)
    wickets = np.clip(rng.binomial(8, overs / 24), 0, 9)
    last5 = np.clip(rng.normal(overs and rr * 5, 7, n), 0, 90)
    dot_pct = np.clip(rng.normal(0.38, 0.10, n), 0.10, 0.70)
    venue = np.clip(rng.normal(165, 18, n), 120, 220)
    strength = rng.uniform(0.8, 1.25, n)

    remaining = TOTAL_OVERS - overs
    expected_rr = (8.6 * strength - 2.5 * (dot_pct - 0.35) - 0.35 * wickets + 0.012 * (venue - 165))
    final = runs + remaining * max(4.0, expected_rr) * (1 - 0.035 * wickets) + rng.normal(0, 7, n)
    x = np.column_stack([overs, runs, wickets, rr, last5, dot_pct, venue, strength])
    return x, np.clip(final, runs, 260)


def train_and_report(seed=42):
    x, y = make_dataset()
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.2, random_state=seed)
    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=-1)
    model.fit(x_tr, y_tr)
    pred = model.predict(x_te)
    print(f"RMSE: {root_mean_squared_error(y_te, pred):.1f} runs   MAE: {mean_absolute_error(y_te, pred):.1f} runs   R2: {r2_score(y_te, pred):.3f}")
    return model


def scenario(model, overs, runs, wickets, last5, dot_pct, venue=170, strength=1.0):
    rr = runs / overs
    row = np.array([[overs, runs, wickets, rr, last5, dot_pct, venue, strength]])
    return float(model.predict(row)[0])


def main():
    parser = argparse.ArgumentParser(description="Cricket final score prediction")
    args = parser.parse_args()
    model = train_and_report()

    chase = scenario(model, overs=12, runs=118, wickets=4, last5=44, dot_pct=0.32)
    collapse = scenario(model, overs=12, runs=74, wickets=7, last5=21, dot_pct=0.55)
    print(f"118/4 after 12 overs, scoring 44 in last 5:  projected {chase:.0f}")
    print(f"74/7 after 12 overs, scoring 21 in last 5:   projected {collapse:.0f}")


if __name__ == "__main__":
    main()
