# Cricket Score Prediction

Projects the final innings total in a 20-over cricket match from the live match state.

## Highlights

- Inputs: overs bowled, current runs, wickets lost, run rate, last-5-over runs, dot-ball percentage, venue average and batting strength.
- Random forest regressor with RMSE, MAE and R2 in runs.
- Projects two match states (steady chase and batting collapse).

## Run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## How it works

`make_dataset()` creates 3,000 mid-innings states. The final score comes from runs already scored plus the remaining overs at an expected run rate adjusted for wickets, dot balls, venue and team strength, with noise. The forest learns the projection. `scenario()` lets you query any overs, runs and wickets.

To use real matches, replace the generator with ball-by-ball data (for example Cricsheet) and predict the score at each over to avoid data leaks.

## Structure

```
main.py     data generation, training, evaluation, prediction
requirements.txt
```

## License

MIT
