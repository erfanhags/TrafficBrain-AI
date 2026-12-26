"""One step ahead forecasts using only observations before the target."""
import argparse
import json

import numpy as np
from sklearn.linear_model import Ridge


def forecast(events, duration, interval=10):
    n = int(duration // interval)
    counts = np.zeros(n, dtype=int)
    for event in events:
        index = int(event["timestamp_seconds"] // interval)
        if 0 <= index < n:
            counts[index] += 1
    result = {"seconds": interval, "counts": counts.tolist(), "next": None}
    if n < 12:
        return result
    windows = np.lib.stride_tricks.sliding_window_view(counts, 4)
    x, y = windows[:, :3], windows[:, 3]
    split = int(len(y) * .75)
    model = Ridge(alpha=2).fit(x[:split], y[:split])
    pred = model.predict(x[split:]).clip(0)
    result.update(ridge_mae=float(np.abs(pred-y[split:]).mean()),
                  persistence_mae=float(np.abs(x[split:, -1]-y[split:]).mean()),
                  test_windows=len(pred))
    estimate = model.fit(x, y).predict(counts[-3:].reshape(1, -1))[0]
    result["next"] = round(max(0., float(estimate)), 2)
    return result


def benchmark(path):
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingRegressor

    raw = pd.read_csv(path, parse_dates=["date_time"])
    series = raw.groupby("date_time").traffic_volume.mean().asfreq("h")
    data = pd.DataFrame({"target": series, "hour": series.index.hour,
                         "weekday": series.index.dayofweek})
    for lag in (1, 2, 24, 168):
        data[str(lag)] = series.shift(lag)
    data = data.dropna()
    split = int(len(data)*.8)
    x = data.drop(columns=["target"])
    y = data.target
    predictions = {"Persistence": x["1"].iloc[split:], "Weekly": x["168"].iloc[split:]}
    for name, model in [("Ridge", Ridge()), ("Gradient boosting",
                         HistGradientBoostingRegressor(random_state=7, early_stopping=False))]:
        model.fit(x.iloc[:split], y.iloc[:split])
        predictions[name] = model.predict(x.iloc[split:]).clip(0)
    scores = {}
    for name, pred in predictions.items():
        errors = np.asarray(pred)-y.iloc[split:].to_numpy()
        scores[name] = dict(mae=round(float(abs(errors).mean()), 2),
                            rmse=round(float(np.sqrt((errors**2).mean())), 2))
    return dict(train=split, test=len(data)-split, first_test=str(x.index[split]),
                last_test=str(x.index[-1]), scores=scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    print(json.dumps(benchmark(parser.parse_args().csv), indent=2))
