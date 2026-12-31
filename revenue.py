"""Compare two revenue models on exactly the same films."""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split


FEATURES = {
    "Budget only": ["budget"],
    "Six features": ["budget", "runtime", "month", "weekday", "weekend", "collection"],
}


def prepare(films, metadata):
    movies = films.copy()
    for column in ("id", "budget", "revenue", "runtime"):
        movies[column] = pd.to_numeric(movies[column], errors="coerce")
    movies = movies.replace([np.inf, -np.inf], np.nan)
    movies = movies.dropna(subset=["id"]).query("budget > 0 and revenue > 0")
    movies = movies.drop_duplicates("id")

    info = metadata[["id", "belongs_to_collection"]].copy()
    info["id"] = pd.to_numeric(info["id"], errors="coerce")
    info = info.dropna(subset=["id"]).drop_duplicates("id")
    info["collection"] = info["belongs_to_collection"].notna().astype(int)

    data = movies.merge(info[["id", "collection"]], on="id", validate="one_to_one")
    dates = pd.to_datetime(data["release_date"], errors="coerce")
    data = data.loc[(data["runtime"] > 0) & dates.notna()].copy()
    data["month"] = dates.dt.month
    data["weekday"] = dates.dt.dayofweek
    data["weekend"] = (data["weekday"] >= 4).astype(int)
    return data


def compare(data, seed=42):
    if len(data) < 10:
        raise ValueError("Need at least 10 matching films after cleaning.")
    train, test = train_test_split(data, test_size=0.2, random_state=seed)
    scores = {}
    for name, columns in FEATURES.items():
        model = LinearRegression().fit(train[columns], train["revenue"])
        estimate = model.predict(test[columns])
        scores[name] = {
            "MAE": mean_absolute_error(test["revenue"], estimate),
            "RMSE": np.sqrt(mean_squared_error(test["revenue"], estimate)),
        }
    return len(train), len(test), pd.DataFrame.from_dict(scores, orient="index")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("films", help="TMDB box office CSV")
    args.add_argument("metadata", help="Movies metadata CSV")
    args.add_argument("--seed", type=int, default=42)
    opts = args.parse_args()
    try:
        films = pd.read_csv(opts.films, usecols=["id", "budget", "revenue", "runtime", "release_date"])
        metadata = pd.read_csv(opts.metadata, usecols=["id", "belongs_to_collection"], low_memory=False)
        data = prepare(films, metadata)
        train, test, scores = compare(data, opts.seed)
    except (OSError, ValueError) as exc:
        args.error(str(exc))
    print(f"{len(films):,} input rows, {train:,} training films, {test:,} test films")
    print(scores.to_string(float_format=lambda n: f"${n:,.0f}"))


if __name__ == "__main__":
    main()
