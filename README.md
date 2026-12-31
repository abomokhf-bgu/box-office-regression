# Predicting box office revenue

How much can you tell about a film's revenue from its budget alone? I compared a simple linear regression with one that also uses runtime, release month, day of the week, weekend release and membership in a film collection.

The answer depends on how you measure error. On the same 702 test films, the six-feature model cut root mean squared error by 3.5%. Its average absolute miss went up by about $550,000.

| Model | Mean absolute error | Root mean squared error |
| --- | ---: | ---: |
| Budget only | $81.35 million | $146.94 million |
| Six features | $81.90 million | $141.78 million |

Squaring the errors gives the largest misses more weight. If those misses are especially costly, the second model is worth a closer look. For average absolute error, the budget-only model did slightly better.

## Data and limits

These figures come from my original data engineering notebook. This version puts the comparison in a command-line script. It starts with 9,999 film records. Removing duplicate IDs and entries without positive budgets and revenues left 4,604. Joining the collection data and checking runtimes and release dates left 3,506 films. Both models used the same 2,804 training films.

I used a random split. That tests how the models compare on this sample, but it doesn't tell us how they'd do on next year's releases. Films with missing budgets are also absent from the comparison.

## Run it

Use Python 3.11 or 3.12. Download and unzip these files from Kaggle.

- [TMDB Box Office Dataset](https://www.kaggle.com/datasets/ashenp/tmdb-box-office-dataset-for-prediction) includes `dataset_1_collected_data.csv`.
- [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) includes `movies_metadata.csv`.

```sh
python -m pip install -r requirements.txt
python revenue.py dataset_1_collected_data.csv movies_metadata.csv
```

The default split uses seed 42. Add `--seed 7` to try a different split. If either source changes, the number of matching films and the scores can change too.

Run `python -m unittest -v` without the downloads to check the cleaning, join, feature calculations and regression on synthetic data.
