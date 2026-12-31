import unittest

import pandas as pd

from revenue import compare, prepare


def sample():
    ids = range(1, 21)
    movies = pd.DataFrame({
        "id": ids, "budget": [1000 * n for n in ids], "revenue": [3000 * n + 50 for n in ids],
        "runtime": 95, "release_date": "2026-04-03",
    })
    metadata = pd.DataFrame({"id": ids, "belongs_to_collection": [None, "Series"] * 10})
    return movies, metadata


class RevenueTests(unittest.TestCase):
    def test_rejects_missing_or_invalid_values(self):
        movies, metadata = sample()
        movies.loc[0, "runtime"] = 0
        movies.loc[1, "budget"] = -5
        movies.loc[2, "revenue"] = 0
        movies.loc[3, "release_date"] = "missing"
        movies.loc[4, "id"] = None
        self.assertEqual(prepare(movies, metadata)["id"].tolist(), list(range(6, 21)))

    def test_duplicate_ids_do_not_multiply_rows(self):
        movies, metadata = sample()
        metadata = pd.concat([metadata, metadata]).query("id > 1")
        data = prepare(pd.concat([movies, movies]), metadata)
        self.assertEqual(len(data), 19)
        self.assertTrue(data["id"].is_unique)

    def test_calendar_and_collection(self):
        movies, metadata = sample()
        movies.loc[1, "release_date"] = "2026-04-06"
        data = prepare(movies, metadata)
        self.assertEqual(data["weekend"].tolist()[:2], [1, 0])
        self.assertEqual(data["collection"].tolist()[:2], [0, 1])
        self.assertEqual(data["month"].iloc[0], 4)

    def test_linear_data(self):
        data = prepare(*sample())
        train, test, scores = compare(data)
        self.assertEqual((train, test), (16, 4))
        self.assertTrue((scores.abs() < 1e-6).all().all())

    def test_short_sample(self):
        with self.assertRaises(ValueError):
            compare(prepare(*sample()).head(2))


if __name__ == "__main__":
    unittest.main()
