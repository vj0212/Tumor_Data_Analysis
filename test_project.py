import unittest
from unittest.mock import patch

import numpy as np

from data_source import TARGET, FEATURES, read_csv, split_data
from Data_PreProcessing import transformer


class DatasetTest(unittest.TestCase):
    def test_group_separation_and_features(self):
        frame = read_csv()
        x, y, ids, train, test = split_data(frame)
        self.assertEqual(len(frame), 5010)
        self.assertEqual(ids.nunique(), 5000)
        self.assertEqual(int(y.sum()), 1412)
        self.assertTrue(set(ids.iloc[train]).isdisjoint(ids.iloc[test]))
        self.assertEqual(len(train) + len(test), len(frame))
        self.assertNotIn(TARGET, FEATURES)
        self.assertNotIn("patient_id", FEATURES)
        prep = transformer().fit(x.iloc[train])
        self.assertTrue(np.isfinite(prep.transform(x.iloc[test])).all())

    def test_bad_label(self):
        frame = read_csv()
        frame.loc[0, TARGET] = "unknown"
        with self.assertRaises(ValueError):
            split_data(frame)

    def test_mysql_requires_external_credentials(self):
        from data_source import database
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "MYSQL_PASSWORD"):
                database()

    def test_default_import_stays_local(self):
        import Automation
        with patch("sys.argv", ["Automation.py"]), patch("Automation.database") as db:
            Automation.main()
            db.assert_not_called()


if __name__ == "__main__":
    unittest.main()
