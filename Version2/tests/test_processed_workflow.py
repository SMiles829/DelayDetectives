import sys
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import restart_flight_delay as w

class ProcessedTests(unittest.TestCase):
    def rows(self):
        rows=[]
        for month in range(1,13):
            date=pd.Timestamp(2025,month,1)+pd.offsets.MonthEnd(0)
            for label in (0,1):
                rows.append(dict(carrier="AA",origin=1,destination=2,month=month,
                    day_of_month=date.day,day_of_week=date.dayofweek+1,scheduled_departure=600,
                    scheduled_arrival=800,scheduled_duration=200,distance=1000,
                    departure_late=label,departure_delay=label*30,ARR_DEL15=label))
        return pd.DataFrame(rows)

    def test_exact_full_month_splits(self):
        data=self.rows(); splits=w.split_processed(data)
        self.assertEqual(set(splits["training"].month),set(range(1,9)))
        self.assertEqual(set(splits["validation"].month),{9,10})
        self.assertEqual(set(splits["test"].month),{11,12})
        self.assertEqual(len(splits["training"]),16)
        self.assertIn(31,splits["training"].query("month==8").day_of_month.values)
        self.assertIn(31,splits["validation"].query("month==10").day_of_month.values)
        self.assertEqual(sum(map(len,splits.values())),len(data))
        self.assertFalse(set(splits["training"].index)&set(splits["test"].index))

    def test_processed_validation(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/"data.csv"
            data=self.rows(); data.to_csv(path,index=False)
            self.assertEqual(len(w.load_processed(path)),24)
            data.loc[0,"departure_late"]=1; data.to_csv(path,index=False)
            with self.assertRaises(ValueError): w.load_processed(path)

    def test_no_target_or_history_in_predictors(self):
        for columns in w.MODEL_FEATURES.values():
            self.assertNotIn(w.TARGET,columns)
            self.assertFalse(any("rate" in c or "log_count" in c for c in columns))
        self.assertFalse(set(w.DEPARTURE)&set(w.MODEL_FEATURES["schedule_only"]))
        data=self.rows(); before=w.split_processed(data)["training"]
        data.loc[data.month>=9,w.TARGET]=1-data.loc[data.month>=9,w.TARGET]
        pd.testing.assert_frame_equal(before,w.split_processed(data)["training"])

if __name__ == "__main__": unittest.main()
