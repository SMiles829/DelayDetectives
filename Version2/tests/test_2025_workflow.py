import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

spec = importlib.util.spec_from_file_location("flight2025", Path(__file__).resolve().parents[1] / "flight_utils.py")
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)

class WorkflowTests(unittest.TestCase):
    def sample(self):
        return pd.DataFrame({"FL_DATE": ["2025-01-01"] * 5,
            "OP_UNIQUE_CARRIER": ["AA"] * 5, "ORIGIN_AIRPORT_ID": [1] * 5,
            "DEST_AIRPORT_ID": [2] * 5, "CRS_DEP_TIME": [2300] * 5,
            "CRS_ARR_TIME": [100] * 5, "CRS_ELAPSED_TIME": [120] * 5,
            "DISTANCE": [700] * 5, "CANCELLED": [0,1,0,0,0], "DIVERTED": [0,0,1,0,0],
            "ARR_DEL15": [0,1,1,1,1], "ARR_DELAY": [-5,30,30,30,30],
            "DEP_TIME": [2250,2330,2330,30,np.nan], "DEP_DELAY": [-10,30,30,1530,30],
            "DEP_DEL15": [0,1,1,1,1]})

    def load(self, data):
        with TemporaryDirectory() as folder:
            p=Path(folder)/"sample.csv"
            data.to_csv(p,index=False)
            return w.load_month(p,2025,1)

    def test_dates_exclusions_and_multiday_departure(self):
        rows,audit=self.load(self.sample())
        self.assertEqual(len(rows),2)
        self.assertEqual(rows.day_of_week.tolist(),[3,3])
        self.assertEqual(rows.month.tolist(),[1,1])
        self.assertEqual(rows.departure_delay.tolist(),[-10,1530])
        self.assertEqual(audit["cancelled_rows"],1)
        self.assertEqual(audit["diverted_rows"],1)
        self.assertNotIn("ARR_DELAY",rows)

    def test_missing_diversion_and_bad_labels_fail(self):
        with self.assertRaises(ValueError): self.load(self.sample().drop(columns="DIVERTED"))
        data=self.sample(); data.loc[0,"ARR_DEL15"]=1
        with self.assertRaises(ValueError): self.load(data)
        data=self.sample(); data.loc[0,"FL_DATE"]="2024-01-01"
        with self.assertRaises(ValueError): self.load(data)

    def test_predictors_do_not_use_arrival_outcomes(self):
        rows,_=self.load(self.sample())
        changed=self.sample(); changed["ARR_DELAY"]=[30]*5; changed["ARR_DEL15"]=[1]*5
        other,_=self.load(changed)
        for columns in (w.SCHEDULE, w.SCHEDULE + w.DEPARTURE):
            self.assertFalse(set(columns) & {"ARR_DEL15","ARR_DELAY","CANCELLED","DIVERTED"})
        pd.testing.assert_frame_equal(rows.drop(columns=w.TARGET),other.drop(columns=w.TARGET))
        self.assertFalse(set(w.DEPARTURE) & set(w.SCHEDULE))

    def test_real_classifiers_and_thresholds(self):
        rows,_=self.load(self.sample())
        x=pd.concat([rows]*120,ignore_index=True)
        y=x[w.TARGET]
        columns=w.SCHEDULE+w.DEPARTURE
        with threadpool_limits(limits=1):
            for logistic in (False,True):
                model=w.build_model(logistic=logistic).fit(x[columns],y)
                scores=w.predict(model,x,columns)
                self.assertTrue(np.isfinite(scores).all())
                threshold=w.select_threshold(y,scores)
                result=w.row_metrics(y.to_numpy(),scores,threshold)
                self.assertEqual(sum(result[k] for k in ("true_positives","false_positives","false_negatives","true_negatives")),len(x))

if __name__ == "__main__": unittest.main()
