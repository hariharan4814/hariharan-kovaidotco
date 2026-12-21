"""Run after analysis.py. Checks the exported predictions against the frozen source."""
import unittest
import numpy as np
import pandas as pd
import analysis as a


def read(name):
    return pd.read_csv(a.OUT / (name+".csv"), index_col=0, parse_dates=True)


class TestBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.total, cls.checks = a.read_source()
        cls.days = read("daily")
        cls.test = read("backtest")
        cls.future = read("forecast")

    def test_source(self):
        self.assertEqual(len(self.total), 34320)
        self.assertEqual(self.checks["side_sum_checked"],34305)
        self.assertEqual(self.checks["side_sum_mismatches"],0)
        self.assertEqual(self.checks["absent_labels"],0)
        self.assertEqual(self.total.isna().sum(),15)
        np.testing.assert_equal(self.days.recorded_sum.to_numpy(),
                                self.total.resample("D").sum().to_numpy())

    def test_calendar(self):
        d = self.days
        self.assertEqual(len(d),1430)
        self.assertEqual(d.used_total.count(),1423)
        self.assertEqual(d.spring_gap.sum(),4)
        self.assertEqual(d.fall_ambiguous.sum(),4)
        self.assertTrue((d.loc[d.spring_gap,"valid_hours"]==23).all())
        self.assertTrue((d.loc[d.fall_ambiguous,"valid_hours"]==24).all())
        self.assertTrue(d.loc[d.spring_gap | d.fall_ambiguous,"used_total"].notna().all())
        self.assertEqual(d.loc["2023-04-18","missing_hours"],11)
        self.assertTrue(pd.isna(d.loc["2023-04-18","used_total"]))
        self.assertEqual(list(d.index[d.suspect_zero]),list(pd.date_range("2026-11-13",periods=6)))
        self.assertEqual(int(read("hour_flags").zero_run_hours.max()),133)

    def test_forecast_and_baseline(self):
        self.assertEqual(list(self.future.index),list(pd.date_range("2026-12-01",periods=7)))
        for table in [self.test,self.future]:
            dates = table.index-pd.Timedelta(days=7)
            self.assertEqual(list(dates),list(pd.to_datetime(table.baseline_date)))
            np.testing.assert_equal(table.naive.to_numpy(),
                                    self.days.used_total.reindex(dates).to_numpy())
            self.assertTrue((table.forecast>=0).all())
            self.assertTrue((pd.to_datetime(table.origin)<table.index).all())
        self.assertEqual(self.future.forecast.sum(),15216)
        self.assertEqual(self.future.naive.sum(),10772)

    def test_expanding_folds(self):
        self.assertEqual(self.test.origin.nunique(),52)
        self.assertEqual(len(self.test),364)
        self.assertTrue(self.test.index.is_unique)
        for origin,fold in self.test.groupby("origin"):
            cutoff = pd.Timestamp(origin)
            self.assertEqual(cutoff.day_of_week,0)
            self.assertEqual(list(fold.horizon),list(range(1,8)))
            self.assertEqual(list(fold.index),list(pd.date_range(cutoff+pd.Timedelta(days=1),periods=7)))
            # Truncate before any cleaning, including the Monday inside the zero run.
            past = self.total[self.total.index < fold.index[0]]
            prefix, _ = a.daily_series(past)
            pd.testing.assert_frame_equal(prefix,self.days.loc[:cutoff],check_freq=False,
                                          check_dtype=False)
            replay = a.predict(prefix.used_total,fold.index)
            np.testing.assert_array_equal(fold.forecast.to_numpy(),replay)

    def test_labels_and_incomplete_history(self):
        raw = self.total.rename_axis("date").reset_index()
        self.assertTrue(a.window_frame(raw.iloc[::-1]).index.is_monotonic_increasing)
        for stamp in [a.HOURS[0], a.FIRST-pd.Timedelta(minutes=30)]:
            with self.assertRaisesRegex(ValueError,"Duplicate or off-hour"):
                a.window_frame(pd.concat([raw,pd.DataFrame({"date":[stamp]})]))
        for incomplete in [raw.iloc[1:],raw.iloc[:-1]]:
            with self.assertRaisesRegex(ValueError,"Required range unavailable"):
                a.window_frame(incomplete)
        missing = pd.Timestamp("2024-05-15 08:00")
        d, issues = a.daily_series(self.total.drop(missing))
        self.assertEqual(issues.loc[missing,"issue"],"absent label")
        self.assertTrue(pd.isna(d.loc[missing.normalize(),"used_total"]))
        with self.assertRaisesRegex(ValueError,"23:00"):
            a.daily_series(self.total.iloc[:-1])

    def test_zero_rule_does_not_revise_previous_day(self):
        x = self.total.iloc[:48].copy()
        x[:] = 1
        x.iloc[13:25] = 0  # 11 hours by midnight, 12 only on the next day
        first, _ = a.daily_series(x.iloc[:24])
        both, _ = a.daily_series(x)
        self.assertEqual(first.used_total.iloc[0],13)
        self.assertEqual(both.used_total.iloc[0],13)
        self.assertEqual(both.suspect_zero.tolist(),[False,True])

    def test_hourly_uses_only_regular_history(self):
        d = self.days
        y = d.used_total.mask(d.spring_gap | d.fall_ambiguous)
        start = pd.Timestamp("2026-11-03")  # Sunday baseline is the fall clock change
        fold = self.test.loc[start:start+pd.Timedelta(days=6),["forecast"]]
        past = self.total[self.total.index < start]
        prior = y[y.index < start]
        h = a.allocate_hours(past,prior,fold)
        self.assertTrue(h.loc["2026-11-08","naive"].isna().all())
        self.assertEqual(h.naive.count(),144)
        with self.assertRaisesRegex(ValueError,"before"):
            a.allocate_hours(self.total,prior,fold)
        with self.assertRaisesRegex(ValueError,"before"):
            a.predict(d.used_total,fold.index)
        with self.assertRaisesRegex(ValueError,"align"):
            a.allocate_hours(past.iloc[::-1],prior,fold)

    def test_metrics(self):
        b = self.test.dropna(subset=["naive","actual"])
        self.assertEqual(len(b),352)
        self.assertEqual(list(b.index),list(self.test.index[self.test.paired]))
        np.testing.assert_array_equal(b.actual.to_numpy(),self.days.loc[b.index,"used_total"].to_numpy())
        metrics = pd.read_csv(a.OUT/"metrics.csv",index_col=0).loc["paired"]
        for name in ["forecast","naive"]:
            errors = (b[name]-b.actual).abs()
            self.assertAlmostEqual(metrics[name+"_mae"],errors.mean(),places=5)
            self.assertAlmostEqual(metrics[name+"_rmse"],np.sqrt((errors**2).mean()),places=5)
            self.assertAlmostEqual(metrics[name+"_wape_pct"],100*errors.sum()/b.actual.sum(),places=5)

    def test_hourly_reconciliation(self):
        h = read("forecast_hourly")
        self.assertEqual(len(h),168)
        self.assertTrue((h>=0).all().all())
        np.testing.assert_array_equal(h.resample("D").sum(),self.future[["forecast","naive"]])
        np.testing.assert_array_equal(h.naive.to_numpy(),
                                      self.total.reindex(h.index-pd.Timedelta(days=7)).to_numpy())
        hb = read("backtest_hourly")
        self.assertEqual(hb.paired.sum(),8352)
        np.testing.assert_array_equal(hb.forecast.resample("D").sum(), self.test.forecast)


if __name__=="__main__":
    unittest.main()
