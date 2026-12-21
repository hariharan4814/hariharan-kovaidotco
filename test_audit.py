"""Independent reference checks. Read the source directly, without importing analysis.py."""
import csv
from datetime import datetime, timedelta, timezone
from itertools import groupby
import json
from math import cos, sin, pi, sqrt, floor
from pathlib import Path
import re
from statistics import mean, median
import unittest
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
START, END = datetime(2023, 1, 1), datetime(2026, 12, 1)
DAY, HOUR = timedelta(days=1), timedelta(hours=1)
WEEK = DAY * 7


def rows(name):
    with (OUT / (name + ".csv")).open(encoding="utf8", newline="") as src:
        return list(csv.DictReader(src))


def number(value):
    return int(value) if value != "" else None


def features(day):
    # Use explicit indicators and separate weekday/weekend bases, an equivalent
    # parameterisation to the shared annual terms plus weekend interactions.
    phase = 2*pi*(day-START).days / 365.2425
    season = [cos(phase), sin(phase), cos(2*phase), sin(2*phase)]
    return [int(day.weekday() == i) for i in range(7)] + (
        season + [0]*4 if day.weekday() < 5 else [0]*4 + season)


def reference_fit(history, first):
    """Solve weighted normal equations independently of the production least squares."""
    dates = [d for d in history if d < first and history[d] is not None]
    X = np.array([features(d) for d in dates])
    y = np.log1p([history[d] for d in dates])
    age = np.array([(first-d).days for d in dates])
    decay = np.exp(-np.log(2) * age / 180)
    weights = decay
    for _ in range(5):
        left = X.T * weights
        beta = np.linalg.solve(left @ X, left @ y)
        residual = y - X @ beta
        weights = decay / np.maximum(1, np.abs(residual) / .30)
    offset = median(residual[age <= 42])
    return [max(0, round(np.expm1(features(first+i*DAY) @ beta + offset))) for i in range(7)]


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = {}
        with (ROOT/"data/fremont.csv").open(encoding="utf8", newline="") as src:
            for row in csv.DictReader(src):
                stamp = datetime.fromisoformat(row["date"])
                if START <= stamp < END:
                    value = number(row["fremont_bridge"])
                    west, east = (number(row[k]) for k in ("fremont_bridge_nb","fremont_bridge_sb"))
                    if stamp in cls.raw or (value is None and (west, east) != (None, None)):
                        raise AssertionError(f"Duplicate or inconsistent reading at {stamp}")
                    if value is not None and (value != west + east or min(value, west, east) < 0):
                        raise AssertionError(f"Invalid sidewalk sum at {stamp}")
                    cls.raw[stamp] = value
        cls.days = [START + DAY*i for i in range((END-START).days)]
        cls.clean, cls.keep, cls.regular = {}, {}, {}
        zone = ZoneInfo("America/Los_Angeles")
        for day in cls.days:
            elapsed = ((day+DAY).replace(tzinfo=zone).astimezone(timezone.utc) -
                       day.replace(tzinfo=zone).astimezone(timezone.utc)) / HOUR
            counts = [cls.raw[day+i*HOUR] for i in range(24)]
            valid = [x for x in counts if x is not None]
            complete = len(valid) == min(elapsed,24)
            cls.keep[day] = sum(valid) if complete else None
            # Independently use the six documented dates, verified by the run test.
            suspect = datetime(2026,11,13) <= day <= datetime(2026,11,18)
            cls.clean[day] = None if suspect else cls.keep[day]
            if elapsed == 24 and cls.clean[day] is not None:
                cls.regular[day] = counts

    def test_raw_calendar_and_daily_counts(self):
        self.assertEqual(sorted(self.raw), [START+i*HOUR for i in range(34320)])
        spring = [datetime(y,3,d,2) for y,d in enumerate([12,10,9,8],2023)]
        april = [datetime(2023,4,18,h) for h in range(11)]
        self.assertEqual({d for d,v in self.raw.items() if v is None},set(spring+april))
        zeros = [list(block) for zero,block in groupby(sorted(self.raw),key=lambda d:self.raw[d]==0) if zero]
        longest = sorted(zeros,key=len,reverse=True)
        self.assertEqual([len(x) for x in longest[:2]],[133,5])
        self.assertEqual(longest[0],[datetime(2026,11,13)+i*HOUR for i in range(133)])
        flags = {datetime.fromisoformat(r["hour"]):r["issue"] for r in rows("hour_flags")}
        expected = {d:"spring gap" for d in spring}
        expected.update({d:"missing reading" for d in april})
        expected.update({datetime(y,11,d,1):"single fall label" for y,d in enumerate([5,3,2,1],2023)})
        expected.update({d:"suspect zero" for d in longest[0]})
        self.assertEqual(flags,expected)
        for column, values in [("used_total",self.clean),("including_zeros",self.keep)]:
            self.assertEqual({datetime.fromisoformat(r["date"]):number(r[column])
                              for r in rows("daily")},values)

    def test_insights(self):
        good = {d:n for d,n in self.clean.items() if n is not None}
        wd, we = [[v for d,v in good.items() if (d.weekday()<5)==kind] for kind in (True,False)]
        self.assertEqual((len(wd),len(we),round(mean(wd)),round(mean(we))),(1016,407,3160,2052))
        self.assertEqual(round(100*(mean(wd)/mean(we)-1)),54)
        profiles = rows("hourly_profile")
        for key in ["weekday","weekend"]:
            for hour in range(24):
                vals = [self.raw[d+hour*HOUR] for d in good if (d.weekday()<5)==(key=="weekday")]
                self.assertAlmostEqual(mean(v for v in vals if v is not None),float(profiles[hour][key]),places=5)
        self.assertEqual(max(range(24),key=lambda h:float(profiles[h]["weekday"])-float(profiles[h]["weekend"])),8)
        self.assertEqual([round(mean(n for d,n in good.items() if d.year<=2025 and d.month in months))
                          for months in [(6,7,8),(12,1,2)]],[3645,1535])
        annual = [[v for d,v in good.items() if d.year==y and d.month<=10] for y in (2025,2026)]
        self.assertEqual([len(x) for x in annual],[304,304])
        a,b = map(mean,annual)
        self.assertEqual((round(a),round(b),round((b/a-1)*100,1)),(3035,3687,21.5))
        for r in rows("monthly"):
            vals = [n for d,n in good.items() if d.strftime("%Y-%m")==r["month"]]
            self.assertEqual((len(vals),sum(vals)),(int(r["count"]),float(r["sum"])))
            self.assertAlmostEqual(mean(vals),float(r["mean"]),places=5)

    def check_error(self, row, actual, prior):
        self.assertEqual(number(row["actual"]),actual)
        self.assertEqual(number(row["naive"]),prior)
        self.assertEqual(row["paired"]=="True",None not in (actual,prior))
        for k in ["forecast","naive"]:
            pred = number(row[k])
            error = None if None in (pred,actual) else abs(pred-actual)
            self.assertEqual(number(row[k+"_ae"]),error)

    def test_all_origins_and_allocations(self):
        daily, raw = rows("backtest"), rows("backtest_retain_zeros")
        hourly, future = rows("backtest_hourly"), rows("forecast")
        self.assertEqual([len(x) for x in (daily,raw,hourly,future)],[364,364,8736,7])
        daily += future
        hourly += rows("forecast_hourly")
        self.assertEqual(len(hourly),8904)
        for week in range(53):
            first = END-(52-week)*WEEK
            fit, alt = (reference_fit(series,first) for series in (self.clean,self.keep))
            for i in range(7):
                d = first+i*DAY
                n = week*7+i
                r = daily[n]
                self.assertEqual((r["date"],r["origin"],r["baseline_date"],int(r["horizon"])),
                                 (str(d.date()),str((first-DAY).date()),str((d-WEEK).date()),i+1))
                self.assertEqual(int(r["forecast"]),fit[i])
                if d < END:
                    self.assertEqual(int(raw[n]["forecast"]),alt[i])
                    self.assertEqual(raw[n]["date"],r["date"])
                    self.check_error(r,self.clean[d],self.clean[d-WEEK])
                    self.check_error(raw[n],self.keep[d],self.keep[d-WEEK])
                else:
                    self.assertEqual(int(r["retain_zeros_forecast"]),alt[i])
                    self.assertEqual(int(r["naive"]),self.clean[d-WEEK])
                # Walk back in calendar weeks from the target, skipping invalid days.
                past = [t for t in self.regular if t < first and t.weekday()==d.weekday()][-8:]
                shares = [mean(self.regular[t][h]/self.clean[t] for t in past) for h in range(24)]
                expected = [share*fit[i] for share in shares]
                allot = list(map(floor,expected))
                order = sorted(range(24),key=lambda h:allot[h]-expected[h])
                for h in order[:fit[i]-sum(allot)]:
                    allot[h] += 1
                for h in range(24):
                    item = hourly[24*n+h]
                    self.assertEqual(datetime.fromisoformat(item["hour"]),d+h*HOUR)
                    self.assertEqual(int(item["forecast"]),allot[h])
                    baseline = self.regular[d-WEEK][h] if d-WEEK in self.regular else None
                    if d < END:
                        self.check_error(item,self.regular[d][h] if d in self.regular else None,baseline)
                    else:
                        self.assertEqual(int(item["naive"]),baseline)

    def test_every_score(self):
        main = [r for r in rows("backtest") if r["paired"]=="True"]
        all_dates = rows("backtest_retain_zeros")
        dates = {r["date"] for r in main}
        samples = {"paired":main, "retain suspect zeros":all_dates,
                   "Nov-Feb":[r for r in main if r["date"][5:7] in ("11","12","01","02")],
                   "first 49 weeks":main[:343],
                   "retain zeros on main dates":[r for r in all_dates if r["date"] in dates],
                   "paired regular hours":[r for r in rows("backtest_hourly") if r["paired"]=="True"]}
        samples.update({f"day {i}":[r for r in main if int(r["horizon"])==i] for i in range(1,8)})
        metrics = rows("metrics")+rows("metrics_hourly")
        self.assertEqual({m["sample"] for m in metrics},set(samples))
        for m in metrics:
            group = samples[m["sample"]]
            self.assertEqual(int(m.get("days") or m["hours"]),len(group))
            total = sum(int(r["actual"]) for r in group)
            sums = []
            for model in ("forecast","naive"):
                errors = [abs(int(r[model])-int(r["actual"])) for r in group]
                sums.append(sum(errors))
                for key,value in [("mae",mean(errors)),("rmse",sqrt(mean(x*x for x in errors))),
                                  ("wape_pct",100*sum(errors)/total)]:
                    self.assertAlmostEqual(float(m[model+"_"+key]),value,places=5)
            self.assertAlmostEqual(float(m["mae_reduction_pct"]),100*(1-sums[0]/sums[1]),places=5)
            self.assertEqual(int(m["model_wins"]),sum(int(r["forecast_ae"])<int(r["naive_ae"]) for r in group))
        valid = [int(r["forecast_ae"]) for r in rows("backtest") if r["actual"]]
        self.assertAlmostEqual(mean(valid),json.loads((OUT/"audit.json").read_text())["observed_model_mae"])

    def test_demo_and_local_links(self):
        html = (ROOT/"demo.html").read_text(encoding="utf8")
        bars = re.findall(r'class="bar" [^>]*><span>([0-9,]+)</span>',html)
        expected = [f"{int(r[k]):,}" for mode in ("forecast","retain_zeros_forecast")
                    for r in rows("forecast") for k in (mode,"naive")]
        self.assertEqual(bars,expected)
        for text in ["15,216","14,292","10,772","21.3%","22.5%","614 versus 780","638 versus 823"]:
            self.assertIn(text,html)
        links = re.findall('href="([^"]+)"',html)
        for doc in ROOT.glob("*.md"):
            links.extend(re.findall(r'\]\(([^)]+)\)',doc.read_text(encoding="utf8")))
        for link in links:
            if not link.startswith("https://"):
                self.assertTrue((ROOT/link).is_file(),link)
