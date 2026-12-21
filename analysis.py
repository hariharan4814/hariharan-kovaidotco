"""Rebuild the Fremont Bridge analysis offline. All date labels are Seattle local."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
CSV = ROOT / "data" / "fremont.csv"
SHA256 = "204e7e475ba8b10cf842387075b433bea6305dbfec922d47511e38f4bcd78633"
START, FIRST = pd.Timestamp("2023-01-01"), pd.Timestamp("2026-12-01")
HOURS = pd.date_range(START, FIRST, freq="h", inclusive="left")
ORIGINS = pd.date_range(end=FIRST - pd.Timedelta(days=7), periods=52, freq="7D")


def window_frame(raw):
    """Check the entire half-open interval before regularising local labels."""
    if raw.date.isna().any():
        raise ValueError("Unparseable timestamp")
    frame = raw.loc[(raw.date >= START) & (raw.date < FIRST)].set_index("date").sort_index()
    if frame.index.has_duplicates or not frame.index.isin(HOURS).all():
        raise ValueError("Duplicate or off-hour labels require review before aggregation.")
    if frame.empty or frame.index.min() != HOURS[0] or frame.index.max() != HOURS[-1]:
        raise ValueError(f"Required range unavailable. Found {frame.index.min()} to "
                         f"{frame.index.max()}. No forecast generated.")
    return frame


def read_source():
    raw = pd.read_csv(CSV)
    raw["date"] = pd.to_datetime(raw.date, errors="raise", format="ISO8601")
    frame = window_frame(raw).rename(columns={"fremont_bridge": "total"})
    if hashlib.sha256(CSV.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Snapshot changed. Review the audit and report text before rebuilding.")
    if ((frame < 0) | (frame % 1 != 0) & frame.notna()).any().any():
        raise ValueError("Unexpected negative or fractional count")
    sides = frame.fremont_bridge_nb + frame.fremont_bridge_sb
    checks = {
        "source_rows": len(raw), "window_rows": len(frame),
        "first_label": str(frame.index.min()), "last_label": str(frame.index.max()),
        "absent_labels": len(HOURS.difference(frame.index)),
        "duplicates": int(frame.index.duplicated().sum()),
        "nulls": frame.isna().sum().to_dict(),
        "side_sum_checked": int((sides - frame.total).count()),
        "side_sum_mismatches": int((sides - frame.total).dropna().ne(0).sum()),
    }
    return frame.total, checks


def daily_series(total):
    """Aggregate a history ending at any completed Seattle day, including a fold cutoff."""
    if total.empty or total.index.has_duplicates or not total.index.isin(HOURS).all():
        raise ValueError("Expected unique, in-scope hourly clock labels")
    end = total.index.max() + pd.Timedelta(hours=1)
    if end != end.normalize() or total.index.min() != START:
        raise ValueError("History must start at the study boundary and end at 23:00")
    hours = pd.date_range(START, end, freq="h", inclusive="left")
    absent = hours.difference(total.index)
    total = total.reindex(hours)
    # Compare physical hours to published wall-clock labels. Keep fall 01:00 once.
    local = pd.date_range(START, end, freq="h", inclusive="left",
                          tz="America/Los_Angeles").tz_localize(None)
    spring = hours.difference(local)
    fall = local[local.duplicated()]
    if total.reindex(spring).notna().any():
        raise ValueError("Unexpected spring clock-gap observations")
    audit = pd.DataFrame(index=total.resample("D").size().index)
    audit.index.name = "date"
    audit["recorded_sum"] = total.resample("D").sum(min_count=1)
    audit["valid_hours"] = total.resample("D").count()
    audit["spring_gap"] = audit.index.isin(spring.normalize())
    audit["fall_ambiguous"] = audit.index.isin(fall.normalize())
    audit["missing_hours"] = 24 - audit.spring_gap.astype(int) - audit.valid_hours
    # A trailing run is known by day-end, even when the run continues tomorrow.
    zero = total.eq(0)
    runs = zero.groupby((~zero).cumsum()).cumsum()
    audit["suspect_zero"] = runs.resample("D").max().ge(12)
    audit["including_zeros"] = audit.recorded_sum.where(audit.missing_hours.eq(0))
    audit["used_total"] = audit.including_zeros.mask(audit.suspect_zero)
    events = pd.DataFrame({"total": total, "zero_run_hours": runs})
    events["issue"] = np.select(
        [hours.isin(spring), hours.isin(absent), total.isna(), hours.isin(fall),
         zero & hours.normalize().isin(audit.index[audit.suspect_zero])],
        ["spring gap", "absent label", "missing reading", "single fall label", "suspect zero"], default="")
    return audit, events[events.issue.ne("")].rename_axis("hour")


def design(dates):
    # Seven independent weekday levels, two smooth annual waves by day type.
    dow = dates.day_of_week.to_numpy()
    angle = 2 * np.pi * (dates - START).days.to_numpy() / 365.2425
    waves = np.column_stack([func(k * angle) for k in (1, 2) for func in (np.sin, np.cos)])
    return np.column_stack([np.eye(7)[dow], waves, waves * (dow >= 5)[:, None]])


def predict(history, dates):
    """One fit per Monday close. No target-week observations enter these estimates."""
    if history.empty or history.index.max() >= dates.min():
        raise ValueError("Training history must end before the target week")
    y = history.dropna()
    x, log_y = design(y.index), np.log1p(y.to_numpy())
    # Recent data matter more. Huber weighting limits isolated shocks on the log scale.
    base = 0.5 ** ((dates[0] - y.index).days.to_numpy() / 180)
    weight = base
    for _ in range(5):
        root = np.sqrt(weight)
        beta = np.linalg.lstsq(x * root[:, None], log_y * root, rcond=None)[0]
        residual = log_y - x @ beta
        weight = base * np.minimum(1, 0.30 / np.maximum(abs(residual), 1e-9))
    # A recent median offsets sustained shifts without copying last week's outliers.
    offset = np.median(residual[y.index >= dates[0] - pd.Timedelta(days=42)])
    return np.rint(np.maximum(0, np.expm1(design(dates) @ beta + offset))).astype(int)


def week(history, first):
    dates = pd.date_range(first, periods=7)
    prior = dates - pd.Timedelta(days=7)
    return pd.DataFrame({"origin": first - pd.Timedelta(days=1),
                         "horizon": range(1, 8), "day": dates.day_name(),
                         "forecast": predict(history, dates), "baseline_date": prior,
                         "naive": history.reindex(prior).to_numpy()}, index=dates).rename_axis("date")


def backtest(y):
    folds = [week(y.loc[y.index < start], start) for start in ORIGINS]
    tests = pd.concat(folds)
    tests["actual"] = y.reindex(tests.index)
    tests["paired"] = tests.actual.notna() & tests.naive.notna()
    for col in ("forecast", "naive"):
        tests[col + "_ae"] = (tests[col] - tests.actual).abs()
    return tests


def scores(tests, sample):
    paired = tests.loc[tests.paired]
    row = {"sample": sample, "days": len(paired)}
    for col in ("forecast", "naive"):
        ae = paired[col + "_ae"]
        row[col + "_mae"] = ae.mean()
        row[col + "_rmse"] = np.sqrt((ae ** 2).mean())
        row[col + "_wape_pct"] = 100 * ae.sum() / paired.actual.sum()
    row["mae_reduction_pct"] = 100 * (1 - row["forecast_mae"] / row["naive_mae"])
    row["model_wins"] = int((paired.forecast_ae < paired.naive_ae).sum())
    return row


def profiles(total, y):
    good = total.loc[total.index.normalize().isin(y.dropna().index)].dropna()
    key = np.where(good.index.day_of_week < 5, "weekday", "weekend")
    hourly = good.groupby([good.index.hour, key]).mean().unstack().rename_axis("hour")
    monthly = y.groupby(y.index.strftime("%Y-%m")).agg(["count", "mean", "sum"]).rename_axis("month")
    return hourly, monthly


def allocate_hours(total, y, future):
    """Optional hourly allocation. Preserve each daily forecast using largest remainders."""
    if total.index.max() >= future.index.min() or y.index.max() >= future.index.min():
        raise ValueError("Hourly history must end before the target week")
    hours = pd.date_range(y.index[0], periods=len(y)*24, freq="h")
    if not hours[::24].equals(y.index) or not hours.equals(total.index):
        raise ValueError("Hourly labels must align with the daily calendar")
    matrix = total.to_numpy().reshape(-1, 24)
    shares = pd.DataFrame(matrix, index=y.index).div(y.where(y > 0), axis=0).dropna()
    valid_hours = total.where(total.index.normalize().isin(y.dropna().index))
    results = []
    for date, row in future.iterrows():
        recent = shares[shares.index.day_of_week == date.day_of_week].tail(8)
        if len(recent) != 8:
            raise ValueError("Need eight valid matching weekdays for hourly allocation")
        fractions = recent.mean().to_numpy()
        expected = row.forecast * fractions / fractions.sum()
        counts = np.floor(expected).astype(int)
        order = np.argsort(-(expected - counts), kind="stable")
        counts[order[:int(row.forecast - counts.sum())]] += 1
        hours = pd.date_range(date, periods=24, freq="h")
        results.append(pd.DataFrame({"forecast": counts, "naive": valid_hours.reindex(
            hours - pd.Timedelta(days=7)).to_numpy()}, index=hours))
    return pd.concat(results).rename_axis("hour")


def hourly_backtest(total, y, tests):
    observed = total.where(total.index.normalize().isin(y.dropna().index))
    weeks = []
    for _, fold in tests.groupby("origin"):
        start = fold.index[0]
        result = allocate_hours(total[total.index < start], y[y.index < start], fold[["forecast"]])
        result["actual"] = observed.reindex(result.index)
        result["paired"] = result.actual.notna() & result.naive.notna()
        for col in ("forecast", "naive"):
            result[col + "_ae"] = (result[col] - result.actual).abs()
        weeks.append(result)
    return pd.concat(weeks)


def main():
    total, checks = read_source()
    audit, issues = daily_series(total)
    total = total.reindex(HOURS)
    y = audit.used_total
    tests = backtest(y)
    raw_tests = backtest(audit.including_zeros)
    future = week(y, FIRST)
    future["retain_zeros_forecast"] = predict(audit.including_zeros, future.index)
    hourly, monthly = profiles(total, y)
    regular_days = y.mask(audit.spring_gap | audit.fall_ambiguous)
    hourly_forecast = allocate_hours(total, regular_days, future)
    hourly_tests = hourly_backtest(total, regular_days, tests)
    winter = tests.loc[tests.index.month.isin([11, 12, 1, 2])]
    # Separate the effect of fitting with zeros from the effect of changing targets.
    common = raw_tests.loc[tests.paired]
    before = tests.loc[tests.index < "2026-11-10"]
    metrics = pd.DataFrame([scores(tests, "paired"), scores(winter, "Nov-Feb"),
                            scores(raw_tests, "retain suspect zeros"),
                            scores(common, "retain zeros on main dates"),
                            scores(before, "first 49 weeks")] +
                           [scores(tests[tests.horizon == h], f"day {h}") for h in range(1, 8)])
    zero = total.eq(0)
    longest = zero.groupby((~zero).cumsum()).sum().nlargest(2)
    checks.update(usable_days=int(y.count()), calendar_days=len(y),
                  spring_gaps=int(audit.spring_gap.sum()), fall_single_labels=int(audit.fall_ambiguous.sum()),
                  missing_readings=int(audit.missing_hours.sum()),
                  longest_zero_runs=longest.astype(int).tolist(),
                  excluded_days=audit.index[y.isna()].strftime("%Y-%m-%d").tolist(),
                  observed_model_mae=tests.forecast_ae.mean(), observed_targets=int(tests.actual.count()))
    OUT.mkdir(exist_ok=True)
    (OUT / "audit.json").write_text(json.dumps(checks, indent=2), encoding="utf8")
    for name, obj in {"daily": audit, "hour_flags": issues, "monthly": monthly,
                      "hourly_profile": hourly, "backtest": tests, "backtest_retain_zeros": raw_tests,
                      "forecast": future, "forecast_hourly": hourly_forecast,
                      "backtest_hourly": hourly_tests}.items():
        fmt = "%.6f" if name in ("monthly", "hourly_profile") else "%.0f"
        obj.to_csv(OUT / f"{name}.csv", float_format=fmt)
    hourly_scores = scores(hourly_tests, "paired regular hours")
    hourly_scores["hours"] = hourly_scores.pop("days")
    pd.DataFrame([hourly_scores]).to_csv(OUT / "metrics_hourly.csv", index=False, float_format="%.6f")
    metrics.to_csv(OUT / "metrics.csv", index=False, float_format="%.6f")
    print(checks)
    print(metrics.round(2).to_string(index=False))
    print(future.to_string())
    print(future[["forecast", "naive", "retain_zeros_forecast"]].sum())


if __name__ == "__main__":
    main()
