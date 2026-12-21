# Fremont Bridge | Seattle crossing forecast

**1–7 December 2026** · 15,216 projected crossings · 10,772 if we repeat last week

The strongest reason to look beyond last week is Thursday. The counter recorded **765** crossings on 26 November, after **3,766** on 19 November. Copying the 26th carries that low count into 3 December. The model puts Thursday at **2,583**. The data cannot tell us which estimate was closer because the snapshot ends on 30 November.

## Open the project

- Open [demo.html](demo.html) from the local folder in a recent browser. GitHub's file viewer displays source. Keep the output folder beside the demo so its links work.
- [Task 1 · One-page insights report](output/pdf/01_insights.pdf) explains usage patterns, gaps and clock changes.
- [Task 2 · Two-page technical report](output/pdf/02_forecast.pdf) gives daily estimates, the method, validation and the hourly extension.
- [Daily forecast](output/forecast.csv) and [optional hourly forecast](output/forecast_hourly.csv) include last week's values.
- [Interview walkthrough](WALKTHROUGH.md) gives a short explanation and answers to likely questions.

## Reproduce offline

Use Python 3.12 and an environment with the packages in [requirements.txt](requirements.txt). The pinned NumPy version needs at least Python 3.12. For a new environment, the dependency setup command is `python -m pip install -r requirements.txt`. Setup can require network access unless packages are cached. The rebuild itself runs offline with the included snapshot. Run these commands from the project root.

```powershell
python analysis.py
python reports.py
python -m unittest -v
```

The first command rebuilds the CSVs and audit. The second builds both PDFs and the demo. The third runs [pipeline tests](test_analysis.py) and an [independent check](test_audit.py) of the source, all 52 historical origins, both forecast scenarios and hourly allocations. Tested with Python 3.12.0 and the listed versions. The reports use Roboto when available, then Segoe UI or Matplotlib's DejaVu Sans. Fonts and operating systems can affect PDF bytes and text line endings. Keep the original CSV bytes intact. A changed snapshot stops the build for review.

## Data and scope

The [City of Seattle dataset](https://cos-data.seattle.gov/d/65db-xm6k) is identified by `65db-xm6k`. The brief's original `rows.csv` endpoint returned `feature_deprecated`. I used the [same dataset's Socrata CSV endpoint](https://cos-data.seattle.gov/resource/65db-xm6k.csv?$limit=200000&$order=date) and saved [its metadata](data/metadata.json). The live source can change. Use the included CSV for replication. The city's title says combined bicycle and scooter counter, while the description discusses bicycles. I report **recorded crossings**. The counts cannot identify unique people, travel purpose or a bicycle-only share.

- [Frozen CSV](data/fremont.csv) retrieved 21 December 2026. It has 124,139 rows and ends at 23:00 on 30 November 2026. The query limit was 200,000. The metadata reports a monthly refresh and a data update on 11 December 2026 UTC.
- SHA-256 is `204e7e475ba8b10cf842387075b433bea6305dbfec922d47511e38f4bcd78633`.
- The analysis uses the half-open local interval `[2023-01-01 00:00, 2026-12-01 00:00)`. Nothing before January 2023 enters training. The forecast simulates a 30 November cutoff using a later snapshot. It assumes the latest readings were available at each close. Monthly publication delays and historical revisions could affect live use.
- The API field `fremont_bridge` is Total. Only Total and its date labels enter the model and baseline. The two sidewalk counts sum to Total on all 34,305 comparable rows. I used them only for this check. The metadata's description and field titles disagree about which side is which.

## What the counts show

| Comparison | Mean crossings | Evidence |
|---|---|---|
| Weekdays and weekends | 3,160 per weekday (1,016 days), 2,052 per weekend day (407 days) | [Daily records](output/daily.csv) |
| Time of day | Weekdays average 371 at 08:00 and 421 at 17:00. Weekends peak at 190 at 14:00. | [Mean hourly profiles](output/hourly_profile.csv) |
| Seasons in the complete years 2023–25 | 3,645 per day in Jun–Aug, 1,535 in Dec–Feb | [Monthly means and sample sizes](output/monthly.csv) |
| Same ten months | Jan–Oct daily means rose 21.5% from 3,035 in 2025 to 3,687 in 2026. Both periods contain 304 days. | [Daily records](output/daily.csv) |

Seasonal means weight each usable day equally. Comparing the same months avoids a missing December 2026 and the November disruption. Changes in counts could reflect changes in demand or measurement. These comparisons do not identify causes.

## Missing readings, zeros and daylight saving

The [audit](output/audit.json) covers 34,320 unique hourly clock labels across 1,430 dates. No labels are absent or duplicated. [Hour flags](output/hour_flags.csv) identify every exception. I assumed Seattle wall time and compared the labels with the `America/Los_Angeles` calendar. Treating these unzoned labels as UTC would move crossings between days.

| Observation | Treatment and reason |
|---|---|
| 4 blank spring 02:00 labels | The clocks skip this hour. Sum the 23 hours that existed. |
| 4 autumn dates with only one 01:00 row each | Use the published value once. The file cannot distinguish a combined reading from a missing repeat. |
| 11 blanks on 18 April 2023, 00:00–10:00 | Drop the date from fitting and summaries. It lacks the morning peak. Neither zero filling nor a partial total is credible. |
| 133 zero hours, 13 November 2026 00:00 through 18 November 12:00 | Flag a day if any trailing run reaches at least 12 zeros by that day's close. A half-day of silence stands out against the next longest run of five hours. Exclude the six affected dates, including the partial 18th. Preserve the raw values and retest with zeros retained. |

The resulting series has **1,423 usable days**. In `daily.csv`, `recorded_sum` includes partial days, `including_zeros` drops incomplete days and `used_total` also excludes suspect dates. Dates stay on a regular calendar. The baseline always looks back seven calendar days, even across gaps. No missing target was imputed.

## Forecast method

For each target date, the **seasonal naive** prediction is the sum of hourly Total on the same weekday seven calendar days earlier. The model estimates a typical daily count from many comparable days.

1. Fit a robust regression to `log(1 + daily Total)`. Seven weekday indicators capture different traffic levels. Sine and cosine terms with periods of 365.2425 days and half that length capture smooth seasonality. Weekend interactions allow the seasonal curve to differ on weekends.
2. Give observations half as much weight for each additional 180 days of age. Fit weighted least squares five times, updating weights after each fit with the Huber factor `min(1, 0.30 / |log residual|)`. This limits the effect of unusual days.
3. Add the median training residual from the last 42 calendar days on the log scale. This adapts to recent changes without letting one day determine the whole week.
4. Reverse the transformation, clip at zero and round. This gives typical values, with no correction for the arithmetic mean on a skewed scale. The weekly figure sums the daily point estimates.

These fixed choices are modelling assumptions. The window lengths and robust threshold were not selected by searching the evaluation scores. The zero-run rule was informed by inspecting this snapshot. Its impact is reported separately. Weather, holidays, events, closures and sidewalk measurements are absent from the predictors.

## How well did it work?

Each Monday from 1 December 2025 through 23 November 2026, the model refits using the expanding history since January 2023. This preserves nearly three annual cycles even at the first origin, while time weighting gives more influence to recent counts. All seven predictions are made together before seeing Tuesday. The resulting **52 non-overlapping weeks** cover 2 December 2025 through 30 November 2026. These are retrospective tests on the available snapshot.

| Sample | Paired days | Model MAE | Naive MAE | MAE reduction |
|---|---:|---:|---:|---:|
| Main comparison | 352 | 613.75 | 780.24 | 21.34% |
| Fit with zeros, same 352 target dates | 352 | 613.07 | 780.24 | 21.43% |
| First 49 weeks through 9 Nov 2026, before the zero run | 343 | 607.47 | 777.38 | 21.86% |
| November through February within that test | 107 | 577.00 | 684.67 | 15.73% |
| Sensitivity, keeping suspect zeros throughout | 364 | 638.00 | 822.86 | 22.47% |

Of 364 targets, six were suspect and six others had suspect values seven days earlier. Both methods are scored on the same 352 remaining days. The model had lower absolute error on 203. Its MAE across all 358 usable targets, including the six without a baseline, was 610.98.

On identical dates, keeping the zeros changes mean absolute error by less than one crossing per day. Only six paired model predictions changed because the run came so late. The 364-day comparison also changes which dates count, including the days when last week copies zeros. The model already improved on the baseline during the first 49 weeks. Keeping the zeros reduces the December projection from **15,216 to 14,292**. This sensitivity check does not quantify the full uncertainty of the forecast.

I chose MAE because it gives each day equal weight and reports the average absolute miss in crossings per day. RMSE is the square root of mean squared error and penalises larger misses more. WAPE is total absolute error divided by total actual crossings. The reported improvement is `100 × (1 − model MAE / naive MAE)`. Forecast accuracy for 1–7 December remains unknown.

[Paired results and day-by-day horizons](output/metrics.csv) · [Every test prediction](output/backtest.csv) · [Sensitivity test predictions](output/backtest_retain_zeros.csv)

## Optional hourly extension

For each forecast day, average the hourly shares of the previous eight usable instances of that weekday. Use only ordinary 24-hour dates for these profiles. Multiply the shares by the daily estimate and assign the remaining whole counts to the largest fractional remainders. All 168 values sum exactly to their respective daily forecasts.

The hourly benchmark copies the same local hour seven days earlier. The same 52 historical origins use only past profiles. Scoring requires an ordinary, usable date on both sides of each comparison. Across **8,352 paired hours**, hourly MAE was **32.29** versus **39.34** for last week, a **17.92%** reduction. A fixed profile can miss changes in peak timing.

[Hourly metrics](output/metrics_hourly.csv) · [Hourly backtest](output/backtest_hourly.csv) · [Analysis source](analysis.py) · [Report source](reports.py)
