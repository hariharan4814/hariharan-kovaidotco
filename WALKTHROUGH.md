# Fremont Bridge | Interview walkthrough

Open [the demo](demo.html). Start with the Thursday gap, then show why the data quality decision matters.

## The short version

> I wanted to know whether repeating last week would be good enough. On Thursday 26 November the counter recorded only 765 crossings. The previous Thursday had 3,766. Copying last week would carry that dip straight into December.
>
> I used the history of Total to learn a typical pattern for each weekday and season. I tested it by moving through 52 weeks in order. Every Monday I made all seven predictions before looking at the next week. On the 352 days both methods could be checked, my model missed by about 614 crossings a day, compared with 780 for last week.
>
> My estimate for 1 to 7 December is 15,216 crossings. The largest data concern is six dates in November with a very long run of zeros. Keeping them lowers the estimate to 14,292. I would check the counter logs before relying on a single figure.

## What to show

1. **Open the [hourly chart](output/pdf/01_insights.pdf).** A weekday morning count at 08:00 averages 371 crossings. The same hour on weekends averages 65. A weekend survey would learn more at 14:00. These are counts, so we cannot infer why someone crossed.
2. **Show Thursday in [the forecast](output/forecast.csv).** The model expects 2,583. Last week's value is 765. This is the largest gap between predictions. The snapshot has no actual count for 3 December, so we cannot say which was closer.
3. **Switch on the November zeros in the demo.** The weekly estimate drops by 924. A 133-hour run stands out against the next longest run of five hours. An outage is plausible. A closure could also explain it.
4. **Show the [backtest rows](output/backtest.csv).** Every row gives the forecast origin, target date and baseline date. An error is blank when its inputs are unavailable. Filter to paired rows for a fair comparison.

## Questions worth preparing for

**Why use regression?** It separates the weekday pattern from the seasonal pattern. Recent dates have greater influence, and one unusual day has limited influence. There are fewer than four annual cycles, so a compact model is easier to explain and check.

**What does 21.3% mean?** The average daily miss fell from 780.24 to 613.75. Dividing that reduction by 780.24 gives 21.3%. The score describes the historical test. December is unscored.

**Why leave missing values blank?** One April morning is missing 11 readings, including peak hours. A partial sum would look like low demand. I dropped that date. The four spring clock gaps are different because those hours never occurred locally. I retained the 23-hour sums.

**Why 352 comparisons?** There were 364 test dates. Six were suspect, and the six dates one week later lacked a reliable baseline. Removing both groups puts the two methods on equal footing.

**Did excluding the zeros create the improvement?** On the same 352 dates, keeping zeros in training gives MAE of 613.07 versus 613.75 when excluded. Both beat 780.24. Even before the incident, the first 49 weeks showed a 21.86% reduction. The choice matters more for the December estimate than for the historical average.

**What would you check before a live rollout?** Confirm the zero run, obtain the source's publication schedule and measure errors using only readings actually available on each forecast date. The public snapshot was updated monthly. Weather and events could help in a future study if the input rules changed.

**How does the hourly version work?** It splits each day's prediction using the average shape of the last eight usable matching weekdays. Rounding preserves every daily total. Hourly MAE fell from 39.34 to 32.29 on comparable hours.
