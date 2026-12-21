"""Render both reports and the offline demo from analysis.py outputs."""
import os
from pathlib import Path
import tempfile
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "fremont-mpl"))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.ticker import StrMethodFormatter
import pandas as pd
from analysis import ROOT, OUT

PDF = OUT / "pdf"
INK, TEAL, AMBER, GREY = "#142e43", "#00786d", "#bc511b", "#425c6d"
PALE, RULE = "#e6f4f1", "#d6e2e7"
W, H = 595, 842
fonts = {f.name for f in font_manager.fontManager.ttflist}
mpl.rcParams.update({"font.family": next(f for f in ("Roboto", "Segoe UI", "DejaVu Sans") if f in fonts),
                     "pdf.fonttype": 42, "text.color": INK, "axes.edgecolor": RULE})
PDF.mkdir(exist_ok=True)

def label(x, y, value, size=10.8, bold=False, color=INK, align="left", **kw):
    return fig.text(x/W, 1-y/H, value, ha=align, va="top", fontsize=size,
                    fontweight="bold" if bold else "normal", color=color, **kw)

def band(y, h, color=RULE):
    fig.add_artist(Rectangle((36/W, 1-(y+h)/H), (W-72)/W, h/H,
                             facecolor=color, edgecolor="none", zorder=-1))

def paragraph(y, text, size=10.8, width=521):
    # Wrap in physical points using the installed font.
    obj = label(37, y, "", size, color=INK, linespacing=1.33)
    renderer = fig.canvas.get_renderer()
    lines, current = [], ""
    for word in text.split():
        trial = (current+" "+word).strip()
        obj.set_text(trial)
        if obj.get_window_extent(renderer).width > width * fig.dpi / 72:
            lines.append(current)
            current = word
        else:
            current = trial
    obj.set_text("\n".join(lines+[current]))

def page(kind, period, title):
    global fig
    fig = plt.figure(figsize=(W/72,H/72), dpi=108)
    label(36, 26, "FREMONT BRIDGE    /    SEATTLE", 10, True, TEAL)
    label(559, 26, kind, 10, True, GREY, "right")
    band(47, 1.5, TEAL)
    label(36, 58, title, 24, True)
    label(37, 95, period, 11, False, GREY)

def finish(name, evidence, pages=None):
    band(785, 1)
    label(37, 795, "City of Seattle  /  Counter 65db-xm6k", 9, True, TEAL,
          url="https://cos-data.seattle.gov/d/65db-xm6k")
    label(558, 795, evidence, 9, False, GREY, "right")
    label(37, 811, "Counts are recorded crossings. The city lists a combined bicycle and scooter counter.", 9, color=GREY)
    fig.canvas.draw()
    boxes = []
    for t in fig.texts:
        box = t.get_window_extent()
        if (box.x0 < 32*fig.dpi/72 or box.x1 > (W-32)*fig.dpi/72
                or box.y0 < 8*fig.dpi/72 or box.y1 > (H-8)*fig.dpi/72):
            raise ValueError(f"Text outside margins: {t.get_text()}")
        if any(box.overlaps(previous) for previous in boxes):
            raise ValueError(f"Overlapping text: {t.get_text()}")
        boxes.append(box)
    if pages is None:
        fig.savefig(PDF / (name+".pdf"), metadata={"Title": name.replace("_"," ").title(),
                                                    "CreationDate": None})
    else:
        pages.savefig(fig)
    plt.close(fig)

def axes(x, y, w, h, ymax, ticks):
    ax = fig.add_axes([x/W, 1-(y+h)/H, w/W, h/H])
    ax.set_ylim(0,ymax)
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=9, colors=GREY, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=RULE, linewidth=.65)
    return ax

def insights(d, hours):
    page("01    /    DATA INSIGHTS", "1 January 2023 to 30 November 2026    •    Seattle local time    •    1,423 usable days",
         "Weekday traffic peaks twice a day")
    wd, we = d[d.index.day_of_week < 5], d[d.index.day_of_week >= 5]
    paragraph(122, f"Weekdays averaged {wd.mean():,.0f} crossings, {wd.mean()/we.mean()-1:.0%} more than the weekend average of {we.mean():,.0f}. "
              "The biggest difference was in the morning. At 08:00 the weekday count averaged "
              f"{hours.weekday[8]:.0f}, compared with {hours.weekend[8]:.0f} on weekends.")
    label(37, 182, "Mean crossings per hour", 11, True)
    label(385, 182, "Weekdays", 10, True, TEAL)
    label(480, 182, "Weekends", 10, True, AMBER)
    ax = axes(65, 213, 483, 130, 455, [0,100,200,300,400])
    ax.set_xlim(0,23)
    ax.set_xticks([0,4,8,12,16,20,23], ["00:00","04:00","08:00","12:00","16:00","20:00","23:00"])
    for k,c,ls in [("weekday",TEAL,"-"),("weekend",AMBER,"--")]:
        ax.plot(hours.index, hours[k], color=c, lw=2.2, ls=ls)
        peak = hours[k].idxmax()
        ax.scatter(peak,hours[k][peak],s=26,color=c,zorder=4)
        ax.annotate(f"{peak:02d}:00   {hours[k][peak]:.0f}", (peak,hours[k][peak]),
                    xytext=(7,1 if k=="weekday" else -16),textcoords="offset points",
                    color=c, size=9, weight="bold")
    paragraph(373, "For a manual count, sample both weekday peaks around 08:00 and 17:00. On weekends, "
              "the busiest hour starts at 14:00. The timing fits a commuting pattern, but the counter cannot identify trip purpose.")
    complete = d.loc[:"2025"]
    summer = complete[complete.index.month.isin([6,7,8])].mean()
    winter = complete[complete.index.month.isin([12,1,2])].mean()
    jan_oct = d[d.index.month <= 10]
    a,b = jan_oct.loc["2025"].mean(), jan_oct.loc["2026"].mean()
    label(37,432,"Summer days carried more than twice the winter traffic",14,True,TEAL)
    paragraph(456, f"Across the three full years (2023 to 2025), June to August averaged {summer:,.0f} crossings a day "
              f"versus {winter:,.0f} in December, January and February. Using full years gives each month equal year coverage.")
    paragraph(509, f"Counts also rose year over year. Comparing January to October in both years avoids the November gap. "
              f"The daily average rose from {a:,.0f} in 2025 to {b:,.0f} in 2026, up {b/a-1:.1%}. The data alone cannot explain the increase.")
    band(569,1)
    label(37,582,"Which readings count?",14,True,TEAL)
    paragraph(607,"All 34,320 hourly labels appeared once. Four of the 15 blanks fall at 02:00 when clocks move forward. "
              "I summed those 23-hour days. Each autumn clock change has one 01:00 label. I counted it once because the file does not show how the repeated hour was recorded.",10.5)
    paragraph(663,"The other 11 blanks cover midnight through 10:00 on 18 April 2023. I dropped that day because a partial sum would understate traffic and filling the morning would invent a peak.",10.5)
    paragraph(711,"The counter reported 133 consecutive zeros from 00:00 on 13 November 2026 through the 12:00 label on 18 November. I flagged days reaching 12 consecutive zeros, well beyond the next longest run of five. I excluded the six dates as a possible outage and tested both choices.",10.5)
    finish("01_insights","Evidence    daily.csv  /  hourly_profile.csv  /  hour_flags.csv")

def technical(f, stats, daily, hourly, pages):
    s, winter = stats.loc["paired"], stats.loc["Nov-Feb"]
    page("TECHNICAL REPORT    /    1 OF 2", "1 to 7 December 2026    •    Simulated cutoff on 30 November    •    Daily crossings",
         f"The model projects {f.forecast.sum():,} crossings")
    paragraph(120,f"The same-weekday baseline repeats {f.naive.sum():,.0f} crossings from 24 to 30 November. Thursday accounts for the largest gap. "
              f"On 26 November the counter recorded {f.naive.iloc[2]:,} crossings, down from {daily.loc['2026-11-19']:,.0f} the previous Thursday. The model gives that single low day less weight.")
    xs=[44,224,327,438,550]
    band(178,21,INK)
    for i,txt in enumerate(["December","Model","Last week","Difference","Prior date"]):
        label(xs[i],182,txt,10,True,"white","right" if i else "left")
    for n,(date,r) in enumerate(f.iterrows()):
        y=199+19*n
        if n%2==0: band(y,19,"#f2f6f8")
        for i,txt in enumerate([date.strftime("%a  %d"),f"{r.forecast:,}",f"{r.naive:,.0f}",
                                f"{r.forecast-r.naive:+,.0f}",r.baseline_date.strftime("%d %b")]):
            label(xs[i],y+2,txt,10.5,i==1,TEAL if i==1 else INK,"right" if i else "left")
    band(332,22,PALE)
    for i,txt in enumerate(["Week",f"{f.forecast.sum():,}",f"{f.naive.sum():,.0f}",f"{(f.forecast-f.naive).sum():+,.0f}"]):
        label(xs[i],336,txt,10.5,True,INK,"right" if i else "left")
    label(37,370,"How the forecast works",14,True,TEAL)
    paragraph(395,"I summed hourly Total by Seattle date. A robust regression on log(1 + daily count) fits weekday levels and two annual sine/cosine pairs, with separate weekend curves. Recent days carry more weight (180-day half-life). I added the median log residual from the last 42 calendar days to track recent shifts, reversed the log transform and rounded to whole crossings.",10.5)
    label(37,469,f"Average absolute error fell {s.mae_reduction_pct:.1f}% in historical tests",14,True,TEAL)
    paragraph(493,"At each of 52 Monday closes, I refit on history from 1 January 2023 and predicted the next seven days together. Tests ran from 2 December 2025 to 30 November 2026. Six suspect targets and six days without a reliable prior week left 352 paired comparisons.",10.5)
    band(547,20,INK)
    for i, row in enumerate([["Daily errors","MAE","RMSE","WAPE","Days"],
                             ["Model",f"{s.forecast_mae:.1f}",f"{s.forecast_rmse:.1f}",f"{s.forecast_wape_pct:.1f}%",f"{s.days:.0f}"],
                             ["Last week",f"{s.naive_mae:.1f}",f"{s.naive_rmse:,.1f}",f"{s.naive_wape_pct:.1f}%",f"{s.days:.0f}"]]):
        if i==1: band(567,20,PALE)
        for j,txt in enumerate(row):
            label(xs[j],550+20*i,txt,10.5,i<2,"white" if i==0 else INK,"right" if j else "left")
    paragraph(614,"I chose mean absolute error (MAE) because it gives each day equal weight and expresses a typical miss in crossings per day. RMSE penalises large misses more. WAPE divides total absolute error by total observed crossings.",10.3)
    label(37,674,"Why keep the full training history?",14,True,TEAL)
    paragraph(700,"An expanding window keeps nearly three annual cycles even at the first test. A short window would lose past winters. Weighting newer days more helps account for rising counts. Six weeks of residuals cover each weekday several times, limiting the influence of a single unusual week.",10.5)
    finish("02_forecast","Evidence    forecast.csv  /  metrics.csv  /  backtest.csv",pages)

    page("TECHNICAL REPORT    /    2 OF 2", "Sensitivity to missing counts    •    Hourly extension    •    Limits on interpretation",
         "How much do the zeros matter?")
    paragraph(123,"The counter logged 133 zeros in a row. I treated 13 to 18 November 2026 as a possible outage. "
              "A closure could also explain the counts. The rule flags a day once the running streak reaches 12 hours by day-end. I chose that threshold after inspecting the snapshot.")
    same = stats.loc["retain zeros on main dates"]
    raw = stats.loc["retain suspect zeros"]
    before = stats.loc["first 49 weeks"]
    label(37,189,"Daily mean absolute error by test sample",14,True,TEAL)
    xs=[44,353,443,550]
    band(220,23,INK)
    for i,txt in enumerate(["Training and evaluation","Days","Model","Last week"]):
        label(xs[i],224,txt,10.5,True,"white","right" if i else "left")
    for i,(txt,metric) in enumerate([("Exclude suspect dates",s),("Keep zeros in training, same test dates",same),
                                      ("Keep zeros in training and scoring",raw),("First 49 weeks, before the zero run",before),
                                      ("November to February, main sample",winter)]):
        y=243+23*i
        if i%2==0: band(y,23,PALE)
        for j,v in enumerate([txt,f"{metric.days:.0f}",f"{metric.forecast_mae:.2f}",f"{metric.naive_mae:.2f}"]):
            label(xs[j],y+4,v,10.4,j==2,INK,"right" if j else "left")
    paragraph(374,f"Keeping zeros in training changes MAE by less than one crossing on the same dates. "
              f"It lowers the December forecast by {f.forecast.sum()-f.retain_zeros_forecast.sum():,} to {f.retain_zeros_forecast.sum():,}. Recent readings have more influence now because the zero run came near the end of the study.")
    paragraph(433,"Scoring all 364 days changes the comparison. It includes the six affected dates and the six dates where last week repeats a suspect count. The first 49 weeks end on 9 November, before the run could affect either method.")
    label(37,493,"From seven days to 168 hours",14,True,TEAL)
    paragraph(520,"For each target weekday I averaged the hourly shares of the last eight usable matching days. "
              "I multiplied each share by the daily estimate, rounded down and gave the remaining crossings to the largest fractional parts. Each day still sums to its forecast.")
    paragraph(578,f"At the same 52 cutoffs, I compared against the same hour seven days earlier. I required usable 24-hour days for profiles and both sides of the comparison, excluding clock changes. "
              f"Across {hourly.hours:,.0f} paired hours, MAE was {hourly.forecast_mae:.2f} versus {hourly.naive_mae:.2f} crossings per hour.")
    label(37,643,"What the test can tell us",14,True,TEAL)
    paragraph(672,"Only Total and date labels enter the model. Weather, holidays and closures can shift the peaks. "
              "The test assumes readings were available at each Monday close. The city refreshes monthly, so the later snapshot cannot establish real-time availability or rule out revisions.")
    paragraph(737,"The last reading is on 30 November. The December figures are forecasts. Their actual error is unknown.",10.5)
    finish("02_forecast","Evidence    metrics.csv  /  metrics_hourly.csv  /  forecast_hourly.csv",pages)

def demo(f, stats, daily):
    def rows(field):
        lines = []
        for date, row in f.iterrows():
            bars = "".join(f'<div class="bar" style="width:{n/30:.3f}%"><span>{n:,}</span></div>'
                           for n in [row[field],row.naive])
            lines.append(f'<div class="row"><b>{date:%a %d}</b><div class="bars">{bars}</div></div>')
        return "\n".join(lines)

    primary, other = stats.loc["paired"], stats.loc["retain suspect zeros"]
    matched = stats.loc["retain zeros on main dates"]
    def mae(s):
        return f"{s.forecast_mae:.0f} versus {s.naive_mae:.0f}"

    values = dict(total=f"{f.forecast.sum():,}", alternate=f"{f.retain_zeros_forecast.sum():,}",
                  prior=f"{f.naive.sum():,}", normalrows=rows("forecast"),
                  altrows=rows("retain_zeros_forecast"), improvement=f"{primary.mae_reduction_pct:.1f}%",
                  othergain=f"{other.mae_reduction_pct:.1f}%", mainmae=mae(primary), altmae=mae(other),
                  maindays=f"{primary.days:.0f}", altdays=f"{other.days:.0f}",
                  decrease=f"{f.forecast.sum()-f.retain_zeros_forecast.sum():,}",
                  matched=f"{matched.forecast_mae:.2f}", original=f"{primary.forecast_mae:.2f}",
                  earlythu=f"{daily.loc['2026-11-19']:,.0f}", latethu=f"{f.naive.iloc[2]:,}")
    html = (ROOT / "demo_template.html").read_text(encoding="utf8")
    for key, text in values.items():
        html = html.replace("@"+key, text)
    (ROOT / "demo.html").write_text(html, encoding="utf8")


def main():
    d = pd.read_csv(OUT/"daily.csv",index_col=0,parse_dates=True).used_total.dropna()
    hours = pd.read_csv(OUT/"hourly_profile.csv",index_col=0)
    f = pd.read_csv(OUT/"forecast.csv",index_col=0,parse_dates=[0,"baseline_date"])
    stats = pd.read_csv(OUT/"metrics.csv",index_col=0)
    insights(d, hours)
    hourly = pd.read_csv(OUT/"metrics_hourly.csv").iloc[0]
    with PdfPages(PDF/"02_forecast.pdf",metadata={"Title":"Fremont Bridge forecast",
                                                 "CreationDate":None}) as pages:
        technical(f, stats, d, hourly, pages)
    demo(f, stats, d)

if __name__=="__main__":
    main()
