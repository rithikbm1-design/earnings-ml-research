# Do ML forecasts of firm profitability predict stock returns around earnings announcements?

A reproducible research pipeline built entirely on **free data**: SEC EDGAR
(XBRL fundamentals + 8-K earnings-release timestamps) and Yahoo Finance daily prices,
applied to **496 S&P 500 firms and 21,397 out-of-sample earnings announcements (2015–2026)**.

## Short answer (from this repo's actual run, 1 Dec 2026)

| | Result |
|---|---|
| Can ML forecast next-quarter profitability changes? | **Yes.** Gradient boosting: out-of-sample R² = **0.45** vs. the seasonal random walk; mean quarterly rank IC = **0.56** (t = 26.7). |
| Do those forecasts predict announcement returns, CAR[-1,+1]? | **No detectable link.** Q5–Q1 spread = **+0.05%** (t = 0.31, 95% CI −0.29% to +0.40%) for gradient boosting; +0.17% (t = 0.98) for ridge. Fama–MacBeth slopes are insignificant with or without controls. |
| Post-announcement drift, CAR[+2,+21]? | **No detectable link.** All forecast-sorted spreads have \|t\| < 0.5. |
| Is the event study wired correctly? | **Yes (look-ahead check).** Sorting on the *realized* earnings change gives a **+1.84%** spread (t = 11.5). Sorting on realized-minus-ML-forecast gives **+2.38%** (t = 16.9). |

**Interpretation.** These results are consistent with the predictable part of
earnings already being in prices before the announcement. The sample is now large
enough to rule out big effects: for gradient boosting, the 95% confidence interval
excludes a Q5–Q1 spread larger than about 0.4% per announcement. Smaller effects
cannot be ruled out. Returns line up with the part the model *could not* forecast,
and sorting on that ML-unexpected component gives a larger spread than sorting on the
naive surprise (the difference between the two spreads was not formally tested). So
the ML forecast may behave like a proxy for market expectations rather than a source
of mispricing. This applies to current S&P 500 members, 2015–2026, and may not carry
over to small caps.

![Forecast accuracy](results/figures/forecast_accuracy.png)

| Forecast-sorted (out of sample) | Realized-change sanity check (look-ahead) |
|---|---|
| ![](results/figures/quintiles_gbrt_car.png) | ![](results/figures/quintiles_realized_car.png) |

![Cumulative long-short](results/figures/cumulative_long_short.png)

### How the results changed when the sample grew

The first version of this project used 92 hand-picked large firms. Expanding to the
S&P 500 left the conclusions unchanged but made them much more precise.

| | Version 1 (92 firms) | Version 2 (496 S&P 500 firms) |
|---|---:|---:|
| Out-of-sample announcements | 4,082 | 21,397 |
| GBRT OOS R² vs seasonal RW | 0.38 | 0.45 |
| GBRT Q5–Q1 spread, CAR[−1,+1] | 0.00% (t = 0.01) | +0.05% (t = 0.31) |
| Realized-change spread (sanity check) | +1.40% (t = 4.1) | +1.84% (t = 11.5) |

To reproduce version 1, run the pipeline with `--universe config/universe_92.txt`.

## Research design

**Unit of observation:** firm × fiscal quarter *q*, evaluated at the moment just before quarter *q*'s earnings release.

**Universe:** S&P 500 constituents as listed on Wikipedia's
[List of S&P 500 companies](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies)
(page last edited 8 Nov 2026). Every CIK on that page matched the SEC ticker map.
Second share classes (GOOG, FOX, NWS) are dropped so that no announcement is counted
twice. 496 of the remaining 500 firms have usable data; FDXF, HONA, Q and VYLR are 2026
listings without enough price history.

**Target (profitability change):** `y = (NI_q − NI_{q−4}) / Assets_{q−1}`. This is the seasonal
change in quarterly net income, scaled by assets. The seasonal random walk forecasts `y = 0`.

**Earnings announcement dates:** the first 8-K containing **Item 2.02** (*Results of
Operations*) filed within 75 days after the fiscal quarter end. Its EDGAR acceptance time decides the
event day: at or after 16:00 ET, the event is assigned to the next trading session.
> The submissions API's `acceptanceDateTime` is **not** the true acceptance time. It is shifted by twice
> the Eastern UTC offset. This was hand-checked against the EDGAR filing-index pages of **three Apple
> filings only** (one in January, two in July), then applied to every firm and year. It is corrected in
> `sec.api_time_to_eastern`, with a regression test that uses those three values. The large spread from
> sorting on realized earnings suggests event dates are broadly right, but that is not a per-firm check.

**Features (17, all point-in-time):**
- lagged scaled earnings `ni_l1..ni_l5`
- past seasonal changes `de_l1, de_l2, de_l4`
- revenue growth, operating margin, leverage, log assets, loss indicator
- 3- and 12-month momentum and 3-month volatility, measured through day −2
- the previous announcement's CAR

Each accounting value is the **first-filed** XBRL value, so later restatements are ignored. A
quarter's numbers are only used if their filing was accepted before the release being forecast;
otherwise those features are blanked. Fourth quarters are derived as FY minus the 9-month YTD
value, dated at the 10-K filing date.

**Models:**
- persistence benchmark (`ŷ = de_l1`)
- RidgeCV
- random forest
- histogram gradient boosting (scikit-learn)

Training uses an **expanding window**: for test year *Y*, models are fit only on firm-quarters whose
realized earnings were filed before 1 Jan *Y*. Winsorization (1/99%), imputation and scaling are
fit on the training window only.

**Return tests:**
- market-adjusted CAR (stock − SPY) over [−1,+1] and [+2,+21]
- quintile sorts within each calendar quarter, with a Newey–West t-stat on the 48 quarterly Q5–Q1 spreads
- Fama–MacBeth regressions on rank-scaled regressors, with controls for the persistence signal, momentum and size

## Full results

`results/forecast_accuracy.csv`. N = 21,397 out-of-sample firm-quarters, Jan 2015 – Nov 2026.

| model | OOS R² vs seasonal RW | OOS R² vs persistence | MAE | rank IC | IC t |
|---|---:|---:|---:|---:|---:|
| persistence | −0.379 | 0.000 | 0.0119 | 0.326 | 18.9 |
| ridge | 0.390 | 0.558 | 0.0081 | 0.520 | 23.6 |
| random forest | 0.428 | 0.585 | 0.0075 | 0.565 | 27.8 |
| gradient boosting | **0.448** | **0.600** | **0.0073** | 0.558 | 26.7 |

`results/long_short_returns.csv`: mean CAR (%) by quintile, sorted each calendar quarter (48 quarters).

| signal | window | Q1 | Q3 | Q5 | Q5–Q1 | NW t | hit rate |
|---|---|---:|---:|---:|---:|---:|---:|
| persistence | [−1,+1] | 0.31 | 0.18 | 0.28 | −0.02 | −0.15 | 42% |
| ridge | [−1,+1] | 0.25 | 0.24 | 0.42 | 0.17 | 0.98 | 56% |
| random forest | [−1,+1] | 0.35 | 0.26 | 0.29 | −0.05 | −0.30 | 54% |
| gradient boosting | [−1,+1] | 0.28 | 0.27 | 0.33 | 0.05 | 0.31 | 52% |
| *realized change (look-ahead)* | [−1,+1] | −0.61 | 0.19 | 1.23 | 1.84 | 11.48 | 96% |
| *realized − GBRT forecast (look-ahead)* | [−1,+1] | −0.81 | 0.24 | 1.58 | 2.38 | 16.86 | 98% |
| gradient boosting | [+2,+21] | 0.77 | 0.26 | 0.56 | −0.21 | −0.47 | 54% |
| *realized − GBRT forecast (look-ahead)* | [+2,+21] | 0.18 | 0.38 | 0.84 | 0.67 | 2.43 | 71% |

Fama–MacBeth (`results/fama_macbeth.csv`), CAR[−1,+1]:
- GBRT forecast: coefficient −0.03%, t = −0.10 (with controls)
- ridge forecast: coefficient 0.22%, t = 1.04 (with controls)

Two side observations, not tested further:
- **Size.** Larger firms have smaller announcement returns (log assets: t ≈ −5.1).
- **Average CAR.** The average announcement CAR is positive (intercept 0.28%, t = 4.4).

Both are market-adjusted only, not risk-adjusted, so they should not be read as anomalies.

Permutation importance (`results/feature_importance.png`) is dominated by `ni_l4`. Last year's
same-quarter earnings level mean-reverts, which is the classic source of earnings predictability.

## Reproduce

```bash
python3 -m venv .venv
```
```bash
.venv/bin/pip install -e ".[dev]"
```
```bash
export SEC_USER_AGENT="Your Name your.email@example.com"
```
```bash
.venv/bin/python -m earnml.pipeline --stage all
```
```bash
.venv/bin/python -m pytest -q
```

The first full run downloads about 500 firms' SEC filings and prices, which took about 8 minutes;
modeling takes about 1 more minute. Raw downloads are cached under `data/`, which is gitignored.
Stages can be run separately with `--stage data|model|evaluate`. Use `--tickers AAPL MSFT ...` for
a quick subset, or `--universe config/universe_92.txt` for the original 92-firm version.

## Repository layout

```
config/universe_sp500.txt  tickers (S&P 500 from Wikipedia, sourced and dated in the file header)
config/universe_92.txt     the original 92-firm list from version 1
src/earnml/sec.py          EDGAR client, 8-K Item 2.02 release times, point-in-time XBRL quarters
src/earnml/prices.py       Yahoo Finance adjusted closes (yfinance), cached
src/earnml/events.py       release -> event-day mapping, market-adjusted CARs
src/earnml/features.py     firm-quarter panel: target, lagged features, look-ahead guards
src/earnml/models.py       expanding-window training: persistence, ridge, RF, gradient boosting
src/earnml/evaluation.py   OOS R², rank IC, quintile sorts, Newey-West, Fama-MacBeth
src/earnml/plots.py        figures in results/figures/
src/earnml/pipeline.py     CLI entry point
tests/                     18 unit tests (timestamp fix, Q4 derivation, no-look-ahead checks, model/eval sanity)
results/                   committed outputs from the run reported above
```

## Limitations and data-access caveats (read before citing)

1. **Survivorship bias.** The universe is *today's* S&P 500. Firms that left the index, were
   acquired or failed between 2015 and 2026 are missing, and Yahoo Finance does not keep prices for
   most delisted stocks. This mainly affects the return tests' generality. Proper work needs
   CRSP/Compustat (WRDS access) and a point-in-time constituent list.
2. **Large firms only.** S&P 500 firms are heavily covered by analysts, which is where you'd most
   expect predictable earnings to be priced in. Small caps may behave differently.
3. **No analyst consensus.** IBES/Zacks consensus is not free. The surprise benchmark is the
   seasonal random walk, not the street estimate. A stronger test would ask whether ML forecasts
   predict returns *relative to* consensus.
4. **Event timing and missing events.** The event date is the 8-K acceptance time. If a press release
   goes out pre-market and the 8-K is filed after the close, the event is assigned one day late; the
   [−1,+1] window absorbs most of that. A few firms rarely use 8-K Item 2.02 for earnings
   (for example BRK.B, ECHO, TROW), so many of their quarters have no event and drop out.
5. **Market-adjusted returns only** (stock − SPY). There is no beta or characteristic adjustment,
   and no transaction costs, because nothing here is a trading strategy.
6. **Data vendors.** yfinance is an unofficial Yahoo API, and its adjusted prices can be revised.
   XBRL tagging varies by firm. Revenue falls back through five tags, and operating income is
   missing for most banks. A small number of quarters have very large profit changes (98 of
   ~30,000 with |y| > 0.2); some are real one-off gains, and the models winsorize the target at
   the training window's 1st/99th percentiles.
7. **CIK changes.** Holding-company reorganizations and redomiciles (XOM, BLK, DIS, GOOGL, MDT, APA,
   BG, MRVL, TPL) are handled by merging predecessor CIKs, listed with their EDGAR names in
   `config.py`. APO, DOW and VTRS are deliberately not merged, because their predecessors were
   materially different businesses; their histories start at the new entity.
