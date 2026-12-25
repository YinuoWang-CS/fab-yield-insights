# Semiconductor Yield Analysis: Finding Clues to Defects in Sensor Data

English | [中文](README.zh-CN.md)

Using data from a real semiconductor production line, this project answers three questions:

1. How does yield change, and in which week did something go wrong?
2. Which of the 590 sensors are really related to defects?
3. If only a small share of products is inspected, how many defective ones can be caught?

**Tech:** Python (pandas, SciPy, scikit-learn, LightGBM) · SQL (DuckDB, star schema, window functions) · SPC control charts · R (cross-check) · Power BI (DAX) · pytest · GitHub Actions

## Main findings

| Finding | Numbers |
|---|---|
| The dates in the public data are wrong: day and month are swapped | 582 of 1,567 rows were wrong; after the fix, time never goes backwards |
| Yield ramped up, then slipped | Defect rate: 22.2% in July → 2.9% in September → 6.1% in October |
| Many "significant" sensors only move with time | 20 are significant after correction; only 4 of them remain once the time effect is removed |
| A random split overrates the model | AUC: 0.70–0.74 with a random split, 0.59–0.63 with rolling retraining |
| Defects come in clusters | After a defective unit, the next one is defective 17.3% of the time, against 5.9% otherwise |
| Using the clusters improves the model | AUC 0.61 → 0.68; inspecting 10% of products catches 36% of the defective ones |

### 1. Fix the data first, then the trend appears

The original timestamps are day/month/year. Someone re-saved the file reading them as month/day/year, so 1 August became 8 January. Without the fix, the data seems to span 12 months and the trend is completely scrambled.

![Before and after the date fix](figures/fig1_date_bug.png)

*Top: before the fix, production seems to span 12 months. Bottom: after the fix, it is 3 months (19 July to 17 October). Chart labels are in Chinese.*

### 2. Pick the right baseline for the control chart

With the average of all 14 weeks as the baseline, the ramp-up in July and August pushes the control limit too high. With the stable September period as the baseline, the week of 29 September (8.9%) raises an alarm.

![Weekly defect rate control chart](figures/fig2_weekly_p_chart.png)

*Weekly p chart of the defect rate. Grey dashed line: limit from all 14 weeks. Orange dashed line: limit from the stable September period. Red circles: alarms.*

### 3. Remove the effect of time

The defect rate falls over time and many sensor readings drift over time, so the two look "related". I therefore ran a second, stratified test that compares defective and good units only within the same week.

![Key sensors](figures/fig3_key_sensors.png)

*Each dot is a sensor. Right means stronger evidence in the ordinary test; up means stronger evidence in the stratified test. Orange: significant only in the ordinary test. Blue: still significant after removing the time effect.*

### 4. Evaluate the model in the most realistic way

![Three ways of evaluating](figures/fig5_model_protocols.png)

*AUC under three ways of evaluating: A random split (it sees the future), B time split (train once), C rolling retraining (closest to reality). Blue: logistic regression. Orange: random forest. Green: LightGBM. Vertical lines: 95% confidence intervals.*

Rolling retraining: after every 50 new units, retrain on all earlier data and predict the next 50.

![Share inspected and defects caught](figures/fig6_inspection_gain.png)

*Share of defects caught against share of products inspected. Blue: sensors plus recent defects. Orange: sensors only. Dashed: random checks. Green dots: the simple rule "after a defect, also inspect the next k units".*

After adding 3 features that say whether there was a defect recently, the AUC of logistic regression went from 0.61 to 0.68. LightGBM (0.63) and random forest (0.57) did not make good use of them: there are so many sensors that the new features were drowned out, while the logistic regression pipeline first picks the most useful features.

The simple rule "after one defect, also inspect the next 3 units" is not bad either: it inspects 10.9% and catches 28.9%. A factory that does not want to maintain a model can start with this rule.

## Architecture

```mermaid
flowchart LR
    A[Raw CSV<br/>1,567 units × 590 sensors] --> B[Cleaning<br/>fix dates, drop useless sensors]
    B --> C[(DuckDB<br/>star schema)]
    C --> D[10 SQL queries]
    B --> E[Statistical tests<br/>ordinary + stratified]
    E --> F[SPC control charts]
    B --> G[Models<br/>three ways of evaluating]
    E --> H[Cross-check in R]
    D & F & G --> I[Figures + Power BI dashboard]
```

## How to run

You need Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python run_all.py        # run the whole pipeline, about 4–6 minutes
pytest                   # 40 tests
Rscript r/crosscheck.R   # optional: check the statistics again in R
```

On a Mac, if LightGBM cannot find `libomp`, run `brew install libomp`.

## Files

| Location | Content |
|---|---|
| `config.py` | All settings |
| `src/step1` – `step9` | 9 steps, one job per file |
| `src/spc.py`, `src/stats_utils.py` | Control chart and statistics formulas, all tested |
| `tests/` | 40 tests. I broke the rules on purpose in 18 places to check them: at first they caught only 3, and after adding tests they catch all of them |
| `sql/schema.sql` | Star schema: 2 fact tables, 2 dimension tables |
| `sql/analysis.sql` | 10 business questions (CTEs, window functions, consecutive-streak problems) |
| `r/crosscheck.R` | Recomputes the tests for 446 sensors and the control limits in R |
| `powerbi/` | `fab_yield.xlsx` (5 tables), `all_measures.dax` (26 measures you can paste at once), a theme, and reference answers to check the numbers |
| `outputs/`, `figures/` | Results and charts |

## Limitations

- The sensors are anonymous, so we do not know what S059 measures. The results are only clues that a process engineer would need to confirm.
- The 5 sensors left after removing the time effect all have a corrected p-value of 0.045, barely under the line. New data is needed to verify them.
- There are only 45 defective units in the test period, so the confidence interval of the AUC is wide (0.59–0.77). The three models were also compared on the same data, so the best score is a little optimistic.
- The "recent defect" features assume that the result of the previous unit is known at once. If results arrive 5 units late, AUC falls back to 0.62, almost no gain.
- The data has no specification limits, so Cpk was not calculated; only the function and its tests are provided.
- The costs (10 per inspection, 200 per missed defect) are example numbers.

## Data source

SECOM dataset, McCann & Johnston (2008), UCI Machine Learning Repository, DOI: [10.24432/C54305](https://doi.org/10.24432/C54305), license CC BY 4.0. The repository holds the CSV version that circulates online, with its date errors left in; `src/step2_clean.py` fixes them.

## Author

Wang Yinuo · [GitHub](https://github.com/YinuoWang-CS) · [LinkedIn](https://www.linkedin.com/in/wangyenak)
