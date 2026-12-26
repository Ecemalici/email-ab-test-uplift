# Email A/B test: did it work, and who should get it?

A retailer split 64,000 customers at random into three groups: a men's clothing email, a women's clothing email, or no email. This project checks the experiment, measures the effect, and then asks whether every customer should be emailed.

## Recommendation

- **Men's email: send it to everyone.** It earned an extra $0.77 per customer over two weeks and worked about equally well across customers.
- **Women's email: send it to about half the list.** The top half ranked by the model brings 80% of the extra visits.

## Did the emails work?

![Effect of each email](reports/effects.png)

| | No email | Men's email | Women's email |
|---|---|---|---|
| Visit rate | 10.6% | 18.3% | 15.1% |
| Conversion rate | 0.57% | 1.25% | 0.88% |
| Revenue per customer | $0.65 | $1.42 | $1.08 |

All six comparisons with "no email" hold after Holm correction (largest adjusted p = 0.001). The men's email also beats the women's on revenue, but that gap is less certain: $0.35, 95% interval $0.03 to $0.66.

Checks made before reading any result:

- **Sample ratio:** group sizes fit the planned equal split (p = 0.90).
- **Balance:** no difference between groups on any pre-experiment feature.
- **Power:** the test could detect a revenue change of about $0.31 per customer.

## Who should get the email?

![Uplift curves](reports/uplift.png)

A T-learner (two LightGBM models) predicts how much an email changes each customer's chance of visiting. Every customer is scored by models that did not train on them.

- **Women's email:** the model clearly beats random targeting (area 6.3, 95% interval 4.4 to 8.3). The reason is simple: visits rise by 7.3 points among past buyers of women's clothing and by only 1.1 points among everyone else. A plain rule based on that would be easier to ship.
- **Men's email:** no reliable gain from targeting (area 0.9, interval -0.7 to 2.8), so the simple policy wins.

## What did not help

Adjusting for past behaviour (CUPED) removed under 3% of the variance in visits and about 0.1% in revenue. Past spend says little about a two-week window in which about 1% of customers buy.

## Run it

```bash
pip install -r requirements.txt
python src/run.py     # a few seconds
pytest
```

The statistics are written out in [`src/stats.py`](src/stats.py) and the uplift model in [`src/uplift.py`](src/uplift.py). [Tests](tests/test_stats.py) check them against known answers, including the false positive rate. All numbers come from [`reports/metrics.json`](reports/metrics.json).

## Limits

- Uplift is modelled on visits, because purchases are too rare here. More visits need not mean proportionally more revenue.
- The intervals for uplift resample customers but do not retrain the models, so they are somewhat too narrow.
- The dataset has no email costs or unsubscribes, which a real decision would include.
- The experiment is from 2008 and covers one retailer and two weeks.

## Data

Kevin Hillstrom, [MineThatData E-Mail Analytics and Data Mining Challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) (2008). The script downloads a public copy and verifies its checksum.
