# Campus Apartment Finder: results summary

All numbers come from `python -m src.model`.

- Full output: `reports/model_results.txt`
- Model walk-through: `notebooks/rent_model.ipynb`
- Exploratory analysis: `notebooks/eda.ipynb`

**Data.**

- There are 11,977 Midwest listings with price, bedrooms, bathrooms and square footage.
- 466 of them are flagged.
- 844 are in the Chicago metro, defined as within 50 miles of downtown Chicago (41.8781, −87.6298). That covers Cook, DuPage, Kane, Lake, McHenry, Will and Kendall counties, plus a few adjoining listings in northwest Indiana and Kenosha. The earlier list of 33 named cities found only 721.
- Cleaning followed the project proposal:
  - Weekly rents were converted to monthly.
  - Rents outside $200 to $20,000 were removed.
  - Exact duplicates and reposts of the same unit were removed.
  - The full record is in `docs/data_dictionary.md`.

**Split.** 20% of rows are held out, stratified on the Chicago metro indicator. Model selection uses 5-fold cross validation on the training set.

**Features.**

- Predictors: log square footage, bedrooms, bathrooms, haversine distance from campus, amenity count, one indicator per common amenity, cats and dogs indicators, state, and a Chicago metro indicator.
- Target: log rent. Skew is 3.76 before the log transform and 0.55 after. Square footage is also logged (skew 5.30 before, 0.23 after).
- Price per square foot and cost per bedroom are engineered, as the proposal describes. They are used for comparison in the app and in the match score, but not as predictors, because both are computed from rent.

## Model comparison

Models trained excluding flagged rows. Held-out results are on 2,306 unflagged rows.

| Model | 5-fold CV RMSE | 5-fold CV MAE | 5-fold CV R² | Held-out RMSE | Held-out MAE | Held-out R² |
|---|---|---|---|---|---|---|
| Baseline (mean rent) | – | – | – | $534 | $381 | 0.00 |
| Multiple linear regression | $392 ± 28 | $252 ± 9 | 0.492 ± 0.037 | $382 | $252 | 0.487 |
| Random forest | $314 ± 54 | $175 ± 7 | 0.676 ± 0.061 | $283 | $163 | 0.720 |

The random forest beats linear regression and the baseline on every measure and every subset.

| Held-out subset | Rows | Baseline RMSE | Linear RMSE (R²) | Forest RMSE (R²) | Forest MAE |
|---|---|---|---|---|---|
| Outside Chicago metro | 2,149 | $499 | $362 (0.47) | $265 (0.72) | $157 |
| Chicago metro | 157 | $883 | $593 (0.43) | $463 (0.65) | $251 |
| Within 25 miles of campus | 117 | $1,005 | $627 (0.44) | $516 (0.62) | $276 |

**Outlier sensitivity.**

- The cross-validation RMSE spread for the forest (±$54) is wide because a few luxury units dominate whichever fold they fall in. The most extreme is a 4-bedroom, 6,000 sq ft Chicago listing at $15,000 a month.
- In the previous split that unit was in the held-out set and pushed held-out RMSE to $388.
- In this split it is in training.
- MAE is the steadier guide to typical error.

**Including vs excluding flagged rows.** On the same 2,306 unflagged held-out rows:

- Linear regression: RMSE $382 trained without flagged rows, $382 with them.
- Random forest: RMSE $283 without them, $280 with them.

The random forest wins on cross validation either way, and the conclusions do not change. See the limitations section for why this comparison is not fully even-handed.

**Chicago metro fully held out.** Here the models are trained on non-Chicago rows only and tested on all 777 unflagged Chicago rows.

| Model | RMSE | R² |
|---|---|---|
| Midwest mean baseline | $1,063 | −0.34 |
| Linear regression | $989 | −0.16 |
| Random forest | $1,042 | −0.29 |

Neither model beats a flat average there. The Chicago estimates depend on the roughly 620 Chicago listings the model sees in training.

## Error and price

The residuals show clear heteroscedasticity (`reports/figures/residuals.png`). For the random forest, mean absolute error by actual rent band is:

| Actual rent band | MAE |
|---|---|
| $369 to $720 | $112 |
| $720 to $1,415 (three middle bands) | $93 to $141 |
| $1,415 and above | $367 |

Percentage error is steadier, at 7% to 14% median. This is why the model works on log rent.

## Fair rent range

The deployed estimate is the random forest with an 80% prediction interval.

- **How the interval is built.** It comes from out-of-fold residuals, calibrated separately in five bands of predicted rent.
- **Coverage on held-out data.** On unflagged held-out rows it is 81.5% overall, and between 79.8% and 84.3% in each band of predicted rent.
- **Width.** The median width is $501, which is 50% of the estimate.
- **Where it misses.** Coverage is 73% for listings that turn out to be among the cheapest or most expensive fifth.
- **How estimates are produced.** Every listing in the app gets an out-of-fold estimate, so no listing is judged by a model that was trained on its own rent.
- **Checking a unit you describe.** The Flask app loads the serialized model (`models/random_forest.joblib`) for `/api/estimate`.

Coverage by flag status:

| Rows | Coverage of the 80% range | Rows checked |
|---|---|---|
| Unflagged, deployed out-of-fold estimates | 81.2% | 11,511 |
| Flagged, deployed out-of-fold estimates | 66.1% | 466 |
| Unflagged, held-out set (forest MAE $163) | 81.5% | 2,306 |
| Flagged, held-out set (forest MAE $207) | 62.2% | 90 |

The range is too narrow for flagged listings: it covers about two in three instead of four in five. The app already shows a data-check note on those listings. Their ranges should be read as less reliable.

Value labels across all 11,977 listings: 9,651 within, 1,173 above, 1,153 below.

## What drives rent

| Feature | Linear effect at median rent | Forest importance (held-out RMSE rise when shuffled) |
|---|---|---|
| Square footage | +$54 per 10% more space | $192 |
| Distance from campus | −$2 per 10 more miles | $134 |
| Bathrooms | +$194 per extra bathroom | $108 |
| Bedrooms (same square footage) | −$57 per extra bedroom | $38 |
| State | MN +$322 and KS −$118, relative to OH | $32 |
| Chicago metro | +$509 within 50 miles of downtown | $10 |
| Amenity count | +$82 per listed amenity | $10 |

**Size, bathrooms and location matter most.**

- Distance ranks high in the random forest but near zero in the linear model. The forest uses it as a stand-in for which metro area and part of a state a listing is in, and a straight line in miles cannot capture that.
- Read distance as "where in the Midwest", not as "closer to campus is cheaper".

**Amenities.** Individual amenity effects are small and mixed: Parking +$99, Gym +$83, AC −$94, Playground −$117. They reflect which kinds of complexes advertise which amenities, not what an amenity is worth.

**Collinearity.** VIF is below 2.3 for every numeric predictor (`notebooks/eda.ipynb`).

## Limitations

- **Data age.** The listings are from 2018 and 2019, and rents have risen substantially since. Every dollar figure, including the fair rent range, is historical. The tool is suited to comparing listings with each other, not to budgeting for the current year.
- **Coordinate resolution.**
  - There are 7,360 distinct coordinate pairs across 96,699 rows nationally.
  - Neighbouring distinct coordinates are typically about 2 miles apart (median 2.15 miles).
  - Locations therefore mark areas, not buildings. Distance from campus is used only as a coarse, banded filter and score.
  - Listings whose coordinates fall far from their stated city or state have those coordinates blanked, so they get no distance at all rather than a wrong one.
- **Midwest scope.**
  - The proposal planned a single metro area, but the Chicago metro has only about 840 usable listings. The model is therefore trained on 12 Midwest states, with state and a Chicago indicator.
  - Ohio alone is 39% of the training data.
  - With the Chicago metro held out completely, neither model beats a flat average.
- **Untested local accuracy near campus.**
  - Only 117 held-out listings fall within 25 miles of campus. On them the random forest gets MAE $276 and R² 0.62, below its Midwest-wide performance.
  - No listings from the immediate campus area have been checked against current or ground-truth rents.
  - Until they are, treat the fair rent range near campus as a rough guide.
- **Missing fields.** 50.6% of Midwest listings have no pet policy and 18.9% have no amenity list. The match score treats these as unknown, scored neutral with lower confidence, never as negatives.
- **The flagged-row comparison favours excluding flagged rows.** The shared comparison of keeping versus excluding them is scored only on unflagged held-out rows. That is the population the excluding variant was trained on.
- **"Held-out set" means different rows for each variant.**
  - The variant trained without flagged rows is evaluated on 2,306 unflagged rows.
  - The variant trained with them is evaluated on 2,396 rows, which includes 90 flagged ones.
  - Their "held-out" figures are not directly comparable. Only the shared unflagged comparison above is.
- **Prediction intervals are tuned on unflagged rows but applied to every listing.** Their coverage on flagged listings is 62% to 66%, not 80% (see the coverage table above).
- **Extreme listings.** A handful of luxury units sit far outside the model's typical range and swing RMSE depending on which split they land in. Their fair rent ranges are the least reliable in the dataset.
