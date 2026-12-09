# What Drives the Price of a Car?

Practical Application II for the Berkeley ML/AI certificate program.

The full analysis is in the notebook: [what_drives_car_prices.ipynb](what_drives_car_prices.ipynb)

## The problem

The goal here was to figure out what makes a used car more or less expensive, so a used car dealership could make better decisions about what to keep on the lot. I worked through it using the CRISP-DM process from the module. The data is a sample of about 426K Craigslist listings from the Kaggle used cars dataset.

## What I did

The data needed a lot of cleanup before it was usable. Almost 33K listings had a price of 0 (mostly "call for price" ads), a few had prices in the billions, and some cars had 10 million miles on them. I kept cars priced between 1,000 and 100,000 dollars with under 300K miles and model years from 1990 on. I also removed a large number of duplicate listings, since dealers tend to post the same car in multiple regions. That left about 240K cars.

Several columns had a lot of missing values. I dropped `size` because it was mostly empty. For the other categorical columns I filled the blanks with "unknown" instead of dropping the rows, because otherwise I would have lost most of the data. I also turned model year into car age, which is easier to talk about.

Prices are heavily skewed, so I modeled log(price) instead of price. This also means the results can be read as percent changes, which made more sense to me than dollar amounts since a 50K truck and a 5K sedan don't lose value the same way in dollars.

For models, I compared linear regression, Ridge, and Lasso, using grid search with 5-fold cross validation to tune them, and a simple "guess the median price" baseline to compare against. I used RMSE on log(price) as the main metric because it punishes big misses, and mispricing a car badly is what costs a dealer money.

## Results

All three models ended up very close to each other, and I went with Ridge since it had the best cross-validation score. On the test set it explained about 78% of the variation in price. The average miss was around 4,400 dollars per car, compared with about 10,600 for the baseline. That is good enough to see what drives price, but I wouldn't use it on its own to set a sticker price.

![Permutation importance](images/permutation_importance.png)

## Findings

Some of this confirms what you would expect, but the model puts numbers on it.

- Age matters the most by far. A typical car loses about 7-8% of its value per year over the first 10 years.
- Mileage is next. After about 50K miles, each additional 10K miles takes off roughly 4%.
- Trucks and pickups list about 35% higher than a comparable sedan, 4WD adds about 30%, and a V8 adds about 25% over a V6.
- Brand matters less than I expected compared with age and mileage. Toyota, Lexus, and the German brands hold value better than Ford, while Kia, Hyundai, Nissan, Chrysler, and Mitsubishi come in 15-23% lower.
- A bad title (salvage, rebuilt, or missing) cuts the price by 22-60%, and "fair" condition costs about 40%.

A few results surprised me more:

- Going from "good" to "excellent" or "like new" condition only adds about 10%. So reconditioning seems more worthwhile for the worst cars than for cars that are already decent.
- Paint color basically doesn't matter.
- Location matters a little. The same car lists about 12% lower in the Northeast and Ohio than in California.

![Effect of each feature on price](images/coefficient_effects.png)

## Recommendations for the dealership

- Focus on cars roughly 3-8 years old with lower-than-average mileage.
- Lean toward trucks, 4WD/AWD SUVs, and V8 or diesel pickups.
- Pay less up front for brands that depreciate faster.
- Stay away from salvage or rebuilt titles unless the price is really low.
- Put reconditioning money into the rough cars first.
- Don't pay extra for color, and it may be worth sourcing cars from cheaper regions.

## Next steps

These are asking prices, not what cars actually sold for, so I'd want to check the results against real sales data. The dataset is also missing details like trim level and accident history, and I left out the `model` column because it's messy free text with almost 30K different values. Cleaning that up, adding more detail (maybe by decoding VINs), and trying tree-based models would be the next things to try. Used car prices also changed a lot after 2021, so the model would need newer data before being used for real pricing.

## Files

- `what_drives_car_prices.ipynb`: the full analysis
- `data/vehicles.zip`: the dataset (pandas reads the zip directly)
- `images/`: charts used in this README
- `requirements.txt`: Python packages needed to run the notebook
