# What Drives the Price of a Car?

Practical Application II, Berkeley Professional Certificate in Machine Learning and Artificial Intelligence

The full analysis is in the Jupyter notebook: [what_drives_car_prices.ipynb](what_drives_car_prices.ipynb)

## Business Problem

A used car dealership wants to refine its inventory strategy by understanding which vehicle characteristics drive price. This project uses a sample of approximately 426,000 Craigslist listings from the Kaggle Used Cars dataset to identify those factors and translate them into recommendations for purchasing and pricing. The analysis follows the CRISP-DM framework.

## Approach

The raw data required substantial cleaning. Roughly 33,000 listings had a price of &#36;0 (typically "call for price" advertisements), some prices were in the billions, and some odometer readings were as high as 10 million miles. The analysis was limited to vehicles priced between &#36;1,000 and &#36;100,000, with fewer than 300,000 miles and model years from 1990 to 2021. Duplicate listings, which are common because dealers post the same vehicle in multiple regions, were also removed. Approximately 240,000 listings remained after cleaning.

The `size` column was dropped because about 72% of its values were missing. For the other categorical columns, missing values were labeled "unknown" rather than dropped, which preserved most of the data. Model year was converted to vehicle age to make the results easier to interpret.

Because price is strongly right-skewed, the models predict log(price). This also allows the results to be read as percentage changes, which is more meaningful than fixed dollar amounts when comparing a &#36;5,000 sedan with a &#36;50,000 truck.

Three regression models were compared: linear regression, Ridge, and Lasso. Each was tuned with grid search and 5-fold cross-validation and compared against a baseline that predicts the median price. RMSE on log(price) was used as the primary evaluation metric because it penalizes large errors more heavily, and large pricing errors are the most costly for a dealer.

## Results

The three models performed almost identically. Ridge regression achieved the best cross-validation score and was selected as the final model. On the held-out test set it explained approximately 78% of the variation in price, with a mean absolute error of about &#36;4,400 per vehicle, compared with &#36;10,600 for the baseline. The model is well suited to identifying the drivers of price, but it should not be used on its own to set a listing price.

![Permutation importance](images/permutation_importance.png)

## Findings

Several results confirm conventional expectations, and the model quantifies them:

- Age is the most important factor. A typical vehicle loses about 7-8% of its value per year over its first ten years.
- Mileage is the second most important factor. Beyond about 50,000 miles, each additional 10,000 miles reduces value by roughly 4%.
- Pickups and trucks list about 35% higher than comparable sedans, four-wheel drive adds about 30%, and an 8-cylinder engine adds about 25% compared with a 6-cylinder.
- Brand has a smaller effect than age and mileage. Toyota, Lexus, and the German luxury brands retain value better than Ford, while Kia, Hyundai, Nissan, Chrysler, and Mitsubishi list 15-23% lower.
- Salvage, rebuilt, or missing titles reduce price by 22-60%, and "fair" condition reduces it by about 42%.

Other results were less expected:

- Improving a vehicle from "good" to "excellent" or "like new" condition adds only about 10%, which suggests reconditioning budgets are better spent on vehicles in poor condition.
- Paint color has almost no effect on price.
- Location has a modest effect. Comparable vehicles list about 12% lower in the Northeast and Ohio than in California.

![Effect of each feature on price](images/coefficient_effects.png)

## Recommendations

- Focus inventory on vehicles approximately 3-8 years old with below-average mileage.
- Prioritize trucks, four-wheel or all-wheel drive SUVs, and V8 or diesel pickups.
- Pay less at acquisition for brands that depreciate faster.
- Avoid salvage and rebuilt titles unless they can be acquired at a significant discount.
- Direct reconditioning spending toward vehicles in the poorest condition.
- Avoid paying a premium for color, and consider sourcing inventory from lower-priced regions.

## Next Steps

The data reflects asking prices rather than final sale prices, so the findings should be validated against actual sales records. The dataset also lacks trim level, options, and accident history, and the `model` column was excluded because it contains nearly 30,000 inconsistent free-text values. Future work could standardize model names, add vehicle detail through VIN decoding, and evaluate tree-based models such as random forests or gradient boosting. Because used vehicle prices changed significantly after 2021, the model should also be retrained on current data before being used for pricing decisions.

## Repository Contents

- `what_drives_car_prices.ipynb`: complete analysis notebook
- `data/vehicles.zip`: dataset (read directly by pandas)
- `images/`: figures referenced in this README
- `requirements.txt`: Python packages required to run the notebook
