## Modeling project: prediction of wind capacity factor across French regions using 9 climate inputs

### 1. Content
#### 1.1. `climate_inputs_version`

>- **1_set-up_data.ipynb:** loading of data, deseasonalization of data
>- **2_ridge_validation.ipynb** `Ridge` regression using 9 climate inputs, computation of coefficients for physical variables, cross-validation and fit of `alpha` on raw and deseasonalized data, $R^2$ scoring method
>- **3_lasso_validation.ipynb** `Lasso` and `MultiTaskLasso` regression using 9 climate inputs, computation of coefficients for physical variables, cross-validation and fit of `alpha` on raw and deseasonalized data, $R^2$ scoring method
>- **4_ridge_wind_speed.ipynb:** `Ridge` regression using only wind speed as input, cross-validation and fit of `alpha` on raw and deseasonalized data, $R^2$ scoring method
>- **5_electricity_demand.ipynb:** proportion of electricity demand supplied by wind energy per French regions
>- **6_conclusion_approach.ipynb:** discussion on choice of model, limitations, and potential next steps
>- **vre_utils.py:** definition of functions used in above-cited notebooks
 
#### 1.2. `prepared_data`

>- **capacity_factor_wind.csv**: monthly mean resample of wind capacity factor
>- **climate_monthly.csv**: monthly mean resample of climate inputs
>- **grid_points.csv**: stacked_dimension and (lat, lon) of grid points across French regions

#### 1.3. `results`
>- **coefficients_ridge_deseasonalized.csv:**
>- *coefficients_ridge_raw.csv*
>- *importance_ridge.csv*
>- *predictions_ridge.csv*
>- *scores_lasso.csv*
>- *scores_ridge.csv*
>- *scores_ridge_wind_speed.csv*
>- *scores_toy.csv*
>- *selected_features_lasso.csv*
>- *selection_stability_lasso.csv*
>- *wind_share_of_demand_2018.csv*

**Authors**: Nouma Belka$\¨i$a, Dupont H$\'e$l$\`e$ne
