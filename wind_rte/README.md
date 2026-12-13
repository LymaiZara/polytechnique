## Modeling project: prediction of wind capacity factor across French regions using 9 climate inputs

**Goal:** build a predictive model of wind capacity factors across French regions, compare forecasts to local energy demand.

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

### 2. Data
#### 2.1. Climate data

>- **climate inputs:** geopotential_height_500, meridional_wind, surface_density, surface_downward_radiation, surface_specific_humidity, surface_temperature, upper_meridional_wind, upper_zonal_wind, zonal_wind
>- **wind_speed:** $ wind_speed = \sqrt{zonal_wind^2 + meridional_wind^2}$.
>- **data nature:** Climate variables from a global reanalysis with an hourly sampling from 2010 to 2019
>- **data source:** [climate_france.zip](https://zenodo.org/records/24462241)

#### 2.2. Energy data
>- **data nature:** Observed monthly VRE capacity factors averaged over metropolitan France regions from 2014 to 2021
>- **data source (demand, capacity_factor):** [energy_france.zip](https://zenodo.org/records/24462241)
>- **data source (installed capacity):** [RTE-parc-regional-annuel-prod-eolien-solaire](https://odre.opendatasoft.com/explore/dataset/parc-regional-annuel-prod-eolien-solaire/information/?disjunctive.region&sort=annee)

**Authors**: Nouma Belkahia, Dupont Hélène
\
**Credits**: original code was built by the authors in a single notebook; notebook break-up into 6 sub-notebooks was achieved by *Claude Anthropic*, as well as figures restructuring for a better rendering.
