Notebook project exploring and modeling global anthropogenic sulfur (SO₂) emissions from 1990 to 2022.

## Contents
- Data loading and cleaning of an emissions dataset
- Global emission totals over time
- Plots of the long-term trend
- Regression of yearly $SO_2$ emissions using yearly $CO_2$ emissions as input

## Description
1. France emissions: plot of France's recent $SO_2$ emissions
2. Emissions per biggest country contributors: plot of the world's 15 biggest $SO_2$ emittors
(2.1. Exploration of data anomalies)
3. Cumulative $SO_2$ Emissions per fuel production sector
4. Prediction of $SO_2$ emissions in the last decade, business as usual scenario: several predictors using different inputs, regression using StandardScaler, Ridge and GridSearchCV for $SO_2$ emissions prediction
5. Conversion into radiative forcing: $\Delta M_{SO_2}$ conversion into radiative forcing $RF$ using Jordan et al. 2024 radiative forcing efficiency parameter $k$.


## Data
>- Community Emissions Data System [https://zenodo.org/records/15127477]
>- Jordan et al., 2024, IMO2020 Regulations Accelerate Global Warming by up to 3 Years in UKESM1 [https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2024EF005011]
