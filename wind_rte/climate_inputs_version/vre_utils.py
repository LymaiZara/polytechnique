"""Shared tools for the VRE notebooks (set-up, ridge, lasso, wind speed, electricity demand, conclusion)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

# Settings -------------------------------------------------------

TRAIN_YEARS = slice('2014', '2017')
TEST_YEARS = slice('2018', '2018')

VARIABLES = ['height_500', 'meridional_wind', 'surface_density',
             'surface_downward_radiation', 'surface_specific_humidity',
             'surface_temperature', 'upper_meridional_wind',
             'upper_zonal_wind', 'zonal_wind']

# The data folders are next to the notebooks, or in the parent folder
ROOT = Path.cwd().parent if Path('../energy_france').exists() else Path('.')
PREPARED_DIR = ROOT / 'prepared_data'
RESULTS_DIR = ROOT / 'results'

BLUE, ORANGE, GREY = '#257de0', '#f47230', '#666666'


# Reading and editing of data ------------------------------------------------

def find_data_dirs():
    """Return (energy folder, climate folder), locally or on Google Colab."""
    drive_dirs = [Path('/content/drive/MyDrive/Colab Notebooks/project_VRE/data'),
                  Path('/content/drive/MyDrive/project_VRE/data')]
    candidates = [(ROOT / 'energy_france', ROOT / 'climate_france')]
    candidates += [(d, d) for d in drive_dirs]
    for energy_dir, climate_dir in candidates:
        if energy_dir.exists() and climate_dir.exists():
            return energy_dir, climate_dir
    raise FileNotFoundError(
        'Data not found. Locally, energy_france and climate_france must be next to the '
        'notebook or in the parent folder. On Colab, check that Drive is mounted.')


def load_nc(filepath):
    """Read a NetCDF file into memory.

    On Windows, the netCDF4 C library cannot open paths with accented
    characters, so we read the bytes with Python first.
    """
    # Imported here because only the set-up notebook needs these libraries
    import netCDF4
    import xarray as xr
    with open(filepath, 'rb') as f:
        nc = netCDF4.Dataset('inmemory.nc', mode='r', memory=f.read())
    ds = xr.open_dataset(xr.backends.NetCDF4DataStore(nc)).load()
    nc.close()
    return ds


def save_table(df, directory, name):
    """Write a table to <directory>/<name>.csv, creating the folder if needed."""
    directory.mkdir(exist_ok=True)
    df.to_csv(directory / f'{name}.csv', encoding='utf-8')


def load_table(directory, name, dates=False):
    """Read a table written by save_table."""
    path = directory / f'{name}.csv'
    if not path.exists():
        raise FileNotFoundError(f'{path} is missing: run the notebook that creates it first '
                                '(set-up, then ridge and lasso).')
    return pd.read_csv(path, index_col=0, parse_dates=dates, encoding='utf-8')


def load_train_test():
    """Return X_train, y_train, X_test, y_test (raw monthly data)."""
    X = load_table(PREPARED_DIR, 'climate_monthly', dates=True)
    y = load_table(PREPARED_DIR, 'capacity_factor_wind', dates=True)
    return (X.loc[TRAIN_YEARS], y.loc[TRAIN_YEARS],
            X.loc[TEST_YEARS], y.loc[TEST_YEARS])


# Seasonal cycle ------------------------------------------------------------

def seasonal_cycle(df):
    """Mean of each calendar month (index 1 to 12)."""
    return df.groupby(df.index.month).mean()


def cycle_on_dates(cycle, dates):
    """Repeat a 12-month cycle along a series of dates."""
    return cycle.loc[dates.month].set_index(dates)


def remove_cycle(df, cycle):
    """Subtract a cycle, which must have been computed on training data only."""
    return df - cycle_on_dates(cycle, df.index)


# Models ----------------------------------------------------------------------

def evaluate_linear(X_train, y_train, X_test, y_test):
    """Fit an ordinary linear regression; return test and training predictions, and scores."""
    model = LinearRegression().fit(X_train, y_train)
    pred_test = pd.DataFrame(model.predict(X_test), index=X_test.index, columns=y_test.columns)
    pred_train = pd.DataFrame(model.predict(X_train), index=X_train.index, columns=y_train.columns)
    scores = {'train_r2': r2_score(y_train, pred_train), 'test_r2': r2_score(y_test, pred_test)}
    print(f"train R2 = {scores['train_r2']:.4f}   test R2 = {scores['test_r2']:.4f}")
    return pred_test, pred_train, scores


class Preprocessor:
    """Optional deseasonalization, then scaling, both learned on training data only."""

    def __init__(self, deseasonalize):
        self.deseasonalize = deseasonalize

    def fit(self, X, y):
        self.x_cycle, self.y_cycle = seasonal_cycle(X), seasonal_cycle(y)
        self.scaler = StandardScaler().fit(self._anomaly(X, self.x_cycle))
        return self

    def _anomaly(self, df, cycle):
        return remove_cycle(df, cycle) if self.deseasonalize else df

    def inputs(self, X):
        return self.scaler.transform(self._anomaly(X, self.x_cycle))

    def target(self, y):
        return self._anomaly(y, self.y_cycle)

    def to_capacity_factor(self, pred):
        """Add the cycle back, to return to actual capacity factors."""
        if self.deseasonalize:
            return pred + cycle_on_dates(self.y_cycle, pred.index)
        return pred


def cross_validate(model, alphas, X, y, deseasonalize):
    """Leave-one-year-out cross-validation of a regularized model.

    For each alpha, every year is predicted by a model trained on the other
    years, with the cycle and the scaling learned on those other years. R2 is
    then computed once on all the held-out months together, because 12 months
    are too few for a stable score per fold.
    """
    years = X.index.year
    truth, predictions = [], {alpha: [] for alpha in alphas}
    for year in np.unique(years):
        train, held_out = years != year, years == year
        prep = Preprocessor(deseasonalize).fit(X[train], y[train])
        X_fit, y_fit = prep.inputs(X[train]), prep.target(y[train])
        X_val = prep.inputs(X[held_out])
        truth.append(prep.target(y[held_out]))
        for alpha in alphas:
            fitted = clone(model).set_params(alpha=alpha).fit(X_fit, y_fit)
            predictions[alpha].append(fitted.predict(X_val))
    truth = pd.concat(truth)
    return pd.Series({alpha: r2_score(truth, np.vstack(p)) for alpha, p in predictions.items()},
                     name='cv_r2')


def fit_and_score(name, model, alphas, X_train, y_train, X_test, y_test, deseasonalize):
    """Choose alpha by cross-validation, refit on all training years, score once on the test year."""
    cv_scores = cross_validate(model, alphas, X_train, y_train, deseasonalize)
    best_alpha = cv_scores.idxmax()
    if best_alpha in (min(alphas), max(alphas)):
        print(f'Warning ({name}): best alpha is at the edge of the grid, widen the grid.')

    prep = Preprocessor(deseasonalize).fit(X_train, y_train)
    fitted = clone(model).set_params(alpha=best_alpha).fit(prep.inputs(X_train), prep.target(y_train))

    def predict(X):
        return pd.DataFrame(fitted.predict(prep.inputs(X)), index=X.index, columns=y_train.columns)

    pred_train, pred_test = predict(X_train), predict(X_test)
    scores = {
        'model': name,
        'data': 'deseasonalized' if deseasonalize else 'raw',
        'alpha': best_alpha,
        'train_r2': r2_score(prep.target(y_train), pred_train),
        'cv_r2': cv_scores.max(),
        'test_r2': r2_score(prep.target(y_test), pred_test),
        # Same quantity for raw and deseasonalized models, so they can be compared
        'test_r2_capacity_factor': r2_score(y_test, prep.to_capacity_factor(pred_test)),
    }
    return {'scores': scores, 'cv': cv_scores, 'model': fitted, 'prep': prep,
            'pred_train': prep.to_capacity_factor(pred_train),
            'pred_test': prep.to_capacity_factor(pred_test),
            'coef': pd.DataFrame(fitted.coef_, index=y_train.columns, columns=X_train.columns)}


def variable_of(column):
    """Physical variable of a feature column, e.g. 'zonal_wind_pt_12' -> 'zonal_wind'."""
    return column.rsplit('_pt_', 1)[0]


def importance_by_variable(coef):
    """Mean absolute coefficient of each physical variable, over regions and grid points."""
    mean_abs = coef.abs().mean(axis=0)
    return mean_abs.groupby([variable_of(c) for c in coef.columns]).mean()


def scores_table(results):
    """One row per fitted model."""
    return pd.DataFrame([r['scores'] for r in results]).set_index('model')


# Plots -------------------------------------------------------------------------

def clean_axes(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, color='#e4e3df', linewidth=0.8)
    ax.set_axisbelow(True)


def plot_predictions(y_train, pred_train, y_test, pred_test, title,
                     region='Auvergne-Rhône-Alpes', ylabel='Capacity factor'):
    """Observed and predicted values for one region, on training and test years."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True,
                             gridspec_kw={'width_ratios': [3, 1.3]})
    panels = [(axes[0], y_train, pred_train, 'Training years'),
              (axes[1], y_test, pred_test, 'Test year')]
    for ax, observed, predicted, label in panels:
        ax.plot(observed.index, observed[region], 'o-', color=BLUE, lw=2, ms=5, label='Observed')
        ax.plot(predicted.index, predicted[region], 's--', color=ORANGE, lw=2, ms=4, label='Predicted')
        ax.set_title(label, fontsize=10)
        ax.tick_params(axis='x', rotation=45)
        clean_axes(ax)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False)
    fig.suptitle(f'{title} - {region}')
    fig.tight_layout()
    plt.show()


def plot_validation(results, title):
    """Cross-validated R2 against alpha, for raw and deseasonalized data."""
    fig, ax = plt.subplots(figsize=(8, 4))
    styles = {'raw': (BLUE, '-'), 'deseasonalized': (ORANGE, '--')}
    for result in results:
        kind, cv = result['scores']['data'], result['cv']
        color, line = styles[kind]
        ax.plot(cv.index, cv, line, color=color, lw=2, label=kind.capitalize())
        ax.plot(cv.idxmax(), cv.max(), 'o', color=color, ms=9, mec='white', mew=2)
    # Very poor scores at small alpha would otherwise flatten the curves
    lowest = min(r['cv'].min() for r in results)
    ax.set_ylim(bottom=max(lowest - 0.05, -0.5))
    ax.set_xscale('log')
    ax.set_xlabel('Alpha (regularization strength)')
    ax.set_ylabel('Cross-validated R2')
    ax.set_title(f'{title} (dot = chosen alpha)')
    ax.legend(frameon=False)
    clean_axes(ax)
    fig.tight_layout()
    plt.show()


def plot_coefficient_paths(model, alphas, X, y, results, title):
    """Mean |coefficient| of each physical variable against alpha, one panel per variable."""
    variables = list(dict.fromkeys(variable_of(c) for c in X.columns))
    if len(variables) == 1:
        fig, axes = plt.subplots(figsize=(8, 4), squeeze=False)
    else:
        fig, axes = plt.subplots(int(np.ceil(len(variables) / 3)), 3, figsize=(12, 8), sharex=True, sharey=True)
    styles = {'raw': (BLUE, '-'), 'deseasonalized': (ORANGE, '--')}
    for result in results:
        prep, kind = result['prep'], result['scores']['data']
        color, line = styles[kind]
        X_fit, y_fit = prep.inputs(X), prep.target(y)
        path = pd.DataFrame({
            alpha: importance_by_variable(pd.DataFrame(
                clone(model).set_params(alpha=alpha).fit(X_fit, y_fit).coef_, columns=X.columns))
            for alpha in alphas}).T
        for ax, variable in zip(axes.flat, variables):
            ax.plot(path.index, path[variable], line, color=color, lw=2, label=kind.capitalize())
            ax.axvline(result['scores']['alpha'], color=color, ls=':', lw=1)
    for ax, variable in zip(axes.flat, variables):
        ax.set_title(variable.replace('_', ' '), fontsize=10)
        ax.set_xscale('log')
        clean_axes(ax)
    axes[0, 0].legend(frameon=False)
    fig.supxlabel('Alpha (dotted line = chosen alpha)')
    fig.supylabel('Mean |coefficient|')
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


# Electricity demand and wind energy ---------------------------------------------

def predict_capacity_factor(result, X):
    """Predict capacity factors for new months with a model returned by fit_and_score."""
    regions = result['coef'].index
    pred = pd.DataFrame(result['model'].predict(result['prep'].inputs(X)), index=X.index, columns=regions)
    return result['prep'].to_capacity_factor(pred)


def hours_in_month(dates):
    """Number of hours in each month, as a series indexed by date."""
    return pd.Series(dates.days_in_month * 24, index=dates)


def yearly_capacity_factor(capacity_factor):
    """Mean capacity factor of each region, weighted by the hours in each month."""
    hours = hours_in_month(capacity_factor.index)
    return capacity_factor.mul(hours, axis=0).sum() / hours.sum()


def load_monthly_demand(energy_dir):
    """Monthly electricity demand per region, in GWh.

    The hourly values of the file are the sum of two half-hourly powers in MW.
    They are divided by 2 to get the energy of each hour in MWh.
    """
    hourly = pd.read_csv(energy_dir / 'reseaux_energies_demand_demand.csv', index_col=0, parse_dates=True)
    hourly.index = hourly.index.tz_localize(None)
    return hourly.resample('MS').sum() / 2 / 1000


def load_wind_capacity(energy_dir, dates):
    """Installed wind capacity per region in the middle of each month, in MW.

    The file gives the capacity on 31 December. Between two dates, the growth
    is assumed to be steady.
    """
    december = pd.read_csv(energy_dir / 'wind_capacity.csv', index_col='year', encoding='utf-8')
    rows = []
    for date in dates:
        start, end = december.loc[date.year - 1], december.loc[date.year]
        rows.append(start + (end - start) * (date.month - 0.5) / 12)
    return pd.DataFrame(rows, index=dates)


def wind_energy(capacity_factor, capacity):
    """Monthly wind energy in GWh: capacity factor x capacity (MW) x hours / 1000."""
    hours = hours_in_month(capacity_factor.index)
    return (capacity_factor * capacity[capacity_factor.columns]).mul(hours, axis=0) / 1000


def plot_by_region(series, ylabel, title):
    """One small chart per region. `series` maps a label to (table, color, line style)."""
    regions = next(iter(series.values()))[0].columns
    fig, axes = plt.subplots(3, 4, figsize=(13, 8), sharex=True, sharey=True)
    for ax, region in zip(axes.flat, regions):
        for label, (table, color, style) in series.items():
            ax.plot(table.index, table[region], style, color=color, lw=1.8, label=label)
        ax.set_title(region, fontsize=10)
        ax.tick_params(axis='x', rotation=45)
        clean_axes(ax)
    # Set once all regions are drawn, because the y axis is shared
    axes[0, 0].set_ylim(bottom=0)
    if len(series) > 1:
        fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, ncol=len(series), loc='lower center')
    fig.supylabel(ylabel)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.04 if len(series) > 1 else 0, 1, 1))
    plt.show()


def plot_region_map(values, energy_dir, title, label):
    """Map of a share (0 to 1) per region. Regions without a value are grey."""
    import json
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as Outline

    with open(energy_dir / 'region_borders.geojson', encoding='utf-8') as f:
        borders = json.load(f)['features']
    blues = LinearSegmentedColormap.from_list('blues', ['#e6f1fe', '#84b9f3', '#257de0', '#0e3d7e'])
    norm = Normalize(0, values.max())

    fig, ax = plt.subplots(figsize=(8.5, 8))
    for feature in borders:
        region = feature['properties']['region']
        polygons = feature['geometry']['coordinates']
        if feature['geometry']['type'] == 'Polygon':
            polygons = [polygons]
        known = region in values.index
        color = blues(norm(values[region])) if known else '#e7e7e7'
        for rings in polygons:
            outline = Outline.make_compound_path(*[Outline(np.array(r)[:, :2], closed=True) for r in rings])
            ax.add_patch(PathPatch(outline, facecolor=color, edgecolor='white', lw=1.2))
        # Label at the center of mass of the largest polygon
        centers = []
        for rings in polygons:
            x, y = np.array(rings[0])[:, 0], np.array(rings[0])[:, 1]
            x0, y0 = x.mean(), y.mean()
            x, y = x - x0, y - y0
            cross = x[:-1] * y[1:] - x[1:] * y[:-1]
            area = cross.sum() / 2
            centers.append((abs(area), x0 + ((x[:-1] + x[1:]) * cross).sum() / (6 * area),
                            y0 + ((y[:-1] + y[1:]) * cross).sum() / (6 * area)))
        _, cx, cy = max(centers)
        dark = known and norm(values[region]) > 0.5
        name = region.replace("Provence-Alpes-Côte d'Azur", 'PACA').replace('-', '-\n', 1).replace('de la', 'de\nla')
        text = f'{name}\n{values[region]:.1%}' if known else f'{name}\nno data'
        ax.text(cx, cy, text, ha='center', va='center', fontsize=8, color='white' if dark else '#191919')
    ax.autoscale_view()
    ax.set_aspect(1 / np.cos(np.radians(46.5)))
    ax.axis('off')
    ax.set_title(title)
    bar = fig.colorbar(ScalarMappable(norm, blues), ax=ax, shrink=0.5, format=lambda v, _: f'{v:.0%}')
    bar.set_label(label)
    bar.outline.set_visible(False)
    fig.tight_layout()
    plt.show()
