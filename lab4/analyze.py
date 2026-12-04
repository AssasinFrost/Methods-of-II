"""Обучение двухслойного перцептрона по формулам лекции 4."""

import csv
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
WIDTHS = (2, 4, 8, 16, 32)
SCHEDULES = {"constant": 0.0, "inverse_sqrt": 0.5, "inverse": 1.0}
ETA, DELTA, DECAY_SCALE, LIMIT = 0.02, 0.002, 3000, 15000
SEED = 2026


@dataclass
class Network:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: float

    def predict(self, x):
        return np.maximum(x @ self.w1 + self.b1, 0) @ self.w2 + self.b2


@dataclass
class Fit:
    network: Network
    steps: int
    stop: str
    gradient_norm: float
    last_step_size: float
    trace: list


def load_data():
    with (ROOT / "lipo.csv").open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        substance, target, *descriptors = next(reader)
        rows = list(reader)
    if target != "logP" or len(descriptors) != 24 or not substance:
        raise ValueError("Ожидаются название вещества, logP и 24 дескриптора.")
    names = [row[0].strip() for row in rows]
    values = np.array([row[1:] for row in rows], dtype=float)
    if (values.shape != (len(names), 1 + len(descriptors))
            or not np.isfinite(values).all() or not all(names)
            or len(set(names)) != len(names)):
        raise ValueError("Неожиданный формат или пропуск в lipo.csv.")
    return names, descriptors, values[:, 1:], values[:, 0]


def standardize(train, test):
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    constant = scale == 0
    scale[constant] = 1.0
    test_scaled = (test - mean) / scale
    # Эффект признака без вариации на обучении оценить нельзя.
    test_scaled[:, constant] = 0.0
    return (train - mean) / scale, test_scaled, mean, scale


def initialize(width, features, target_mean):
    rng = np.random.default_rng(SEED)
    return Network(
        rng.normal(0.0, np.sqrt(2.0 / features), size=(features, width)),
        np.zeros(width),
        rng.normal(0.0, np.sqrt(1.0 / width), size=width),
        float(target_mean),
    )


def loss_and_gradient(network, x, y):
    z = x @ network.w1 + network.b1
    hidden = np.maximum(z, 0)
    residual = hidden @ network.w2 + network.b2 - y
    output_gradient = residual / len(y)
    hidden_gradient = output_gradient[:, None] * network.w2 * (z >= 0)
    gradient = Network(
        x.T @ hidden_gradient,
        hidden_gradient.sum(axis=0),
        hidden.T @ output_gradient,
        float(output_gradient.sum()),
    )
    return float((residual @ residual) / (2 * len(y))), gradient


def gradient_norm(g):
    w1 = g.w1.ravel()
    return float(np.sqrt(w1 @ w1 + g.b1 @ g.b1 + g.w2 @ g.w2 + g.b2**2))


def train_manual(x, y, width, schedule, keep_trace=False):
    net = initialize(width, x.shape[1], y.mean())
    exponent = SCHEDULES[schedule]
    trace = []
    eta = None
    for step in range(LIMIT + 1):
        loss, g = loss_and_gradient(net, x, y)
        norm = gradient_norm(g)
        if not np.isfinite(loss) or not np.isfinite(norm):
            raise FloatingPointError(f"Расходится градиентный спуск: {width=}, {schedule=}.")
        converged = norm < DELTA
        if keep_trace and (step % 25 == 0 or converged or step == LIMIT):
            trace.append((step, loss, norm))
        if converged or step == LIMIT:
            return Fit(net, step, "gradient" if converged else "limit", norm, eta, trace)
        eta = ETA / (1 + step / DECAY_SCALE)**exponent
        net = Network(
            net.w1 - eta * g.w1, net.b1 - eta * g.b1,
            net.w2 - eta * g.w2, net.b2 - eta * g.b2,
        )


def train_library(x, y, width):
    estimator = MLPRegressor(
        hidden_layer_sizes=(width,), activation="relu", solver="sgd",
        learning_rate="constant", learning_rate_init=ETA,
        batch_size=len(y), alpha=0.0, momentum=0.0,
        nesterovs_momentum=False, shuffle=False, random_state=SEED,
        max_iter=LIMIT, tol=1e-8, n_iter_no_change=25,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        estimator.fit(x, y)
    net = Network(
        estimator.coefs_[0], estimator.intercepts_[0],
        estimator.coefs_[1].ravel(), float(estimator.intercepts_[1][0]),
    )
    np.testing.assert_allclose(net.predict(x), estimator.predict(x), rtol=0, atol=1e-12)
    _, g = loss_and_gradient(net, x, y)
    reason = "limit" if estimator.n_iter_ == LIMIT else "loss"
    return Fit(net, estimator.n_iter_, reason, gradient_norm(g), ETA, [])


def fit_ols(train, target, test):
    design = np.column_stack((np.ones(len(train)), train))
    coefficients, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    return coefficients[0] + test @ coefficients[1:], coefficients, int(rank)


def metrics(y, predicted):
    errors = predicted - y
    sse = errors @ errors
    centered = y - y.mean()
    return {
        "rmse": float(np.sqrt(sse / len(y))),
        "mae": float(np.abs(errors).mean()),
        "r2": float(1 - sse / (centered @ centered)),
    }


def check_gradient(x, y):
    # Сравнение в гладкой точке, вдали от границ активации ReLU.
    net = initialize(4, x.shape[1], y.mean())
    net.b1 = np.array([-0.15, 0.05, 0.2, 0.35])
    n = net.w1.size
    theta = np.r_[net.w1.ravel(), net.b1, net.w2, net.b2]

    def loss(values):
        model = Network(
            values[:n].reshape(net.w1.shape), values[n:n + 4],
            values[n + 4:n + 8], values[-1],
        )
        return loss_and_gradient(model, x, y)[0]

    step = 1e-6
    assert np.min(np.abs(x @ net.w1 + net.b1)) > step * max(1.0, abs(x).max())
    numeric = []
    for i in range(len(theta)):
        plus, minus = theta.copy(), theta.copy()
        plus[i] += step
        minus[i] -= step
        numeric.append((loss(plus) - loss(minus)) / (2 * step))
    _, grad = loss_and_gradient(net, x, y)
    analytical = np.r_[grad.w1.ravel(), grad.b1, grad.w2, grad.b2]
    np.testing.assert_allclose(numeric, analytical, rtol=0, atol=3e-8)
    return float(np.max(np.abs(numeric - analytical)))


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def make_plots(figure_dir, fits, y, oof, best):
    colors = {"constant": "#244d79", "inverse_sqrt": "#a24b17", "inverse": "#268060"}
    labels = {"constant": "Постоянный шаг", "inverse_sqrt": "Степень −½", "inverse": "Степень −1"}
    styles = {"constant": "-", "inverse_sqrt": "--", "inverse": "-."}
    figure, axes = plt.subplots(2, 3, figsize=(11.5, 6.3), layout="constrained")
    for width, axis in zip(WIDTHS, axes.flat):
        for schedule in SCHEDULES:
            steps, losses, _ = np.array(fits[schedule, width].trace).T
            axis.semilogy(steps, losses, styles[schedule], color=colors[schedule],
                          label=labels[schedule], linewidth=1.6)
            axis.plot(steps[-1], losses[-1], ".", color=colors[schedule])
        axis.set(title=f"Скрытый слой m = {width}", xlabel="Обновления весов",
                 ylabel="J на 82 веществах")
        axis.grid(alpha=0.23)
    axes.flat[-1].set_axis_off()
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, legend_labels, loc="center", frameon=False)
    figure.suptitle("Градиентный спуск для пяти размеров скрытого слоя")
    figure.savefig(figure_dir / "training.png", dpi=165)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(9.0, 5.2), layout="constrained")
    figure.get_layout_engine().set(w_pad=0.10, h_pad=0.13)
    model_keys = [("ols", 0), best]
    limits = [min(y.min(), *(oof[key].min() for key in model_keys)) - 0.25,
              max(y.max(), *(oof[key].max() for key in model_keys)) + 0.25]
    titles = ["Линейная регрессия", f"Перцептрон, m = {best[1]}"]
    for axis, key, title in zip(axes, model_keys, titles):
        axis.scatter(y, oof[key], color="#244d79", edgecolors="white", linewidths=0.45, s=31)
        axis.plot(limits, limits, "--", color="#6f7880", linewidth=1)
        axis.set(title=title, xlabel="Наблюдаемый logP", ylabel="Прогноз logP вне обучения",
                 xlim=limits, ylim=limits, aspect="equal")
        axis.grid(alpha=0.19)
    figure.savefig(figure_dir / "validation.png", dpi=165)
    plt.close(figure)


def run():
    names, descriptors, x, y = load_data()
    x_scaled, _, mean, scale = standardize(x, x)
    gradient_error = check_gradient(x_scaled, y)
    specs = [(method, width) for width in WIDTHS for method in (*SCHEDULES, "sklearn")]
    fits = {}
    full_predictions = {}
    oof = {key: np.full(len(y), np.nan) for key in [("ols", 0), *specs]}
    full_predictions["ols", 0], ols_weights, full_rank = fit_ols(x_scaled, y, x_scaled)

    for method, width in specs:
        fit = (train_library(x_scaled, y, width) if method == "sklearn"
               else train_manual(x_scaled, y, width, method, keep_trace=True))
        fits[method, width] = fit
        full_predictions[method, width] = fit.network.predict(x_scaled)

    folds = np.zeros(len(y), dtype=int)
    validation_ranks = []
    unique_x, groups, counts = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    splitter = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (_, test_groups) in enumerate(splitter.split(unique_x), 1):
        test = np.isin(groups, test_groups)
        train = ~test
        train_x, test_x, _, _ = standardize(x[train], x[test])
        folds[test] = fold
        oof["ols", 0][test], _, rank = fit_ols(train_x, y[train], test_x)
        validation_ranks.append(rank)
        for method, width in specs:
            fit = (train_library(train_x, y[train], width) if method == "sklearn"
                   else train_manual(train_x, y[train], width, method))
            oof[method, width][test] = fit.network.predict(test_x)
        print(f"Готов фолд {fold}/5", flush=True)

    assert all(np.isfinite(values).all() for values in oof.values())
    best = min((key for key in specs if key[0] in SCHEDULES),
               key=lambda key: metrics(y, oof[key])["rmse"])
    net = fits[best].network
    slopes = ((x_scaled @ net.w1 + net.b1 >= 0) * net.w2) @ net.w1.T
    correlations = np.corrcoef(x_scaled.T, y)[-1, :-1]
    means_by_group = np.bincount(groups, weights=y) / counts
    rmse_floor = float(np.sqrt(np.mean((y - means_by_group[groups])**2)))

    results = ROOT / "results"
    figures = ROOT / "figures"
    results.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    model_rows = []
    prediction_rows = []
    for key in [("ols", 0), *specs]:
        method, width = key
        fit = fits.get(key)
        model_rows.append({
            "method": method, "width": width,
            "parameters": (x.shape[1] + 2) * width + 1 if fit else x.shape[1] + 1,
            "updates": fit.steps if fit else "",
            "stop": fit.stop if fit else "",
            "gradient_norm": fit.gradient_norm if fit else "",
            "last_step_size": fit.last_step_size if fit else "",
            **{f"train_{k}": v for k, v in metrics(y, full_predictions[key]).items()},
            **{f"oof_{k}": v for k, v in metrics(y, oof[key]).items()},
        })
        prediction_rows.extend(
            {"method": method, "width": width, "substance": name, "fold": fold,
             "observed": observed, "fitted": fitted, "oof_prediction": predicted}
            for name, fold, observed, fitted, predicted
            in zip(names, folds, y, full_predictions[key], oof[key])
        )
    write_rows(results / "models.csv", model_rows)
    write_rows(results / "predictions.csv", prediction_rows)
    write_rows(results / "descriptors.csv", [
        {"descriptor": name, "min": float(x[:, j].min()), "max": float(x[:, j].max()),
         "mean": float(mean[j]), "sd": float(scale[j]), "nonzero": int(np.count_nonzero(x[:, j])),
         "correlation_with_logP": float(correlations[j]),
         "mlp_mean_abs_slope": float(np.abs(slopes[:, j]).mean()),
         "mlp_mean_signed_slope": float(slopes[:, j].mean()),
         "ols_standardized_slope": float(ols_weights[j + 1])}
        for j, name in enumerate(descriptors)
    ])
    weights = {
        "descriptors": descriptors, "means": mean.tolist(), "scales": scale.tolist(),
        "linear_baseline": {"coefficients": ols_weights[1:].tolist(), "intercept": ols_weights[0]},
        "networks": [
            {"method": method, "width": width, "w1": fit.network.w1.tolist(),
             "b1": fit.network.b1.tolist(), "w2": fit.network.w2.tolist(), "b2": fit.network.b2}
            for (method, width), fit in fits.items()
        ],
    }
    summary = {
        "observations": len(y), "descriptors": x.shape[1],
        "logP_min": float(y.min()), "logP_max": float(y.max()),
        "logP_mean": float(y.mean()), "logP_sd": float(y.std()),
        "distinct_descriptor_vectors": len(unique_x),
        "groups_with_repeated_vectors": int(np.count_nonzero(counts > 1)),
        "rmse_lower_bound_on_full_data": rmse_floor,
        "seed": SEED, "initial_learning_rate": ETA, "max_updates": LIMIT,
        "gradient_tolerance": DELTA, "decay_scale": DECAY_SCALE,
        "test_observations_by_fold": np.bincount(folds)[1:].tolist(),
        "ols_rank_full": full_rank, "ols_ranks_by_fold": validation_ranks,
        "gradient_check_max_error": gradient_error,
        "best_manual_by_oof_rmse": {"method": best[0], "width": best[1]},
    }
    for name, contents in [("weights", weights), ("summary", summary)]:
        (results / f"{name}.json").write_text(
            json.dumps(contents, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    make_plots(figures, fits, y, oof, best)
    print(f"Готовы расчёты для {len(y)} веществ. Лучшая ручная модель по RMSE: {best}.")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        run()
