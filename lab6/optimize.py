"""Золотое сечение и сравнение градиентных методов по лекции 6."""

import csv
import json
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from typing import Callable

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
X = np.array([0.03, 0.19, 0.34, 0.46, 0.78, 0.81, 1.08, 1.18, 1.39, 1.60, 1.65, 1.90])
Y = np.array([0.67, 0.85, 1.05, 1.00, 1.40, 1.50, 1.30, 1.54, 1.55, 1.68, 1.73, 1.60])
EPOCHS = 1200
SEEDS = (2026, 2027, 2028)
BATCH_SIZES = (2, 4, 6)
PENALTIES = (0.0, 0.15)
OPTIMIZERS = ("GD", "SGD", "Nesterov", "Adam")
INITIAL_RATES = {"GD": 0.008, "SGD": 0.006, "Nesterov": 0.006, "Adam": 0.015}
BETA, GAMMA, ADAM_EPSILON = 0.9, 0.999, 1e-8
FD_STEP = 1e-5


def objective_1d(z):
    return 1 - 0.5 * np.exp(-10 * (z - 0.65)**2) - 0.45 * np.exp(-50 * (z - 0.35)**2)


def derivative_1d(z):
    return (10 * (z - 0.65) * np.exp(-10 * (z - 0.65)**2)
            + 45 * (z - 0.35) * np.exp(-50 * (z - 0.35)**2))


def golden_section(function, a, b, tolerance=1e-12):
    ratio = (sqrt(5) - 1) / 2
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = function(c), function(d)
    iterations = 0
    while b - a > tolerance:
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = function(c)
        else:
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = function(d)
        iterations += 1
    return (a + b) / 2, b - a, iterations


def bisect_stationary(left, right):
    left_sign = np.sign(derivative_1d(left))
    assert left_sign != np.sign(derivative_1d(right))
    while right - left > 1e-14:
        middle = (left + right) / 2
        sign = np.sign(derivative_1d(middle))
        if sign == 0:
            return middle
        if sign == left_sign:
            left = middle
        else:
            right = middle
    return (left + right) / 2


def find_minimum():
    # Критические точки логарифма отношения двух слагаемых f′ с разными знаками.
    roots = np.roots([80, -18, -1.8, 0.3])
    breaks = [0.35] + sorted(0.35 + root.real for root in roots
                             if abs(root.imag) < 1e-12 and 0 < root.real < 0.3) + [0.65]
    assert len(breaks) == 4
    signs = [int(np.sign(derivative_1d(point))) for point in breaks]
    assert signs == [-1, 1, 1, 1]
    a, b = breaks[0], breaks[-1]
    stationary = bisect_stationary(breaks[0], breaks[1])
    z, final_width, steps = golden_section(objective_1d, a, b)
    assert abs(z - stationary) < 1e-7
    return {
        "log_ratio_monotonicity_brackets": breaks, "f_prime_signs_at_brackets": signs,
        "interval": [a, b], "z_golden": z, "f": float(objective_1d(z)),
        "z_stationary": stationary, "abs_z_difference": abs(z - stationary),
        "contractions": steps, "final_width": final_width,
    }


@dataclass(frozen=True)
class Model:
    name: str
    predict: Callable[[np.ndarray, np.ndarray], np.ndarray]
    parameters: tuple[str, ...]
    initial: tuple[float, ...]
    weight_mask: tuple[int, ...]


def linear(theta, x):
    return theta[..., 0, None] * x + theta[..., 1, None]


def quadratic(theta, x):
    return (theta[..., 0, None] * x + theta[..., 1, None]) * x + theta[..., 2, None]


def relu_network(theta, x):
    w11, b11, w12, b12, w21, w22, b21 = np.moveaxis(theta, -1, 0)[..., None]
    h1 = np.maximum(w11 * x + b11, 0)
    h2 = np.maximum(w12 * x + b12, 0)
    return np.maximum(w21 * h1 + w22 * h2 + b21, 0)


MODELS = (
    Model("linear", linear, ("w1", "b1"), (0.0, 0.0), (1, 0)),
    Model("quadratic", quadratic, ("w1", "w2", "b1"), (0.0, 0.0, 0.0), (1, 1, 0)),
    Model("relu", relu_network, ("w11", "b11", "w12", "b12", "w21", "w22", "b21"),
          (1.0, -0.10, 1.0, -1.05, 0.70, -0.35, 0.65), (1, 0, 1, 0, 1, 1, 0)),
)


def loss(model, theta, x, y, penalty):
    squared_errors = (model.predict(theta, x) - y)**2
    sse = (len(Y) / len(y)) * squared_errors.sum(axis=-1)
    if penalty:
        sse = sse + penalty * (theta**2 * model.weight_mask).sum(axis=-1)
    return sse


def numerical_gradient(model, theta, directions, x, y, penalty):
    h = FD_STEP * np.maximum(1, np.abs(theta))
    perturbed = theta + directions * h
    losses = loss(model, perturbed, x, y, penalty)
    n = len(theta)
    return (losses[:n] - losses[n:]) / (2 * h)


def train(model, method, batch, penalty, seed):
    rng = np.random.default_rng(seed)
    theta = np.array(model.initial, dtype=float)
    identity = np.eye(len(theta))
    directions = np.vstack((identity, -identity))
    order = np.arange(len(Y))
    moment, second = np.zeros_like(theta), np.zeros_like(theta)
    history = np.empty(EPOCHS + 1)
    history[0] = loss(model, theta, X, Y, penalty)
    steps = 0
    for epoch in range(EPOCHS):
        eta = INITIAL_RATES[method]
        if batch != len(Y):
            order = rng.permutation(len(Y))
            eta /= (1 + epoch / 80)**0.6
        for start in range(0, len(Y), batch):
            rows = order[start:start + batch]
            where = theta - eta * BETA * moment if method == "Nesterov" else theta
            g = numerical_gradient(model, where, directions, X[rows], Y[rows], penalty)
            steps += 1
            if method == "Nesterov":
                moment = BETA * moment + (1 - BETA) * g
                g = moment
            elif method == "Adam":
                moment = BETA * moment + (1 - BETA) * g
                second = GAMMA * second + (1 - GAMMA) * g**2
                corrected_m = moment / (1 - BETA**steps)
                corrected_v = second / (1 - GAMMA**steps)
                g = corrected_m / (np.sqrt(corrected_v) + ADAM_EPSILON)
            theta -= eta * g
        history[epoch + 1] = loss(model, theta, X, Y, penalty)
    if not np.isfinite(history).all():
        raise FloatingPointError(f"Расходится обучение: {model.name}, {method}, {batch}, {penalty}.")
    return theta, history, steps


def convex_reference(model, penalty):
    columns = (X, np.ones_like(X)) if model.name == "linear" else (X**2, X, np.ones_like(X))
    design = np.column_stack(columns)
    augmented = np.vstack((design, np.diag(np.sqrt(penalty * np.array(model.weight_mask)))))
    target = np.r_[Y, np.zeros(len(model.initial))]
    return np.linalg.lstsq(augmented, target, rcond=None)[0]


def check_gradient():
    # Независимые производные в гладкой точке и на неполном батче.
    errors = []
    for model in MODELS:
        theta = np.array(model.initial)
        x, y = X[::2], Y[::2]
        if model.name == "linear":
            design = np.column_stack((x, np.ones_like(x)))
        elif model.name == "quadratic":
            design = np.column_stack((x**2, x, np.ones_like(x)))
        else:
            h1, h2 = x * theta[0] + theta[1], x * theta[2] + theta[3]
            a1, a2 = h1 > 0, h2 > 0
            outer = theta[4] * np.maximum(h1, 0) + theta[5] * np.maximum(h2, 0) + theta[6]
            design = np.column_stack((theta[4] * a1 * x, theta[4] * a1,
                                      theta[5] * a2 * x, theta[5] * a2,
                                      np.maximum(h1, 0), np.maximum(h2, 0),
                                      np.ones_like(x))) * (outer[:, None] > 0)
        identity = np.eye(len(theta))
        numerical = numerical_gradient(model, theta, np.vstack((identity, -identity)),
                                       x, y, PENALTIES[1])
        exact = 2 * len(Y) / len(y) * (design.T @ (model.predict(theta, x) - y))
        exact += 2 * PENALTIES[1] * np.array(model.weight_mask) * theta
        np.testing.assert_allclose(numerical, exact, rtol=0, atol=1e-8)
        errors.append(float(np.max(np.abs(numerical - exact))))
    return max(errors)


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def plot_minimum(minimum, figures):
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), layout="constrained")
    for axis, bounds, title in zip(axes, ((0, 1), (0.31, 0.68)),
                                   ("График функции", "Отрезок поиска")):
        z = np.linspace(*bounds, 800)
        axis.plot(z, objective_1d(z), color="#244d79", linewidth=1.8)
        axis.set(xlabel="z", ylabel="f(z)", title=title)
        axis.grid(alpha=0.24)
        axis.plot(minimum["z_golden"], minimum["f"], "o", color="#a4471e")
    axes[1].annotate("Глобальный минимум", (minimum["z_golden"], minimum["f"]),
                     xytext=(2, -15), textcoords="offset points", fontsize=9, ha="center",
                     va="top",
                     arrowprops={"arrowstyle": "-", "color": "#a4471e"})
    axes[1].axvspan(*minimum["interval"], color="#244d79", alpha=0.06)
    axes[1].set_ylim(0.30, 0.52)
    figure.savefig(figures / "minimum.png", dpi=165)
    plt.close(figure)


def plot_models(representatives, figures):
    colors = dict(zip(OPTIMIZERS, ("#244d79", "#24806a", "#a4471e", "#784995")))
    styles = dict(zip(OPTIMIZERS, ("-", "--", "-.", ":")))
    labels = {"GD": "Полный ГС", "SGD": "СГС", "Nesterov": "Нестеров", "Adam": "Adam"}
    titles = {"linear": "Линейная", "quadratic": "Квадратичная", "relu": "Перцептрон ReLU"}
    x_grid = np.linspace(X.min(), X.max(), 420)
    fits, axes = plt.subplots(2, 3, figsize=(12.2, 6.35), layout="constrained")
    history, traces = plt.subplots(2, 3, figsize=(12.2, 6.35), layout="constrained")
    for row, penalty in enumerate(PENALTIES):
        for col, model in enumerate(MODELS):
            a, b = axes[row, col], traces[row, col]
            for method in OPTIMIZERS:
                weights, curve, _ = representatives[model.name, penalty, method]
                a.plot(x_grid, model.predict(weights, x_grid), styles[method],
                       color=colors[method], linewidth=1.7, label=labels[method])
                b.semilogy(curve, styles[method], color=colors[method],
                           linewidth=1.45, label=labels[method])
            a.scatter(X, Y, c="#242b33", edgecolors="white", linewidths=0.4, s=28,
                      label="Данные", zorder=4)
            name = f"{titles[model.name]}, λ={penalty:g}"
            a.set(title=name, xlabel="x", ylabel="y", ylim=(0.60, 1.85))
            b.set(title=name, xlabel="Эпохи", ylabel="SSE + λ‖w‖²")
            for axis in (a, b):
                axis.grid(alpha=0.21)
    axes[0, 0].legend(loc="lower right", fontsize=8)
    traces[0, 0].legend(loc="upper right", fontsize=8)
    fits.suptitle("Оценённые зависимости (размер минибатча 4)")
    history.suptitle("Целевая функция по эпохам (размер минибатча 4)")
    fits.savefig(figures / "fits.png", dpi=165)
    history.savefig(figures / "convergence.png", dpi=165)
    plt.close(fits)
    plt.close(history)


def run():
    minimum = find_minimum()
    gradient_error = check_gradient()
    results = ROOT / "results"
    figures = ROOT / "figures"
    results.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    replicates, summary, references = [], [], []
    representatives = {}
    for model in MODELS:
        for penalty in PENALTIES:
            baseline = None
            if model.name != "relu":
                theta = convex_reference(model, penalty)
                baseline = float(loss(model, theta, X, Y, penalty))
                references.append({
                    "model": model.name, "lambda": penalty, "objective": baseline,
                    "parameters": dict(zip(model.parameters, theta.tolist())),
                })
            for method in OPTIMIZERS:
                batches = (len(Y),) if method == "GD" else BATCH_SIZES
                for batch in batches:
                    group = []
                    seeds = SEEDS[:1] if method == "GD" else SEEDS
                    for seed in seeds:
                        theta, curve, steps = train(model, method, batch, penalty, seed)
                        sse = float(loss(model, theta, X, Y, 0))
                        weight_norm = float(np.sqrt((theta**2 * model.weight_mask).sum()))
                        if baseline is not None:
                            assert curve[-1] >= baseline - 1e-10
                            if method == "GD":
                                assert curve[-1] - baseline < 1e-4
                        group.append((sse, curve[-1], weight_norm, curve[25]))
                        replicates.append({
                            "model": model.name, "lambda": penalty, "method": method,
                            "batch": batch, "seed": seed, "updates": steps,
                            "sse": sse, "rmse": sqrt(sse / len(Y)), "objective": curve[-1],
                            "weight_norm": weight_norm, "objective_epoch_25": curve[25],
                            "parameters": json.dumps(dict(zip(model.parameters, theta.tolist()))),
                        })
                        if seed == SEEDS[0] and batch in (4, len(Y)):
                            representatives[model.name, penalty, method] = theta, curve, steps
                    means = np.mean(group, axis=0)
                    deviations = np.std(group, axis=0, ddof=1) if len(group) > 1 else np.zeros(4)
                    summary.append({
                        "model": model.name, "lambda": penalty, "method": method,
                        "batch": batch, "runs": len(group), "updates": steps,
                        **{name + "_mean": value for name, value in zip(
                            ("sse", "objective", "weight_norm", "objective_epoch_25"), means)},
                        **{name + "_sd": value for name, value in zip(
                            ("sse", "objective", "weight_norm", "objective_epoch_25"), deviations)},
                    })
        print(f"Готова модель {model.name}", flush=True)

    save_csv(results / "runs.csv", replicates)
    save_csv(results / "comparison.csv", summary)
    save_csv(results / "training_data.csv", [{"x": x, "y": y} for x, y in zip(X, Y)])
    for name, contents in (
        ("minimum", minimum),
        ("verification", {"finite_difference_max_abs_error": gradient_error,
                          "convex_references": references, "epochs": EPOCHS,
                          "seeds": SEEDS, "batch_sizes": BATCH_SIZES,
                          "initial_rates": INITIAL_RATES, "finite_difference_step": FD_STEP}),
    ):
        (results / f"{name}.json").write_text(
            json.dumps(contents, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    plot_minimum(minimum, figures)
    plot_models(representatives, figures)


if __name__ == "__main__":
    run()
