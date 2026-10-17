"""Независимая проверка Go через NumPy/SciPy, диагностика и готовый отчёт."""
from pathlib import Path
import csv
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parent
for folder in (ROOT.parent / "lab2" / ".deps", ROOT / ".deps"):
    if folder.is_dir():
        sys.path.insert(0, str(folder))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "tmp" / "matplotlib"))

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARTICLE = "https://pmc.ncbi.nlm.nih.gov/articles/PMC8273033/"


def dump_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_input():
    with (ROOT / "lipo.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    names = [row[0] for row in rows[1:]]
    values = np.array([row[1:] for row in rows[1:]], dtype=float)
    y, predictors = values[:, 0], values[:, 1:]
    x = np.column_stack((np.ones(len(y)), predictors))
    return names, rows[0][2:], x, y


def verify(x, y, result):
    """SVD не использует ни код, ни QR-матрицы Go."""
    n, p = x.shape
    beta, _, rank, singular = np.linalg.lstsq(x, y, rcond=None)
    assert rank == p and n > p
    residuals = y - x @ beta
    df = n - p
    s2 = residuals @ residuals / df
    _, sv, vt = np.linalg.svd(x, full_matrices=False)
    gram_inv = (vt.T / sv**2) @ vt
    se = np.sqrt(s2 * np.diag(gram_inv))
    t = beta / se
    critical = stats.t.ppf((1 + result["confidence"]) / 2, df)
    coefficients = result["coefficients"]
    actual = np.array([c["estimate"] for c in coefficients])
    checks = {
        "beta": (actual, beta),
        "standard_error": ([c["standard_error"] for c in coefficients], se),
        "t": ([c["t"] for c in coefficients], t),
        "p_value": ([c["p_value"] for c in coefficients], 2 * stats.t.sf(abs(t), df)),
        "ci_lower": ([c["ci_lower"] for c in coefficients], beta - critical * se),
        "ci_upper": ([c["ci_upper"] for c in coefficients], beta + critical * se),
        "residuals": (result["residuals"], residuals),
        "fitted": (result["fitted"], x @ beta),
        "gram_inverse": (result["gram_inverse"], gram_inv),
        "leverage": (result["leverage"], np.einsum("ij,jk,ik->i", x, gram_inv, x)),
    }
    differences = {}
    for name, (got, expected) in checks.items():
        np.testing.assert_allclose(got, expected, atol=2e-9, rtol=2e-9, err_msg=name)
        differences[name] = float(np.max(np.abs(np.asarray(got) - expected)))
    np.testing.assert_allclose(result["s2"], s2, rtol=1e-12)
    sse = float(residuals @ residuals)
    sst = float(np.sum((y-y.mean())**2))
    r2 = 1-sse/sst
    for key, expected in {
        "sse": sse, "sst": sst, "s": np.sqrt(s2), "r2": r2,
        "adjusted_r2": 1-(1-r2)*(n-1)/df, "rmse": np.sqrt(sse/n),
        "mae": np.mean(abs(residuals)), "f": ((sst-sse)/(p-1))/s2,
    }.items():
        np.testing.assert_allclose(result[key], expected, rtol=1e-12, err_msg=key)
    np.testing.assert_allclose([c["standardized"] for c in coefficients[1:]],
                               beta[1:]*x[:, 1:].std(axis=0, ddof=1)/y.std(ddof=1), atol=1e-11)
    np.testing.assert_allclose(result["t_critical"], critical, rtol=1e-12)
    np.testing.assert_allclose(result["f_p_value"], stats.f.sf(result["f"], p-1, df), rtol=1e-11)
    assert result["n"] == n and result["parameters"] == p and result["df_residual"] == df
    normal_error = float(np.max(abs(x.T @ np.array(result["residuals"]))))
    assert normal_error < 1e-8
    assert abs(sum(result["leverage"]) - p) < 1e-8
    assert min(result["leverage"]) >= -1e-10 and max(result["leverage"]) <= 1+1e-10
    # Проверяем и экспортированные CSV, а не только JSON.
    with (ROOT / "results" / "coefficients.csv").open(newline="", encoding="utf-8") as stream:
        exported = list(csv.DictReader(stream))
    assert [c["name"] for c in exported] == [c["name"] for c in coefficients]
    for col in ("estimate", "standard_error", "t", "p_value", "ci_lower", "ci_upper", "standardized"):
        np.testing.assert_allclose([float(c[col]) for c in exported], [c[col] for c in coefficients], rtol=1e-13, atol=1e-13)
    with (ROOT / "results" / "residuals.csv").open(newline="", encoding="utf-8") as stream:
        exported = list(csv.DictReader(stream))
    assert len(exported) == n
    np.testing.assert_allclose([float(r["residual"]) for r in exported], residuals, atol=2e-9)
    for row, h in zip(exported, result["leverage"]):
        assert (row["loo_residual"] == "NA") == (1-h <= 1e-10)
    return dict(status="passed", reference="NumPy SVD + SciPy distributions", rank=int(rank),
                max_absolute_differences=differences, max_abs_Xt_e=normal_error,
                condition_raw=float(singular[0]/singular[-1]),
                csv_exports_verified=True,
                data_sha256=hashlib.sha256((ROOT / "lipo.csv").read_bytes()).hexdigest())


def diagnose(names, features, x, y, r):
    n, p = x.shape
    e, h = np.array(r["residuals"]), np.array(r["leverage"])
    fitted = np.array(r["fitted"])
    centered_ss = ((x[:, 1:] - x[:, 1:].mean(axis=0))**2).sum(axis=0)
    inverse = np.array(r["gram_inverse"])
    vif = centered_ss * np.diag(inverse)[1:]
    corr = np.corrcoef(x[:, 1:], rowvar=False)
    z = (x[:, 1:] - x[:, 1:].mean(axis=0)) / x[:, 1:].std(axis=0, ddof=1)
    # Тест Кёнкера: вспомогательная регрессия e_i^2 на все исходные признаки.
    square = e**2
    aux, _, auxrank, _ = np.linalg.lstsq(x, square, rcond=None)
    aux_r2 = 1 - np.sum((square-x@aux)**2) / np.sum((square-square.mean())**2)
    lm = n * aux_r2
    shapiro = stats.shapiro(e)
    # RESET: добавляем квадраты и кубы масштабированного прогноза.
    scaled = (fitted-fitted.mean()) / fitted.std()
    augmented = np.column_stack((x, scaled**2, scaled**3))
    b_reset, _, reset_rank, _ = np.linalg.lstsq(augmented, y, rcond=None)
    sse_reset = np.sum((y-augmented@b_reset)**2)
    extra = reset_rank-p
    f_reset = max(0., (r["sse"]-sse_reset)/extra / (sse_reset/(n-reset_rank)))
    valid = 1-h > 1e-10
    studentized = np.full(n, np.nan)
    cooks = np.full(n, np.nan)
    studentized[valid] = e[valid] / (r["s"]*np.sqrt(1-h[valid]))
    cooks[valid] = e[valid]**2*h[valid] / (p*r["s2"]*(1-h[valid])**2)
    importance = []
    for j, feature in enumerate(features, 1):
        c = r["coefficients"][j]
        importance.append(dict(name=feature, nonzero_count=int(np.count_nonzero(x[:, j])),
                               minimum=float(x[:, j].min()), maximum=float(x[:, j].max()),
                               standardized=c["standardized"], vif=float(vif[j-1]),
                               marginal_r2=float(np.corrcoef(x[:, j], y)[0, 1]**2),
                               partial_r2=float(c["t"]**2/(c["t"]**2+r["df_residual"])),
                               unique_delta_r2=float(c["t"]**2*(1-r["r2"])/r["df_residual"])))
    d = dict(
        shapiro=dict(statistic=float(shapiro.statistic), p_value=float(shapiro.pvalue),
                     note="Ориентировочно: МНК-остатки зависимы и имеют неодинаковые дисперсии."),
        koenker_breusch_pagan=dict(statistic=float(lm), df=int(auxrank-1), p_value=float(stats.chi2.sf(lm, auxrank-1)),
                                 note="Асимптотический тест; мало наблюдений относительно числа признаков."),
        reset=dict(f=float(f_reset), df1=int(extra), df2=int(n-reset_rank), p_value=float(stats.f.sf(f_reset, extra, n-reset_rank))),
        condition_standardized=float(np.linalg.cond(np.column_stack((np.ones(n), z)))),
        max_abs_residual=float(abs(e).max()),
        unit_leverage=[names[i] for i in np.flatnonzero(~valid)],
        hc3_available=bool(valid.all()),
        loo_full_rank_available=bool(valid.all()),
        cooks_threshold=4/n,
        cooks_flagged=[dict(compound=names[i], value=float(cooks[i])) for i in np.flatnonzero(cooks > 4/n)],
        importance=importance,
    )
    with (ROOT / "results" / "diagnostics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(importance[0]))
        writer.writeheader()
        writer.writerows(importance)
    return d, corr, studentized, cooks


def make_plots(names, features, x, y, r, diagnostics, corr, studentized, cooks):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)
    e, h = np.array(r["residuals"]), np.array(r["leverage"])
    fitted = np.array(r["fitted"])
    valid = np.isfinite(studentized)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.7), layout="constrained")
    ax = axes[0, 0]
    ax.scatter(y, fitted, s=24, alpha=.8, color="#176e92")
    bounds = [min(y.min(), fitted.min())-.2, max(y.max(), fitted.max())+.2]
    ax.plot(bounds, bounds, color="#c44a37", lw=1.5)
    ax.set(xlabel="Наблюдаемое logP", ylabel="Прогноз logP", title=f"Качество на обучении: R² = {r['r2']:.3f}")
    ax = axes[0, 1]
    ax.scatter(fitted, e, s=24, color="#176e92")
    ax.axhline(0, color="#c44a37")
    for i in np.argsort(abs(e))[-3:]:
        ax.annotate(names[i], (fitted[i], e[i]), xytext=(3, 5), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Прогноз logP", ylabel="Остаток e", title="Остатки и прогноз")
    ax = axes[0, 2]
    (theoretical, ordered), (slope, intercept, _) = stats.probplot(studentized[valid], dist="norm")
    ax.scatter(theoretical, ordered, s=23, color="#176e92")
    ax.plot(theoretical, intercept+slope*theoretical, color="#c44a37")
    ax.set(xlabel="Теоретический квантиль N(0,1)", ylabel="Стандартизованный остаток", title="Q-Q: только h < 1")
    ax = axes[1, 0]
    ax.scatter(fitted[valid], np.sqrt(abs(studentized[valid])), s=24, color="#176e92")
    ax.set(xlabel="Прогноз logP", ylabel="√|стандартизованного остатка|", title="Постоянство разброса")
    ax = axes[1, 1]
    ax.scatter(h[valid], studentized[valid], s=24, color="#176e92")
    ax.scatter(h[~valid], np.zeros(sum(~valid)), marker="x", s=70, color="#c44a37", label="h = 1; t-остаток не определён")
    ax.axhline(0, color="gray", lw=.7)
    ax.axvline(2*x.shape[1]/len(y), ls="--", color="gray", lw=.8)
    ax.set(xlabel="Рычаг hᵢᵢ", ylabel="Стандартизованный остаток", title="Рычаг и остатки")
    ax.legend(fontsize=8)
    ax = axes[1, 2]
    ids = np.flatnonzero(np.isfinite(cooks))
    ax.vlines(ids+1, 0, cooks[ids], color="#176e92", lw=1.5)
    ax.axhline(4/len(y), ls="--", color="#c44a37", label="4/n (ориентир)")
    ax.set(xlabel="Номер строки данных", ylabel="Расстояние Кука", title="Влияние наблюдений: h < 1")
    ax.legend(fontsize=9)
    for ax in axes.flat:
        ax.grid(alpha=.18)
    fig.suptitle("Лабораторная №3: диагностика полной модели (82 вещества, 24 признака)", fontsize=15)
    fig.savefig(folder / "diagnostics.png", dpi=180)
    plt.close(fig)

    coeffs = r["coefficients"][1:]
    scale = x[:, 1:].std(axis=0, ddof=1)/y.std(ddof=1)
    beta = np.array([c["standardized"] for c in coeffs])
    ci = np.array([c["standard_error"] for c in coeffs]) * r["t_critical"] * scale
    order = np.argsort(abs(beta))
    fig, ax = plt.subplots(figsize=(10, 9), layout="constrained")
    ax.errorbar(beta[order], np.arange(len(features)), xerr=ci[order], fmt="o", color="#176e92", ecolor="#90b7c5", capsize=3)
    ax.axvline(0, color="#c44a37", lw=1)
    ax.set(yticks=np.arange(len(features)), yticklabels=np.array(features)[order],
           xlabel="bⱼ · SD(xⱼ) / SD(logP) и индивидуальный доверительный интервал",
           title=f"Стандартизованные коэффициенты и {100*r['confidence']:g}%-е интервалы")
    ax.grid(axis="x", alpha=.2)
    fig.savefig(folder / "coefficients.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 10), layout="constrained")
    plot = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set(xticks=range(len(features)), yticks=range(len(features)), xticklabels=features,
           yticklabels=features, title="Корреляции 24 дескрипторов")
    plt.setp(ax.get_xticklabels(), rotation=90)
    fig.colorbar(plot, ax=ax, shrink=.8, label="Корреляция Пирсона")
    fig.savefig(folder / "correlations.png", dpi=180)
    plt.close(fig)


def write_report(names, features, x, y, r, d, verification):
    def table(headers, rows):
        return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|"*len(headers)] +
                          ["| " + " | ".join(map(str, row)) + " |" for row in rows])

    coefficient_table = table(["Признак", "b", "SE(b)", "t", "p", f"{100*r['confidence']:g}%-й интервал"],
        [[c["name"], f"{c['estimate']:.6f}", f"{c['standard_error']:.6f}", f"{c['t']:.4f}",
          f"{c['p_value']:.5f}", f"[{c['ci_lower']:.6f}; {c['ci_upper']:.6f}]"] for c in r["coefficients"]])
    importance = sorted(d["importance"], key=lambda row: abs(row["standardized"]), reverse=True)
    importance_table = table(["Признак", "Станд. b", "VIF", "Парное R²", "Уникальное ΔR²", "Ненулевых"],
        [[row["name"], f"{row['standardized']:.4f}", f"{row['vif']:.2f}", f"{row['marginal_r2']:.4f}",
          f"{row['unique_delta_r2']:.5f}", row["nonzero_count"]] for row in importance])
    top_residuals = np.argsort(abs(np.array(r["residuals"])))[::-1][:8]
    residual_table = table(["Вещество", "logP", "Прогноз", "Остаток e"],
        [[names[i], f"{y[i]:.4f}", f"{r['fitted'][i]:.6f}", f"{r['residuals'][i]:+.6f}"] for i in top_residuals])
    all_residuals = table(["№", "Вещество", "logP", "Прогноз", "Остаток e"],
        [[i+1, names[i], f"{y[i]:.4f}", f"{r['fitted'][i]:.6f}", f"{r['residuals'][i]:+.6f}"] for i in range(len(y))])
    bp, sw, reset = d["koenker_breusch_pagan"], d["shapiro"], d["reset"]
    significant = ", ".join(c["name"] for c in r["coefficients"][1:] if c["p_value"] < 1-r["confidence"])
    rare = "; ".join(f"{row['name']}: {row['nonzero_count']}" for row in d["importance"] if row["nonzero_count"] <= 4)
    vif_top = "; ".join(f"{row['name']}: {row['vif']:.1f}" for row in sorted(d["importance"], key=lambda row: row["vif"], reverse=True)[:5])
    comparison = []
    references = [("MLR-1", 19, [.79, .73, .72, .83, 12.6]),
                  ("MLR-2", 22, [.82, .75, .68, .80, 12.2]),
                  ("MLR-3", 24, [.84, .77, .64, .77, 12.3])]
    for model, count, published in references:
        xx = x[:, :count+1]
        beta = np.linalg.lstsq(xx, y, rcond=None)[0]
        sse = np.sum((y-xx@beta)**2)
        r2 = 1-sse/r["sst"]
        metrics = [r2, 1-(1-r2)*(len(y)-1)/(len(y)-count-1), np.sqrt(sse/len(y)),
                   np.sqrt(sse/(len(y)-count-1)), ((r["sst"]-sse)/count)/(sse/(len(y)-count-1))]
        comparison.append([model, *[f"{value:.4f} / {reference:.1f}" if j == 4 else f"{value:.4f} / {reference:.2f}"
                                   for j, (value, reference) in enumerate(zip(metrics, published))]])
    comparison_table = table(["Модель", "R²", "R²_adj", "RMSE", "s", "F"], comparison)
    text = (ROOT / "report_template.md").read_text(encoding="utf-8")
    replacements = dict(
        N=r["n"], P=r["parameters"], DF=r["df_residual"], CONF=f"{100*r['confidence']:g}",
        TCRIT=f"{r['t_critical']:.10f}", SSE=f"{r['sse']:.10f}", SST=f"{r['sst']:.10f}",
        S2=f"{r['s2']:.10f}", S=f"{r['s']:.10f}", R2=f"{r['r2']:.10f}",
        ADJR2=f"{r['adjusted_r2']:.10f}", RMSE=f"{r['rmse']:.10f}", MAE=f"{r['mae']:.6f}",
        F=f"{r['f']:.8f}", FP=f"{r['f_p_value']:.4g}",
        COEFFICIENT_TABLE=coefficient_table, RESIDUAL_TABLE=residual_table,
        ALL_RESIDUALS=all_residuals, IMPORTANCE_TABLE=importance_table,
        COMPARISON_TABLE=comparison_table, SIGNIFICANT=significant, RARE=rare, VIF_TOP=vif_top,
        CONDITION_RAW=f"{verification['condition_raw']:.2f}", CONDITION_STD=f"{d['condition_standardized']:.2f}",
        SW=f"{sw['statistic']:.6f}", SWP=f"{sw['p_value']:.6g}", BP=f"{bp['statistic']:.6f}",
        BPP=f"{bp['p_value']:.6g}", BPDF=bp["df"], RESET=f"{reset['f']:.6f}",
        RESETP=f"{reset['p_value']:.6g}", RESETDF1=reset["df1"], RESETDF2=reset["df2"],
        UNIT_LEVERAGE=", ".join(d["unit_leverage"]),
        COOKS="; ".join(f"{row['compound']} ({row['value']:.4f})" for row in d["cooks_flagged"]),
        BETA_ERROR=f"{verification['max_absolute_differences']['beta']:.3e}",
        NORMAL_ERROR=f"{verification['max_abs_Xt_e']:.3e}", SHA256=verification["data_sha256"], ARTICLE=ARTICLE,
    )
    for key, value in replacements.items():
        text = text.replace("{{"+key+"}}", str(value))
    assert "{{" not in text, "Незаполненный шаблон"
    (ROOT / "REPORT.md").write_text(text, encoding="utf-8")


def main():
    names, features, x, y = read_input()
    r = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    verification = verify(x, y, r)
    diagnostics, corr, studentized, cooks = diagnose(names, features, x, y, r)
    make_plots(names, features, x, y, r, diagnostics, corr, studentized, cooks)
    dump_json(ROOT / "results" / "verification.json", verification)
    dump_json(ROOT / "results" / "diagnostics.json", diagnostics)
    write_report(names, features, x, y, r, diagnostics, verification)
    print("Независимая проверка: PASSED")
    print("Созданы REPORT.md, figures/*.png, results/diagnostics.* и verification.json")
    print(json.dumps({key: diagnostics[key] for key in ("shapiro", "koenker_breusch_pagan", "reset", "unit_leverage")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
