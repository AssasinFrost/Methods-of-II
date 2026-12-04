"""Численная проверка эквивариантности и вычисление якобиана softmax."""

import json
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np


def attention(x, weights, biases):
    values, keys, queries = (
        weight @ x + bias[:, None] for weight, bias in zip(weights, biases)
    )
    logits = (keys.T @ queries) / np.sqrt(x.shape[0])
    exponentials = np.exp(logits - logits.max(axis=0))
    return values @ (exponentials / exponentials.sum(axis=0))


def permutation_example():
    p = np.eye(4)[:, [1, 3, 0, 2]]  # Матрица из задания.
    x = np.array([[1, 0, 2, -1], [0, -1, 1, 2], [1, 2, -1, 0]]) / 2
    weights = np.array([
        [[2, 1, 0], [0, 1, 1], [1, 0, 2]],
        [[1, -1, 0], [1, 0, 2], [0, 1, 1]],
        [[1, 0, -1], [0, 2, 1], [1, 1, 0]],
    ]) / 2
    biases = np.array([[1, -1, 0], [0, 1, -1], [-1, 0, 1]]) / 4
    left = attention(x @ p, weights, biases)
    right = attention(x, weights, biases) @ p
    np.testing.assert_allclose(left, right, rtol=0, atol=1e-14)
    return {
        "X": x.tolist(), "P": p.tolist(),
        "W_V_W_K_W_Q": weights.tolist(), "b_V_b_K_b_Q": biases.tolist(),
        "Sa_XP": left.tolist(), "Sa_X_times_P": right.tolist(),
        "max_abs_difference": float(np.max(np.abs(left - right))),
    }


def softmax(z):
    maximum = max(z)
    exponentials = [(value - maximum).exp() for value in z]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def softmax_example():
    with localcontext() as context:
        context.prec = 120
        z = [Decimal(value) for value in (-3, 1, 100, 5, -1)]
        y = softmax(z)
        # Суммирование остальных вероятностей сохраняет малое 1 − y_i.
        jacobian = [
            [pi * sum(y[:i] + y[i + 1:]) if i == j else -pi * pj
             for j, pj in enumerate(y)]
            for i, pi in enumerate(y)
        ]
        step = Decimal("1e-12")
        max_relative_error = Decimal(0)
        for j in range(len(z)):
            plus, minus = z.copy(), z.copy()
            plus[j] += step
            minus[j] -= step
            for i, (yp, ym) in enumerate(zip(softmax(plus), softmax(minus))):
                analytical = jacobian[i][j]
                numerical = (yp - ym) / (2 * step)
                max_relative_error = max(
                    max_relative_error, abs((numerical - analytical) / analytical)
                )
        assert max_relative_error < Decimal("1e-23")
        assert max(abs(sum(row)) for row in jacobian) < Decimal("1e-150")
        return {
            "logits": [int(value) for value in z],
            "probabilities": [str(value) for value in y],
            "one_minus_y3": str(sum(y[:2] + y[3:])),
            "jacobian": [[f"{value:.16E}" for value in row] for row in jacobian],
            "finite_difference_max_relative_error": f"{max_relative_error:.8E}",
        }


if __name__ == "__main__":
    result = {"permutation": permutation_example(), "softmax": softmax_example()}
    output = Path(__file__).with_name("results.json")
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(output)
