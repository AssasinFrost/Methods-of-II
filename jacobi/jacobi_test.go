package jacobi

import (
	"errors"
	"math"
	"testing"
)

func TestSolveTwoByTwo(t *testing.T) {
	a := [][]float64{
		{2, 1},
		{1, 2},
	}

	result, err := Solve(a, 1e-14, 1000)
	if err != nil {
		t.Fatalf("Solve returned error: %v", err)
	}

	if len(result.Eigenvalues) != 2 {
		t.Fatalf("expected 2 eigenvalues, got %d", len(result.Eigenvalues))
	}

	if !containsApprox(result.Eigenvalues, 1, 1e-10) || !containsApprox(result.Eigenvalues, 3, 1e-10) {
		t.Fatalf("unexpected eigenvalues: %v", result.Eigenvalues)
	}

	assertEigenEquation(t, a, result, 1e-9)
	assertOrthonormal(t, result.Eigenvectors, 1e-9)
}

func TestSolveThreeByThree(t *testing.T) {
	a := [][]float64{
		{4, -2, 2},
		{-2, 1, 3},
		{2, 3, 5},
	}

	result, err := Solve(a, 1e-14, 10000)
	if err != nil {
		t.Fatalf("Solve returned error: %v", err)
	}

	assertEigenEquation(t, a, result, 1e-8)
	assertOrthonormal(t, result.Eigenvectors, 1e-8)
}

func TestAlreadyDiagonal(t *testing.T) {
	a := [][]float64{
		{1, 0, 0},
		{0, 2, 0},
		{0, 0, 3},
	}

	result, err := Solve(a, 1e-12, 10)
	if err != nil {
		t.Fatalf("Solve returned error: %v", err)
	}

	if result.Iterations != 0 {
		t.Fatalf("expected 0 iterations, got %d", result.Iterations)
	}
}

func TestRejectsNonSymmetricMatrix(t *testing.T) {
	a := [][]float64{
		{1, 2},
		{3, 4},
	}

	_, err := Solve(a, 1e-12, 100)
	if !errors.Is(err, ErrNonSymmetric) {
		t.Fatalf("expected ErrNonSymmetric, got %v", err)
	}
}

func TestRejectsNonSquareMatrix(t *testing.T) {
	a := [][]float64{
		{1, 2, 3},
		{2, 4, 5},
	}

	_, err := Solve(a, 1e-12, 100)
	if !errors.Is(err, ErrNonSquareMatrix) {
		t.Fatalf("expected ErrNonSquareMatrix, got %v", err)
	}
}

func TestRejectsBadTolerance(t *testing.T) {
	a := [][]float64{{1}}
	_, err := Solve(a, 0, 100)
	if !errors.Is(err, ErrInvalidTolerance) {
		t.Fatalf("expected ErrInvalidTolerance, got %v", err)
	}
}

func TestStopsAtIterationLimit(t *testing.T) {
	a := [][]float64{
		{4, 1, 1},
		{1, 3, 1},
		{1, 1, 2},
	}

	_, err := Solve(a, 1e-30, 1)
	if !errors.Is(err, ErrNoConvergence) {
		t.Fatalf("expected ErrNoConvergence, got %v", err)
	}
}

func containsApprox(values []float64, target, eps float64) bool {
	for _, v := range values {
		if math.Abs(v-target) <= eps {
			return true
		}
	}
	return false
}

func assertEigenEquation(t *testing.T, a [][]float64, result Result, eps float64) {
	t.Helper()
	n := len(a)
	for col := 0; col < n; col++ {
		lambda := result.Eigenvalues[col]
		for i := 0; i < n; i++ {
			var av float64
			for j := 0; j < n; j++ {
				av += a[i][j] * result.Eigenvectors[j][col]
			}
			lv := lambda * result.Eigenvectors[i][col]
			if math.Abs(av-lv) > eps {
				t.Fatalf("A*v != lambda*v for column %d row %d: %.12g vs %.12g", col, i, av, lv)
			}
		}
	}
}

func assertOrthonormal(t *testing.T, v [][]float64, eps float64) {
	t.Helper()
	n := len(v)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			var dot float64
			for r := 0; r < n; r++ {
				dot += v[r][i] * v[r][j]
			}
			expected := 0.0
			if i == j {
				expected = 1
			}
			if math.Abs(dot-expected) > eps {
				t.Fatalf("eigenvectors are not orthonormal: dot(%d,%d)=%.12g", i, j, dot)
			}
		}
	}
}
