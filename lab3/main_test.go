package main

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

func closeTo(t *testing.T, label string, got, want, tolerance float64) {
	t.Helper()
	if math.IsNaN(got) || math.Abs(got-want) > tolerance {
		t.Errorf("%s: got %.15g, want %.15g", label, got, want)
	}
}

func TestOLSHandCalculation(t *testing.T) {
	// b=(0.9,0.9), e=(0.1,0.2,-0.7,0.4), SSE=0.7.
	x := [][]float64{{1, 0}, {1, 1}, {1, 2}, {1, 3}}
	y := []float64{1, 2, 2, 4}
	r, err := fitOLS(x, y, []string{"Intercept", "x"}, .95)
	if err != nil {
		t.Fatal(err)
	}
	closeTo(t, "intercept", r.Coefficients[0].Estimate, .9, 1e-13)
	closeTo(t, "slope", r.Coefficients[1].Estimate, .9, 1e-13)
	closeTo(t, "SSE", r.SSE, .7, 1e-13)
	closeTo(t, "s2", r.Variance, .35, 1e-13)
	closeTo(t, "slope SE", r.Coefficients[1].SE, math.Sqrt(.07), 1e-13)
	closeTo(t, "R2", r.R2, 1-.7/4.75, 1e-13)
	closeTo(t, "leverage", r.Leverage[0], .7, 1e-13)
	for j := range x[0] {
		dot := 0.0
		for i := range x {
			dot += x[i][j] * r.Residuals[i]
		}
		closeTo(t, "X^T e", dot, 0, 1e-12)
	}
}

func TestScaleInvariance(t *testing.T) {
	x := [][]float64{{1, 0}, {1, 1e9}, {1, 2e9}, {1, 3e9}}
	r, err := fitOLS(x, []float64{1, 2, 2, 4}, []string{"Intercept", "x"}, .95)
	if err != nil {
		t.Fatal(err)
	}
	closeTo(t, "scaled slope", r.Coefficients[1].Estimate, .9e-9, 1e-21)
	closeTo(t, "SSE", r.SSE, .7, 1e-12)
}

func TestStudentDistribution(t *testing.T) {
	// t_1 is Cauchy: P(|T| >= 1)=1/2.
	closeTo(t, "Cauchy", studentTwoSided(1, 1), .5, 1e-13)
	closeTo(t, "t(2,.975)", studentCritical(.05, 2), 4.30265272974946, 1e-10)
	closeTo(t, "t(57,.975)", studentCritical(.05, 57), 2.002465459291007, 1e-10)
	closeTo(t, "t=0", studentTwoSided(0, 57), 1, 1e-14)
	closeTo(t, "symmetry", studentTwoSided(-3, 57), studentTwoSided(3, 57), 1e-14)
}

func TestOLSRejectsInvalidInput(t *testing.T) {
	for _, tc := range []struct {
		name string
		x    [][]float64
		y    []float64
		conf float64
	}{
		{"singular", [][]float64{{1, 2}, {1, 2}, {1, 2}}, []float64{1, 2, 4}, .95},
		{"no residual df", [][]float64{{1, 0}, {1, 1}}, []float64{1, 2}, .95},
		{"confidence", [][]float64{{1, 0}, {1, 1}, {1, 2}}, []float64{1, 2, 4}, 1},
		{"NaN", [][]float64{{1, 0}, {1, math.NaN()}, {1, 2}}, []float64{1, 2, 4}, .95},
		{"constant y", [][]float64{{1, 0}, {1, 1}, {1, 2}}, []float64{1, 1, 1}, .95},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := fitOLS(tc.x, tc.y, []string{"Intercept", "x"}, tc.conf); err == nil {
				t.Fatal("expected error")
			}
		})
	}
}

func TestLipoDataset(t *testing.T) {
	d, err := loadCSV("lipo.csv")
	if err != nil {
		t.Fatal(err)
	}
	r, err := fitOLS(d.X, d.Y, append([]string{"Intercept"}, features...), .95)
	if err != nil {
		t.Fatal(err)
	}
	if r.N != 82 || r.Parameters != 25 || r.DF != 57 {
		t.Fatalf("unexpected dimensions: %d %d %d", r.N, r.Parameters, r.DF)
	}
	// Независимый SVD-расчёт NumPy; полная проверка в analyze.py.
	closeTo(t, "R2", r.R2, .8379893589501718, 1e-12)
	closeTo(t, "s2", r.Variance, .5909637554924256, 1e-12)
	closeTo(t, "C", r.Coefficients[17].Estimate, .4277729282354138, 1e-11)
	closeTo(t, "sum(h)", sum(r.Leverage), 25, 1e-9)
	for i, name := range d.Names {
		if name == "Benzaldehyde" || name == "Bromobenzene" || name == "Fosamprenavir" {
			closeTo(t, name+" h", r.Leverage[i], 1, 1e-9)
			closeTo(t, name+" e", r.Residuals[i], 0, 1e-10)
		}
	}
	path := filepath.Join(t.TempDir(), "bad.csv")
	if err := os.WriteFile(path, []byte("bad,header\na,1\n"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := loadCSV(path); err == nil {
		t.Fatal("expected header error")
	}
}

func sum(x []float64) float64 {
	s := 0.0
	for _, v := range x {
		s += v
	}
	return s
}
