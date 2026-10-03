package main

import (
	"math"
	"math/rand"
	"testing"
)

func TestBinary2ExactDistribution(t *testing.T) {
	counts := [3]int{}
	for bits := 0; bits < 16; bits++ {
		v := [4]float64{}
		for i := range v {
			v[i] = float64(2*((bits>>i)&1) - 1)
		}
		a, b, c := 2*v[0], v[1]+v[2], 2*v[3]
		values, err := symmetricEigenvalues([][]float64{{a, b}, {b, c}})
		if err != nil {
			t.Fatal(err)
		}
		gap := values[1] - values[0]
		want := math.Hypot(a-c, 2*b)
		if math.Abs(gap-want) > 1e-12 {
			t.Fatalf("gap=%g want=%g", gap, want)
		}
		switch {
		case math.Abs(gap) < 1e-12:
			counts[0]++
		case math.Abs(gap-4) < 1e-12:
			counts[1]++
		case math.Abs(gap-4*math.Sqrt2) < 1e-12:
			counts[2]++
		default:
			t.Fatalf("unexpected gap %g", gap)
		}
	}
	if counts != [3]int{4, 8, 4} {
		t.Fatalf("counts=%v", counts)
	}
}

func TestEigenvaluesInvariants(t *testing.T) {
	rng := rand.New(rand.NewSource(17))
	for _, n := range []int{2, 4, 16} {
		for sample := 0; sample < 20; sample++ {
			a := randomSymmetric(rng, n, "normal")
			trace, normSquared := 0.0, 0.0
			for i := range a {
				trace += a[i][i]
				for _, x := range a[i] {
					normSquared += x * x
				}
			}
			values, err := symmetricEigenvalues(a)
			if err != nil {
				t.Fatal(err)
			}
			sum, squares := 0.0, 0.0
			for i, x := range values {
				sum += x
				squares += x * x
				if i > 0 && values[i-1] > x {
					t.Fatal("unsorted spectrum")
				}
			}
			if math.Abs(sum-trace) > 1e-10 || math.Abs(squares-normSquared) > 1e-9 {
				t.Fatalf("spectral invariants failed n=%d", n)
			}
		}
	}
}

func TestKnownSpectrum(t *testing.T) {
	// Ортогональное преобразование диагональной матрицы с кратными корнями.
	q := [][]float64{{.5, .5, .5, .5}, {.5, -.5, .5, -.5}, {.5, .5, -.5, -.5}, {.5, -.5, -.5, .5}}
	want := []float64{-3, 1, 1, 7}
	a := make([][]float64, 4)
	for i := range a {
		a[i] = make([]float64, 4)
		for j := 0; j < 4; j++ {
			for k := 0; k < 4; k++ {
				a[i][j] += q[i][k] * want[k] * q[j][k]
			}
		}
	}
	got, err := symmetricEigenvalues(a)
	if err != nil {
		t.Fatal(err)
	}
	for i := range got {
		if math.Abs(got[i]-want[i]) > 1e-11 {
			t.Fatalf("got %v want %v", got, want)
		}
	}
}
