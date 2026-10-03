// Лабораторная работа 2: статистика расстояний между собственными числами.
package main

import (
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strconv"
)

// symmetricEigenvalues реализует вращения Якоби с выбором наибольшего
// внедиагонального элемента. Критерий остановки проверяется по самой матрице.
func symmetricEigenvalues(matrix [][]float64) ([]float64, error) {
	n := len(matrix)
	if n == 0 {
		return nil, fmt.Errorf("empty matrix")
	}
	a := make([][]float64, n)
	for i, row := range matrix {
		if len(row) != n {
			return nil, fmt.Errorf("non-square matrix")
		}
		a[i] = append([]float64(nil), row...)
	}
	var norm float64
	for i := range a {
		for j, x := range a[i] {
			if math.IsNaN(x) || math.IsInf(x, 0) {
				return nil, fmt.Errorf("non-finite matrix")
			}
			if x != a[j][i] {
				return nil, fmt.Errorf("non-symmetric matrix")
			}
			norm = math.Hypot(norm, x)
		}
	}
	threshold := 1e-13 * math.Max(1, norm)
	for iteration := 0; iteration < 100*n*n; iteration++ {
		p, q, largest := 0, 0, 0.0
		for i := 0; i < n; i++ {
			for j := i + 1; j < n; j++ {
				if x := math.Abs(a[i][j]); x > largest {
					p, q, largest = i, j, x
				}
			}
		}
		if largest <= threshold {
			values := make([]float64, n)
			for i := range values {
				values[i] = a[i][i]
			}
			sort.Float64s(values)
			return values, nil
		}
		tau := (a[q][q] - a[p][p]) / (2 * a[p][q])
		t := math.Copysign(1, tau) / (math.Abs(tau) + math.Hypot(1, tau))
		c := 1 / math.Hypot(1, t)
		s := t * c
		apq := a[p][q]
		a[p][p] -= t * apq
		a[q][q] += t * apq
		a[p][q], a[q][p] = 0, 0
		for k := 0; k < n; k++ {
			if k == p || k == q {
				continue
			}
			x, y := a[k][p], a[k][q]
			a[k][p], a[k][q] = c*x-s*y, s*x+c*y
			a[p][k], a[q][k] = a[k][p], a[k][q]
		}
	}
	return nil, fmt.Errorf("Jacobi method did not converge")
}

func randomSymmetric(rng *rand.Rand, n int, kind string) [][]float64 {
	a := make([][]float64, n)
	for i := range a {
		a[i] = make([]float64, n)
		for j := range a[i] {
			if kind == "normal" {
				a[i][j] = rng.NormFloat64()
			} else {
				a[i][j] = float64(2*rng.Intn(2) - 1)
			}
		}
	}
	// B = A + A^T: диагональ удваивается, пары вне диагонали складываются.
	for i := 0; i < n; i++ {
		a[i][i] *= 2
		for j := i + 1; j < n; j++ {
			a[i][j] += a[j][i]
			a[j][i] = a[i][j]
		}
	}
	return a
}

func experiment(count int, seed int64, out string) error {
	if count < 1000 {
		return fmt.Errorf("ensemble size must be at least 1000")
	}
	if err := os.MkdirAll(out, 0755); err != nil {
		return err
	}
	type checkCase struct {
		Kind        string      `json:"kind"`
		Matrix      [][]float64 `json:"matrix"`
		Eigenvalues []float64   `json:"eigenvalues"`
	}
	var checks []checkCase
	for kindIndex, kind := range []string{"normal", "binary"} {
		for _, n := range []int{2, 4, 16} {
			// Отдельный воспроизводимый поток для каждого ансамбля.
			rng := rand.New(rand.NewSource(seed + int64(kindIndex*100+n)))
			rows := make([][]float64, count)
			gaps := make([]float64, count)
			mean := 0.0
			for i := range rows {
				matrix := randomSymmetric(rng, n, kind)
				values, err := symmetricEigenvalues(matrix)
				if err != nil {
					return fmt.Errorf("%s n=%d sample=%d: %w", kind, n, i, err)
				}
				rows[i] = values
				if i < 3 {
					checks = append(checks, checkCase{kind, matrix, values})
				}
				gaps[i] = values[n/2] - values[n/2-1]
				mean += gaps[i] / float64(count)
			}
			if mean <= 0 {
				return fmt.Errorf("zero mean spacing")
			}
			path := filepath.Join(out, fmt.Sprintf("%s_%d.csv", kind, n))
			f, err := os.Create(path)
			if err != nil {
				return err
			}
			w := csv.NewWriter(f)
			header := []string{"sample", "gap", "normalized_gap"}
			for j := 1; j <= n; j++ {
				header = append(header, fmt.Sprintf("lambda_%d", j))
			}
			if err = w.Write(header); err == nil {
				for i, values := range rows {
					record := []string{strconv.Itoa(i + 1), number(gaps[i]), number(gaps[i] / mean)}
					for _, v := range values {
						record = append(record, number(v))
					}
					if err = w.Write(record); err != nil {
						break
					}
				}
			}
			w.Flush()
			if err == nil {
				err = w.Error()
			}
			closeErr := f.Close()
			if err != nil {
				return err
			}
			if closeErr != nil {
				return closeErr
			}
			fmt.Printf("%-6s n=%2d count=%d mean_gap=%.8f -> %s\n", kind, n, count, mean, path)
		}
	}
	checkJSON, err := json.MarshalIndent(checks, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(out, "verification.json"), checkJSON, 0644); err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(out, "parameters.txt"), []byte(fmt.Sprintf("count=%d\nseed=%d\nstream_seed=seed+kind_index*100+n\nsymmetrization=A+A^T\npair=lambda_(n/2+1)-lambda_(n/2)\n", count, seed)), 0644)
}

func number(x float64) string { return strconv.FormatFloat(x, 'g', 17, 64) }

func main() {
	count := flag.Int("count", 10000, "number of matrices per ensemble (>=1000)")
	seed := flag.Int64("seed", 20261002, "random seed")
	out := flag.String("out", "lab2/results", "output directory (relative to current directory)")
	flag.Parse()
	if err := experiment(*count, *seed, *out); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
