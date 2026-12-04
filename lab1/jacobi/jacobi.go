package jacobi

import (
	"errors"
	"fmt"
	"math"
)

var (
	ErrEmptyMatrix      = errors.New("matrix must not be empty")
	ErrNonSquareMatrix  = errors.New("matrix must be square")
	ErrNonSymmetric     = errors.New("matrix must be symmetric")
	ErrInvalidTolerance = errors.New("tolerance must be positive")
	ErrNoConvergence    = errors.New("jacobi method did not converge within iteration limit")
)

type Result struct {
	Eigenvalues  []float64
	Eigenvectors [][]float64
	Iterations   int
}

func Solve(matrix [][]float64, tolerance float64, maxIterations int) (Result, error) {
	if tolerance <= 0 || math.IsNaN(tolerance) || math.IsInf(tolerance, 0) {
		return Result{}, ErrInvalidTolerance
	}

	if maxIterations <= 0 {
		return Result{}, fmt.Errorf("maxIterations must be positive")
	}

	if err := validateMatrix(matrix); err != nil {
		return Result{}, err
	}

	n := len(matrix)
	a := cloneMatrix(matrix)
	v := identity(n)

	s := offDiagonalSquareSum(a)

	iterations := 0

	if s < tolerance {
		return Result{
			Eigenvalues:  diagonal(a),
			Eigenvectors: v,
			Iterations:   iterations,
		}, nil
	}

	for {
		if iterations >= maxIterations {
			return Result{}, ErrNoConvergence
		}

		p, q, ok := nextNonZeroOffDiagonal(a)
		if !ok {
			break
		}

		apq := a[p][q]

		c := (a[q][q] - a[p][p]) / (2 * apq)

		var tanPhi float64

		if c > 0 {
			tanPhi = 1 / (c + math.Sqrt(c*c+1))
		} else if c < 0 {
			tanPhi = 1 / (c - math.Sqrt(c*c+1))
		} else {
			tanPhi = 1
		}

		cosPhi := 1 / math.Sqrt(1+tanPhi*tanPhi)
		sinPhi := tanPhi * cosPhi

		app := a[p][p]
		aqq := a[q][q]

		a[p][p] = app - apq*tanPhi
		a[q][q] = aqq + apq*tanPhi

		a[p][q] = 0
		a[q][p] = 0

		for r := 0; r < n; r++ {
			if r == p || r == q {
				continue
			}

			arp := a[r][p]
			arq := a[r][q]

			newRP := arp - sinPhi*(arq+(sinPhi/(1+cosPhi))*arp)
			newRQ := arq + sinPhi*(arp-(sinPhi/(1+cosPhi))*arq)

			a[r][p] = newRP
			a[p][r] = newRP

			a[r][q] = newRQ
			a[q][r] = newRQ
		}

		for r := 0; r < n; r++ {
			vrp := v[r][p]
			vrq := v[r][q]

			v[r][p] = vrp*cosPhi - vrq*sinPhi
			v[r][q] = vrp*sinPhi + vrq*cosPhi
		}

		s -= apq * apq

		if s < 0 && math.Abs(s) < 1e-15 {
			s = 0
		}

		iterations++

		if s < tolerance {
			break
		}
	}

	return Result{
		Eigenvalues:  diagonal(a),
		Eigenvectors: v,
		Iterations:   iterations,
	}, nil
}

func validateMatrix(matrix [][]float64) error {
	n := len(matrix)

	if n == 0 {
		return ErrEmptyMatrix
	}

	for i := range matrix {
		if len(matrix[i]) != n {
			return ErrNonSquareMatrix
		}

		for j := range matrix[i] {
			if math.IsNaN(matrix[i][j]) || math.IsInf(matrix[i][j], 0) {
				return fmt.Errorf(
					"matrix contains non-finite value at [%d][%d]",
					i,
					j,
				)
			}
		}
	}

	const symmetryTolerance = 1e-12

	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			scale := math.Max(
				1,
				math.Max(
					math.Abs(matrix[i][j]),
					math.Abs(matrix[j][i]),
				),
			)

			if math.Abs(matrix[i][j]-matrix[j][i]) >
				symmetryTolerance*scale {
				return ErrNonSymmetric
			}
		}
	}

	return nil
}

func cloneMatrix(matrix [][]float64) [][]float64 {
	result := make([][]float64, len(matrix))

	for i := range matrix {
		result[i] = append([]float64(nil), matrix[i]...)
	}

	return result
}

func identity(n int) [][]float64 {
	result := make([][]float64, n)

	for i := 0; i < n; i++ {
		result[i] = make([]float64, n)
		result[i][i] = 1
	}

	return result
}

func diagonal(matrix [][]float64) []float64 {
	result := make([]float64, len(matrix))

	for i := range matrix {
		result[i] = matrix[i][i]
	}

	return result
}

func offDiagonalSquareSum(matrix [][]float64) float64 {
	var sum float64

	for i := 0; i < len(matrix); i++ {
		for j := 0; j < len(matrix); j++ {
			if i != j {
				sum += matrix[i][j] * matrix[i][j]
			}
		}
	}

	return sum
}

func nextNonZeroOffDiagonal(matrix [][]float64) (int, int, bool) {
	n := len(matrix)

	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			if matrix[i][j] != 0 {
				return i, j, true
			}
		}
	}

	return 0, 0, false
}
