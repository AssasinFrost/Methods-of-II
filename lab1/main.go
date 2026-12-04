package main

import (
	"fmt"
	"log"

	"jacobilab/lab1/jacobi"
)

func main() {
	// Исходная действительная симметричная матрица.
	matrix := [][]float64{
		{4, -2, 2},
		{-2, 1, 3},
		{2, 3, 5},
	}

	// Требуемая точность.
	tolerance := 1e-10

	// Максимальное количество итераций.
	maxIterations := 1000

	result, err := jacobi.Solve(matrix, tolerance, maxIterations)
	if err != nil {
		log.Fatalf("Ошибка: %v", err)
	}

	fmt.Println("Метод Якоби")
	fmt.Println()

	fmt.Println("Исходная матрица:")
	printMatrix(matrix)

	fmt.Println("Собственные числа:")
	for i, value := range result.Eigenvalues {
		fmt.Printf("λ%d = %.10f\n", i+1, value)
	}

	fmt.Println()
	fmt.Println("Собственные векторы:")
	printMatrix(result.Eigenvectors)

	fmt.Println()
	fmt.Printf("Количество итераций: %d\n", result.Iterations)
	fmt.Printf("Точность: %.1e\n", tolerance)
}

func printMatrix(matrix [][]float64) {
	for _, row := range matrix {
		for _, value := range row {
			fmt.Printf("%12.6f ", value)
		}
		fmt.Println()
	}
	fmt.Println()
}
