// Лабораторная №3: МНК с QR-разложением и доверительные интервалы Стьюдента.
package main

import (
	"encoding/csv"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

var features = []string{"RNH2", "R2NH", "R3N", "ROPO3", "ROH", "RCHO", "RCOR", "RCOOH", "RCOOR", "ROR", "RSO2NR", "RSR", "RF", "RCl", "RBr", "RSO2R", "C", "RINGS", "AROMATIC", "HBA1", "HBA2", "HBD", "PSA", "MR"}

type dataset struct {
	Names []string
	X     [][]float64
	Y     []float64
}

type coefficient struct {
	Name         string  `json:"name"`
	Estimate     float64 `json:"estimate"`
	SE           float64 `json:"standard_error"`
	T            float64 `json:"t"`
	P            float64 `json:"p_value"`
	Lower        float64 `json:"ci_lower"`
	Upper        float64 `json:"ci_upper"`
	Standardized float64 `json:"standardized"`
}

type fitResult struct {
	N            int           `json:"n"`
	Parameters   int           `json:"parameters"`
	DF           int           `json:"df_residual"`
	Confidence   float64       `json:"confidence"`
	TCritical    float64       `json:"t_critical"`
	SSE          float64       `json:"sse"`
	SST          float64       `json:"sst"`
	Variance     float64       `json:"s2"`
	S            float64       `json:"s"`
	RMSE         float64       `json:"rmse"`
	MAE          float64       `json:"mae"`
	R2           float64       `json:"r2"`
	AdjustedR2   float64       `json:"adjusted_r2"`
	F            float64       `json:"f"`
	FP           float64       `json:"f_p_value"`
	Coefficients []coefficient `json:"coefficients"`
	Fitted       []float64     `json:"fitted"`
	Residuals    []float64     `json:"residuals"`
	Leverage     []float64     `json:"leverage"`
	GramInverse  [][]float64   `json:"gram_inverse"`
}

func main() {
	defaultInput, defaultOutput := "lab3/lipo.csv", "lab3/results"
	if _, err := os.Stat("lipo.csv"); err == nil {
		defaultInput, defaultOutput = "lipo.csv", "results"
	}
	input := flag.String("input", defaultInput, "Путь к lipo.csv")
	out := flag.String("out", defaultOutput, "Каталог результатов")
	confidence := flag.Float64("confidence", .95, "Доверительная вероятность (0 < value < 1)")
	flag.Parse()
	if err := run(*input, *out, *confidence); err != nil {
		fmt.Fprintln(os.Stderr, "Ошибка:", err)
		os.Exit(1)
	}
}

func run(input, out string, confidence float64) error {
	d, err := loadCSV(input)
	if err != nil {
		return err
	}
	names := append([]string{"Intercept"}, features...)
	r, err := fitOLS(d.X, d.Y, names, confidence)
	if err != nil {
		return err
	}
	if err := saveResults(out, d, r); err != nil {
		return err
	}
	fmt.Printf("МНК: n=%d, параметров=%d, степеней свободы=%d\n", r.N, r.Parameters, r.DF)
	fmt.Printf("SSE=%.10f; s²=%.10f; s=%.10f\n", r.SSE, r.Variance, r.S)
	fmt.Printf("R²=%.10f; R²_adj=%.10f; RMSE=%.10f\n", r.R2, r.AdjustedR2, r.RMSE)
	fmt.Printf("F=%.10f; p=%.5g; t_crit=%.10f\n\n", r.F, r.FP, r.TCritical)
	fmt.Printf("%-11s %11s %11s %12s %25s\n", "Признак", "b", "SE", "p", "Доверительный интервал")
	for _, c := range r.Coefficients {
		fmt.Printf("%-11s %11.6f %11.6f %12.5g [%10.6f; %10.6f]\n", c.Name, c.Estimate, c.SE, c.P, c.Lower, c.Upper)
	}
	fmt.Println("\nРезультаты:", out)
	return nil
}

func loadCSV(path string) (dataset, error) {
	f, err := os.Open(path)
	if err != nil {
		return dataset{}, err
	}
	defer f.Close()
	r := csv.NewReader(f)
	header, err := r.Read()
	if err != nil {
		return dataset{}, fmt.Errorf("заголовок CSV: %w", err)
	}
	want := append([]string{"Вещество", "logP"}, features...)
	if len(header) != len(want) {
		return dataset{}, fmt.Errorf("ожидалось %d столбцов, получено %d", len(want), len(header))
	}
	header[0] = strings.TrimPrefix(header[0], "\ufeff")
	for j := range want {
		if strings.TrimSpace(header[j]) != want[j] {
			return dataset{}, fmt.Errorf("столбец %d: ожидалось %q, получено %q", j+1, want[j], header[j])
		}
	}
	d := dataset{}
	seen := make(map[string]bool)
	for line := 2; ; line++ {
		row, err := r.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return dataset{}, fmt.Errorf("строка %d: %w", line, err)
		}
		name := strings.TrimSpace(row[0])
		if name == "" || seen[name] {
			return dataset{}, fmt.Errorf("строка %d: пустое или повторное имя вещества %q", line, name)
		}
		seen[name] = true
		x := make([]float64, len(features)+1)
		x[0] = 1
		var y float64
		for j := 1; j < len(row); j++ {
			v, err := strconv.ParseFloat(strings.TrimSpace(row[j]), 64)
			if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
				return dataset{}, fmt.Errorf("строка %d, столбец %s: требуется конечное число", line, header[j])
			}
			if j == 1 {
				y = v
			} else {
				if v < 0 || (j < len(row)-2 && v != math.Trunc(v)) {
					return dataset{}, fmt.Errorf("строка %d: недопустимый дескриптор %s", line, header[j])
				}
				x[j-1] = v
			}
		}
		d.Names = append(d.Names, name)
		d.X = append(d.X, x)
		d.Y = append(d.Y, y)
	}
	return d, nil
}

// fitOLS решает min ||Xb-y|| через отражения Хаусхолдера.
// Столбцы масштабируются по норме; X^T X не формируется и не обращается.
func fitOLS(x [][]float64, y []float64, names []string, confidence float64) (fitResult, error) {
	n, p := len(x), len(names)
	if n <= p || p < 2 || len(y) != n {
		return fitResult{}, errors.New("нужны n > p >= 2 и согласованные размеры X и y")
	}
	if !(confidence > 0 && confidence < 1) {
		return fitResult{}, errors.New("доверительная вероятность должна лежать между 0 и 1")
	}
	scales := make([]float64, p)
	a := make([][]float64, n)
	for i := range x {
		if len(x[i]) != p || x[i][0] != 1 || math.IsNaN(y[i]) || math.IsInf(y[i], 0) {
			return fitResult{}, errors.New("некорректная матрица, отклик или столбец константы")
		}
		a[i] = append([]float64(nil), x[i]...)
		for j, v := range x[i] {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return fitResult{}, errors.New("X содержит неконечное число")
			}
			scales[j] = math.Hypot(scales[j], v)
		}
	}
	for j, scale := range scales {
		if scale == 0 {
			return fitResult{}, fmt.Errorf("нулевой столбец %s", names[j])
		}
		for i := range a {
			a[i][j] /= scale
		}
	}
	qty := append([]float64(nil), y...)
	for k := 0; k < p; k++ {
		norm := 0.0
		for i := k; i < n; i++ {
			norm = math.Hypot(norm, a[i][k])
		}
		if norm < 1e-12 {
			return fitResult{}, fmt.Errorf("матрица не имеет полного ранга: столбец %s", names[k])
		}
		alpha := -math.Copysign(norm, a[k][k])
		v := make([]float64, n-k)
		for i := k; i < n; i++ {
			v[i-k] = a[i][k]
		}
		v[0] -= alpha
		vn := 0.0
		for _, value := range v {
			vn = math.Hypot(vn, value)
		}
		for i := range v {
			v[i] /= vn
		}
		for j := k; j < p; j++ {
			dot := 0.0
			for i, value := range v {
				dot += value * a[k+i][j]
			}
			for i, value := range v {
				a[k+i][j] -= 2 * value * dot
			}
		}
		dot := 0.0
		for i, value := range v {
			dot += value * qty[k+i]
		}
		for i, value := range v {
			qty[k+i] -= 2 * value * dot
		}
		a[k][k] = alpha
	}
	b := backSolve(a, qty[:p])
	invR := make([][]float64, p)
	for j := range invR {
		invR[j] = make([]float64, p)
	}
	for j := 0; j < p; j++ {
		unit := make([]float64, p)
		unit[j] = 1
		col := backSolve(a, unit)
		for i := range col {
			invR[i][j] = col[i]
		}
		b[j] /= scales[j]
	}
	g := make([][]float64, p)
	for j := range g {
		g[j] = make([]float64, p)
		for k := range g[j] {
			for l := 0; l < p; l++ {
				g[j][k] += invR[j][l] * invR[k][l] / (scales[j] * scales[k])
			}
		}
	}
	r := fitResult{N: n, Parameters: p, DF: n - p, Confidence: confidence, GramInverse: g,
		Fitted: make([]float64, n), Residuals: make([]float64, n), Leverage: make([]float64, n)}
	meanY := mean(y)
	for i, row := range x {
		for j := range row {
			r.Fitted[i] += row[j] * b[j]
			for k := range row {
				r.Leverage[i] += row[j] * g[j][k] * row[k]
			}
		}
		r.Residuals[i] = y[i] - r.Fitted[i]
		r.SSE += r.Residuals[i] * r.Residuals[i]
		r.MAE += math.Abs(r.Residuals[i]) / float64(n)
		r.SST += (y[i] - meanY) * (y[i] - meanY)
	}
	if r.SST == 0 || r.SSE < 1e-28*r.SST {
		return fitResult{}, errors.New("постоянный отклик или нулевая остаточная дисперсия: t-вывод не определён")
	}
	r.Variance = r.SSE / float64(r.DF)
	r.S = math.Sqrt(r.Variance)
	r.RMSE = math.Sqrt(r.SSE / float64(n))
	r.R2 = 1 - r.SSE/r.SST
	r.AdjustedR2 = 1 - (1-r.R2)*float64(n-1)/float64(r.DF)
	r.F = ((r.SST - r.SSE) / float64(p-1)) / r.Variance
	r.FP = regularizedBeta(float64(r.DF)/(float64(r.DF)+float64(p-1)*r.F), float64(r.DF)/2, float64(p-1)/2)
	r.TCritical = studentCritical(1-confidence, r.DF)
	for j, name := range names {
		se := math.Sqrt(r.Variance * g[j][j])
		c := coefficient{Name: name, Estimate: b[j], SE: se, T: b[j] / se,
			Lower: b[j] - r.TCritical*se, Upper: b[j] + r.TCritical*se}
		c.P = studentTwoSided(c.T, r.DF)
		if j > 0 {
			column := make([]float64, n)
			for i := range x {
				column[i] = x[i][j]
			}
			m, ss := mean(column), 0.0
			for _, v := range column {
				ss += (v - m) * (v - m)
			}
			c.Standardized = b[j] * math.Sqrt(ss/r.SST)
		}
		r.Coefficients = append(r.Coefficients, c)
	}
	return r, nil
}

func mean(x []float64) float64 {
	s := 0.0
	for _, v := range x {
		s += v
	}
	return s / float64(len(x))
}

func backSolve(r [][]float64, y []float64) []float64 {
	b := append([]float64(nil), y...)
	for i := len(b) - 1; i >= 0; i-- {
		for j := i + 1; j < len(b); j++ {
			b[i] -= r[i][j] * b[j]
		}
		b[i] /= r[i][i]
	}
	return b
}

func studentTwoSided(t float64, df int) float64 {
	nu := float64(df)
	return regularizedBeta(nu/(nu+t*t), nu/2, .5)
}

func studentCritical(alpha float64, df int) float64 {
	lo, hi := 0.0, 1.0
	for studentTwoSided(hi, df) > alpha {
		hi *= 2
	}
	for i := 0; i < 100; i++ {
		mid := (lo + hi) / 2
		if studentTwoSided(mid, df) > alpha {
			lo = mid
		} else {
			hi = mid
		}
	}
	return (lo + hi) / 2
}

// Регуляризованная неполная бета-функция: непрерывная дробь (метод Лентца).
func regularizedBeta(x, a, b float64) float64 {
	if x <= 0 {
		return 0
	}
	if x >= 1 {
		return 1
	}
	lab, _ := math.Lgamma(a + b)
	la, _ := math.Lgamma(a)
	lb, _ := math.Lgamma(b)
	front := math.Exp(lab - la - lb + a*math.Log(x) + b*math.Log1p(-x))
	if x < (a+1)/(a+b+2) {
		return front * betaFraction(x, a, b) / a
	}
	return 1 - front*betaFraction(1-x, b, a)/b
}

func betaFraction(x, a, b float64) float64 {
	const tiny = 1e-300
	protect := func(v float64) float64 {
		if math.Abs(v) < tiny {
			return math.Copysign(tiny, v)
		}
		return v
	}
	c := 1.0
	d := 1 / protect(1-(a+b)*x/(a+1))
	h := d
	for m := 1; m <= 10000; m++ {
		fm := float64(m)
		aa := fm * (b - fm) * x / ((a + 2*fm - 1) * (a + 2*fm))
		d = 1 / protect(1+aa*d)
		c = protect(1 + aa/c)
		h *= d * c
		aa = -(a + fm) * (a + b + fm) * x / ((a + 2*fm) * (a + 2*fm + 1))
		d = 1 / protect(1+aa*d)
		c = protect(1 + aa/c)
		delta := d * c
		h *= delta
		if math.Abs(delta-1) < 3e-14 {
			return h
		}
	}
	panic("неполная бета-функция не сошлась")
}

func saveResults(out string, d dataset, r fitResult) error {
	if err := os.MkdirAll(out, 0755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(out, "summary.json"), append(b, '\n'), 0644); err != nil {
		return err
	}
	number := func(v float64) string { return strconv.FormatFloat(v, 'g', 17, 64) }
	rows := [][]string{{"name", "estimate", "standard_error", "t", "p_value", "ci_lower", "ci_upper", "standardized"}}
	for _, c := range r.Coefficients {
		rows = append(rows, []string{c.Name, number(c.Estimate), number(c.SE), number(c.T), number(c.P), number(c.Lower), number(c.Upper), number(c.Standardized)})
	}
	if err := writeCSV(filepath.Join(out, "coefficients.csv"), rows); err != nil {
		return err
	}
	rows = [][]string{{"compound", "observed", "fitted", "residual", "leverage", "internally_studentized", "cooks_distance", "loo_residual"}}
	for i, name := range d.Names {
		row := []string{name, number(d.Y[i]), number(r.Fitted[i]), number(r.Residuals[i]), number(r.Leverage[i]), "NA", "NA", "NA"}
		if gap := 1 - r.Leverage[i]; gap > 1e-10 {
			row[5] = number(r.Residuals[i] / (r.S * math.Sqrt(gap)))
			row[6] = number(r.Residuals[i] * r.Residuals[i] * r.Leverage[i] / (float64(r.Parameters) * r.Variance * gap * gap))
			row[7] = number(r.Residuals[i] / gap)
		}
		rows = append(rows, row)
	}
	return writeCSV(filepath.Join(out, "residuals.csv"), rows)
}

func writeCSV(path string, rows [][]string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	w := csv.NewWriter(f)
	err = w.WriteAll(rows)
	closeErr := f.Close()
	if err != nil {
		return err
	}
	return closeErr
}
