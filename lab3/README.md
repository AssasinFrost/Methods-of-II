# Лабораторная работа №3

Готовый результат — [REPORT.md](REPORT.md). Отчёт содержит выполнение всех
пунктов задания: 25 оценок коэффициентов с константой, 82 остатка,
дисперсию и стандартную ошибку, R², доверительные интервалы Стьюдента,
диагностику и сравнение с научной статьёй.

Исходный `lipo.csv` скопирован без изменения из папки с предоставленным PDF.
Все файлы лабораторной находятся в `lab3`; лабораторные 1 и 2 не изменялись.

## Запуск из корня репозитория

Нужны Go версии из корневого `go.mod` и Python 3.10+ с пакетами из
`requirements.txt`. Если Python установлен как `py`, замените `python` на `py`.

```powershell
go run ./lab3
python -m pip install -r lab3/requirements.txt
python lab3/analyze.py
go test ./...
```

Из папки `lab3`:

```powershell
go run .
python -m pip install -r requirements.txt
python analyze.py
```

Go-программа использует только стандартную библиотеку и самостоятельно
вычисляет коэффициенты, интервалы и p-value. Python проверяет результаты
через независимое SVD-разложение NumPy и распределения SciPy, выполняет
диагностику, строит графики и обновляет отчёт. Повторный запуск не требует
доступа к интернету после установки зависимостей.

Параметры:

```powershell
go run ./lab3 -input lab3/lipo.csv -out lab3/results -confidence 0.95
```

Для полного отчёта используйте стандартную выборку и каталог `lab3/results`:
статистические комментарии рассчитаны для этих данных и уровня 0.95.
При изменении выборки или доверительной вероятности численные таблицы
обновятся, но содержательные выводы шаблона следует пересмотреть.

Если стандартный кэш Go недоступен для записи:

```powershell
$env:GOCACHE = Join-Path (Get-Location) 'lab3/tmp/go-build'
go test ./...
```

В среде Codex проверенный Python находится по пути:

```powershell
$labPython = 'C:\Users\sbevo\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
& $labPython -X utf8 lab3/analyze.py
```

Скрипт дополнительно ищет локальные зависимости в `lab3/.deps` и
`lab2/.deps`. Это необязательно: обычная установка через pip достаточна.

## Состав

- `main.go`, `main_test.go` — МНК через QR и численные тесты.
- `lipo.csv` — 82 наблюдения, отклик logP и 24 дескриптора.
- `analyze.py`, `requirements.txt` — независимая проверка и графики.
- `REPORT.md` — готовый отчёт; `report_template.md` — его исходный шаблон.
- `results/coefficients.csv` — b, SE, t, p-value, доверительные интервалы
  и стандартизованные коэффициенты.
- `results/residuals.csv` — все прогнозы, остатки и показатели влияния.
- `results/summary.json` — полный результат Go, включая матрицу для ковариации.
- `results/diagnostics.csv`, `results/diagnostics.json` — VIF, вклады,
  диапазоны признаков и диагностические тесты.
- `results/verification.json` — ошибки независимой проверки и SHA-256 данных.
- `figures/diagnostics.png`, `figures/coefficients.png`,
  `figures/correlations.png` — три графических приложения.

`NA` в таблице остатков означает неопределённый показатель при единичном
рычаге; такие значения не заменены нулями. Причины и ограничения подробно
объяснены в отчёте. Папки `.deps/`, `tmp/`, `__pycache__/` исключены из Git.
