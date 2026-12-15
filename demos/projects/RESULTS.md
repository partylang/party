# Results

`python3 demos/projects/matrix.py`, 2026-12-15, Party 0.1.0, on arm64 macOS 26.7.3.

Each row is one project on one Python with one version of its framework, run twice: on plain Python, and boosted (`python -m party.boost`: Python, with Party compiling the project's own modules as they are imported). "Same answers" means every reply of the server, or everything the program printed, was identical in the two runs.

**45 of 48 cells ran boosted with the same answers and something compiled.** 3 not installed.

For servers the time is for the requests listed in `matrix.py` (median of three each, after a first call); for programs it is the whole run, start to exit, imports included, and the run that is timed is the second one, plain and boosted alike: Python fills its caches on a first run, and Party compiles a module the first time it is imported and keeps the result.

Pythons used: 3.10.20 (`/Users/gadre/.pyenv/versions/3.10.20/bin/python`), 3.11.15 (`/Users/gadre/.pyenv/versions/3.11.15/bin/python`), 3.12.13 (`/Users/gadre/.pyenv/versions/3.12.13/bin/python`), 3.13.13 (`/Users/gadre/.pyenv/versions/3.13.13/bin/python`), 3.14.7 (`/opt/homebrew/bin/python3.14`), 3.15.2 (`/opt/homebrew/bin/python3.15`).

## Django

`django_shop/`: runserver, with Django's reloader: the server is a child process of the one Mode starts.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| django 4.2.30 | 3.12.13 | 91 ms | 5 ms | 19.9× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 4.2.30 | 3.13.13 | 121 ms | 4 ms | 28.4× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 4.2.30 | 3.14.7 | 96 ms | 4 ms | 21.5× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 4.2.30 | 3.15.2 | 101 ms | 4 ms | 22.6× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 5.2.20 | 3.12.13 | 92 ms | 5 ms | 19.7× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 5.2.20 | 3.13.13 | 120 ms | 5 ms | 25.3× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 5.2.20 | 3.14.7 | 97 ms | 5 ms | 19.7× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 5.2.20 | 3.15.2 | 101 ms | 5 ms | 21.4× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 6.1.4 | 3.12.13 | 93 ms | 5 ms | 19.8× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 6.1.4 | 3.13.13 | 120 ms | 5 ms | 24.9× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 6.1.4 | 3.14.7 | 97 ms | 5 ms | 20.9× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 6.1.4 | 3.15.2 | 102 ms | 5 ms | 22.2× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |

## FastAPI

`fastapi_scores/`: uvicorn, one process.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| fastapi 0.168.1, uvicorn 0.57.0 | 3.12.13 | 51 ms | 6 ms | 8.2× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.168.1, uvicorn 0.57.0 | 3.13.13 | 51 ms | 6 ms | 8.4× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.168.1, uvicorn 0.57.0 | 3.14.7 | 53 ms | 6 ms | 8.2× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.168.1, uvicorn 0.57.0 | 3.15.2 | 50 ms | 6 ms | 8.0× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.110.3, uvicorn 0.57.0 | 3.12.13 | 51 ms | 6 ms | 8.4× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.110.3, uvicorn 0.57.0 | 3.13.13 | 52 ms | 7 ms | 8.0× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.110.3, uvicorn 0.57.0 | 3.14.7 | 57 ms | 6 ms | 8.9× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.110.3, uvicorn 0.57.0 | 3.15.2 | 50 ms | 6 ms | 8.2× | same answers | `scoring.py`: moving_average, score, spread, walk |

## FastAPI, 2 workers

`fastapi_scores/`: uvicorn with two worker processes, each a new Python that imports the app for itself.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| fastapi 0.168.1, uvicorn 0.57.0 | 3.12.13 | 51 ms | 6 ms | 8.1× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.168.1, uvicorn 0.57.0 | 3.14.7 | 52 ms | 6 ms | 8.3× | same answers | `scoring.py`: moving_average, score, spread, walk |

## Flask

`flask_text/`: Flask's own development server.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| flask 3.1.3 | 3.12.13 | 133 ms | 44 ms | 3.0× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 3.1.3 | 3.13.13 | 156 ms | 47 ms | 3.3× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 3.1.3 | 3.14.7 | 106 ms | 45 ms | 2.4× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 3.1.3 | 3.15.2 | 111 ms | 45 ms | 2.5× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 2.3.3 | 3.12.13 | 135 ms | 44 ms | 3.0× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 2.3.3 | 3.13.13 | 150 ms | 45 ms | 3.3× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 2.3.3 | 3.14.7 | 104 ms | 45 ms | 2.3× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 2.3.3 | 3.15.2 | 109 ms | 45 ms | 2.4× | same answers | `textstats.py`: edit_distance, nearest, total_distance |

## PyTorch

`torch_train/`: plain-Python loops make the data, PyTorch trains on it.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| torch 2.15.0 | 3.12.13 | 2.46 s | 2.31 s | 1.1× | same answers | `features.py`: escape_count, inside, labels |
| torch 2.15.0 | 3.13.13 | 2.41 s | 2.28 s | 1.1× | same answers | `features.py`: escape_count, inside, labels |
| torch 2.15.0 | 3.14.7 | 2.35 s | 2.06 s | 1.1× | same answers | `features.py`: escape_count, inside, labels |
| torch 2.15.0 | 3.15.2 | 2.35 s | 2.17 s | 1.1× | same answers | `features.py`: escape_count, inside, labels |

## NumPy pipeline

`numpy_pipeline/`: a command-line program with argparse.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| numpy 2.5.5 | 3.12.13 | 594 ms | 458 ms | 1.3× | same answers | `stats.py`: histogram, longest_run, readings |
| numpy 2.5.5 | 3.13.13 | 638 ms | 444 ms | 1.4× | same answers | `stats.py`: histogram, longest_run, readings |
| numpy 2.5.5 | 3.14.7 | 565 ms | 463 ms | 1.2× | same answers | `stats.py`: histogram, longest_run, readings |
| numpy 2.5.5 | 3.15.2 | 545 ms | 361 ms | 1.5× | same answers | `stats.py`: histogram, longest_run, readings |
| numpy 1.26.4 | 3.12.13 | 635 ms | 483 ms | 1.3× | same answers | `stats.py`: histogram, longest_run, readings |
| NumPy 1.26 | 3.13.13 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |
| NumPy 1.26 | 3.14.7 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |
| NumPy 1.26 | 3.15.2 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |

## Worker pool

`workers/`: multiprocessing with spawned workers: every worker is a new Python process that imports the module for itself.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| standard library | 3.10.20 | 2.44 s | 205 ms | 11.9× | same answers | `primes.py`: count_between, is_prime |
| standard library | 3.11.15 | 1.67 s | 215 ms | 7.7× | same answers | `primes.py`: count_between, is_prime |
| standard library | 3.12.13 | 1.95 s | 218 ms | 9.0× | same answers | `primes.py`: count_between, is_prime |
| standard library | 3.13.13 | 2.49 s | 227 ms | 11.0× | same answers | `primes.py`: count_between, is_prime |
| standard library | 3.14.7 | 2.39 s | 230 ms | 10.4× | same answers | `primes.py`: count_between, is_prime |
| standard library | 3.15.2 | 1.65 s | 227 ms | 7.2× | same answers | `primes.py`: count_between, is_prime |
