# Results

`python3 demos/projects/matrix.py`, 2026-12-15, Party 0.1.0, on arm64 macOS 26.7.3.

Each row is one project on one Python with one version of its framework, run twice: on plain Python, and boosted (`python -m party.boost`: Python, with Party compiling the project's own modules as they are imported). "Same answers" means every reply of the server, or everything the program printed, was identical in the two runs.

**62 of 68 cells ran boosted with the same answers and something compiled.** 6 not installed.

For servers the time is for the requests listed in `matrix.py` (median of three each, after a first call); for programs it is the whole run, start to exit, imports included, and the run that is timed is the second one, plain and boosted alike: Python fills its caches on a first run, and Party compiles a module the first time it is imported and keeps the result.

Pythons used: 3.10.20 (`/Users/gadre/.pyenv/versions/3.10.20/bin/python`), 3.11.15 (`/Users/gadre/.pyenv/versions/3.11.15/bin/python`), 3.12.13 (`/Users/gadre/.pyenv/versions/3.12.13/bin/python`), 3.13.13 (`/Users/gadre/.pyenv/versions/3.13.13/bin/python`), 3.14.7 (`/opt/homebrew/bin/python3.14`), 3.15.2 (`/opt/homebrew/bin/python3.15`).

## Django

`django_shop/`: runserver, with Django's reloader: the server is a child process of the one Mode starts.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| django 4.2.30 | 3.12.13 | 70 ms | 3 ms | 20.1× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 4.2.30 | 3.13.13 | 91 ms | 4 ms | 25.1× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 4.2.30 | 3.14.7 | 70 ms | 4 ms | 20.0× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 4.2.30 | 3.15.2 | 73 ms | 4 ms | 19.7× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 5.2.20 | 3.12.13 | 68 ms | 3 ms | 20.2× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 5.2.20 | 3.13.13 | 88 ms | 3 ms | 27.0× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 5.2.20 | 3.14.7 | 72 ms | 4 ms | 19.8× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 5.2.20 | 3.15.2 | 72 ms | 4 ms | 18.4× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 6.1.4 | 3.12.13 | 69 ms | 4 ms | 19.3× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 6.1.4 | 3.13.13 | 88 ms | 3 ms | 27.3× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 6.1.4 | 3.14.7 | 70 ms | 3 ms | 21.3× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 6.1.4 | 3.15.2 | 72 ms | 3 ms | 21.9× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |

## FastAPI

`fastapi_scores/`: uvicorn, one process.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| fastapi 0.168.1, uvicorn 0.57.0 | 3.12.13 | 38 ms | 5 ms | 8.2× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.168.1, uvicorn 0.57.0 | 3.13.13 | 45 ms | 4 ms | 10.3× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.168.1, uvicorn 0.57.0 | 3.14.7 | 38 ms | 5 ms | 8.2× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.168.1, uvicorn 0.57.0 | 3.15.2 | 38 ms | 4 ms | 8.7× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.110.3, uvicorn 0.57.0 | 3.12.13 | 37 ms | 5 ms | 7.8× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.110.3, uvicorn 0.57.0 | 3.13.13 | 42 ms | 4 ms | 9.4× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.110.3, uvicorn 0.57.0 | 3.14.7 | 39 ms | 4 ms | 8.7× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.110.3, uvicorn 0.57.0 | 3.15.2 | 39 ms | 5 ms | 8.4× | same answers | `scoring.py`: moving_average, score, spread, walk |

## FastAPI, 2 workers

`fastapi_scores/`: uvicorn with two worker processes, each a new Python that imports the app for itself.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| fastapi 0.168.1, uvicorn 0.57.0 | 3.12.13 | 40 ms | 5 ms | 8.5× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.168.1, uvicorn 0.57.0 | 3.14.7 | 41 ms | 5 ms | 7.9× | same answers | `scoring.py`: moving_average, score, spread, walk |

## Flask

`flask_text/`: Flask's own development server.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| flask 3.1.3 | 3.12.13 | 97 ms | 31 ms | 3.1× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 3.1.3 | 3.13.13 | 111 ms | 32 ms | 3.4× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 3.1.3 | 3.14.7 | 76 ms | 32 ms | 2.4× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 3.1.3 | 3.15.2 | 80 ms | 32 ms | 2.5× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 2.3.3 | 3.12.13 | 97 ms | 32 ms | 3.0× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 2.3.3 | 3.13.13 | 110 ms | 32 ms | 3.4× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 2.3.3 | 3.14.7 | 74 ms | 32 ms | 2.3× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 2.3.3 | 3.15.2 | 80 ms | 32 ms | 2.5× | same answers | `textstats.py`: edit_distance, nearest, total_distance |

## PyTorch

`torch_train/`: plain-Python loops make the data, PyTorch trains on it.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| torch 2.15.0 | 3.12.13 | 1.85 s | 1.63 s | 1.1× | same answers | `features.py`: escape_count, inside, labels |
| torch 2.15.0 | 3.13.13 | 1.76 s | 1.61 s | 1.1× | same answers | `features.py`: escape_count, inside, labels |
| torch 2.15.0 | 3.14.7 | 1.76 s | 1.56 s | 1.1× | same answers | `features.py`: escape_count, inside, labels |
| torch 2.15.0 | 3.15.2 | 1.72 s | 1.58 s | 1.1× | same answers | `features.py`: escape_count, inside, labels |

## NumPy pipeline

`numpy_pipeline/`: a command-line program with argparse.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| numpy 2.5.5 | 3.12.13 | 456 ms | 330 ms | 1.4× | same answers | `stats.py`: histogram, longest_run, readings |
| numpy 2.5.5 | 3.13.13 | 476 ms | 324 ms | 1.5× | same answers | `stats.py`: histogram, longest_run, readings |
| numpy 2.5.5 | 3.14.7 | 430 ms | 346 ms | 1.2× | same answers | `stats.py`: histogram, longest_run, readings |
| numpy 2.5.5 | 3.15.2 | 404 ms | 264 ms | 1.5× | same answers | `stats.py`: histogram, longest_run, readings |
| numpy 1.26.4 | 3.12.13 | 527 ms | 414 ms | 1.3× | same answers | `stats.py`: histogram, longest_run, readings |
| NumPy 1.26 | 3.13.13 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |
| NumPy 1.26 | 3.14.7 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |
| NumPy 1.26 | 3.15.2 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |

## scikit-learn report

`sklearn_report/`: scikit-learn trains and predicts; loops over its arrays make the report.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| scikit-learn 1.10.0 | 3.12.13 | 1.08 s | 972 ms | 1.1× | same answers | `metrics.py`: average_precision, calibration_error, confusion, log_loss, top_k_accuracy |
| scikit-learn 1.10.0 | 3.13.13 | 1.08 s | 952 ms | 1.1× | same answers | `metrics.py`: average_precision, calibration_error, confusion, log_loss, top_k_accuracy |
| scikit-learn 1.10.0 | 3.14.7 | 1.04 s | 1.03 s | 1.0× | same answers | `metrics.py`: average_precision, calibration_error, confusion, log_loss, top_k_accuracy |
| scikit-learn 1.10.0 | 3.15.2 | 957 ms | 845 ms | 1.1× | same answers | `metrics.py`: average_precision, calibration_error, confusion, log_loss, top_k_accuracy |

## PyTorch scoring

`torch_wer/`: PyTorch predicts; loops over arrays of token ids count the errors.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| torch 2.15.0, numpy 2.5.5 | 3.14.7 | 2.40 s | 981 ms | 2.4× | same answers | `scoring.py`: collapse_into, edit_distance |
| torch 2.15.0, numpy 2.5.5 | 3.15.2 | 2.18 s | 1.10 s | 2.0× | same answers | `scoring.py`: collapse_into, edit_distance |

## NumPy Q-learning

`numpy_qlearning/`: reinforcement learning as loops over NumPy arrays.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| numpy 2.5.5 | 3.12.13 | 501 ms | 113 ms | 4.4× | same answers | `learn.py`: greedy_steps, q_learning, values |
| numpy 2.5.5 | 3.13.13 | 523 ms | 110 ms | 4.7× | same answers | `learn.py`: greedy_steps, q_learning, values |
| numpy 2.5.5 | 3.14.7 | 483 ms | 104 ms | 4.6× | same answers | `learn.py`: greedy_steps, q_learning, values |
| numpy 2.5.5 | 3.15.2 | 481 ms | 109 ms | 4.4× | same answers | `learn.py`: greedy_steps, q_learning, values |
| numpy 1.26.4 | 3.12.13 | 613 ms | 134 ms | 4.6× | same answers | `learn.py`: greedy_steps, q_learning, values |
| NumPy 1.26 | 3.13.13 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |
| NumPy 1.26 | 3.14.7 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |
| NumPy 1.26 | 3.15.2 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |

## MLX character model

`mlx_chars/`: loops that fill NumPy arrays make the training rows; MLX trains on them.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| mlx 0.32.5, numpy 2.5.5 | 3.12.13 | 1.90 s | 588 ms | 3.2× | same answers | `data.py`: encode, pair_counts, reordered, shuffled, windows |
| mlx 0.32.5, numpy 2.5.5 | 3.13.13 | 1.89 s | 603 ms | 3.1× | same answers | `data.py`: encode, pair_counts, reordered, shuffled, windows |
| mlx 0.32.5, numpy 2.5.5 | 3.14.7 | 1.79 s | 594 ms | 3.0× | same answers | `data.py`: encode, pair_counts, reordered, shuffled, windows |
| mlx 0.32.5, numpy 2.5.5 | 3.15.2 | 1.86 s | 606 ms | 3.1× | same answers | `data.py`: encode, pair_counts, reordered, shuffled, windows |

## Transformers decoding

`hf_decode/`: Hugging Face models hand back float32 arrays; loops over them sample, tag and align.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| transformers 5.27.1, torch 2.15.0, numpy 2.5.5 | 3.14.7 | 1.95 s | 1.89 s | 1.0× | same answers | `decode.py`: align, nucleus, penalise_repeats, pick, softmax, viterbi |
| transformers 5.27.1, torch 2.15.0, numpy 2.5.5 | 3.15.2 | 1.95 s | 1.80 s | 1.1× | same answers | `decode.py`: align, nucleus, penalise_repeats, pick, softmax, viterbi |

## Worker pool

`workers/`: multiprocessing with spawned workers: every worker is a new Python process that imports the module for itself.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| standard library | 3.10.20 | 1.82 s | 137 ms | 13.3× | same answers | `primes.py`: count_between, is_prime |
| standard library | 3.11.15 | 1.28 s | 181 ms | 7.1× | same answers | `primes.py`: count_between, is_prime |
| standard library | 3.12.13 | 1.54 s | 174 ms | 8.8× | same answers | `primes.py`: count_between, is_prime, is_prime (0.00 s)[party] primes.py: compiled count_between |
| standard library | 3.13.13 | 1.79 s | 168 ms | 10.7× | same answers | `primes.py`: count_between, is_prime |
| standard library | 3.14.7 | 1.38 s | 187 ms | 7.4× | same answers | `primes.py`: count_between, is_prime |
| standard library | 3.15.2 | 1.17 s | 178 ms | 6.6× | same answers | `primes.py`: count_between, is_prime |
