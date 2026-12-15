# Results

`python3 demos/projects/matrix.py`, 2026-12-15, Party 0.2.0, on arm64 macOS 26.7.3.

Each row is one project on one Python with one version of its framework, run twice: on plain Python, and boosted (`python -m party.boost`: Python, with Party compiling the project's own modules as they are imported). "Same answers" means every reply of the server, or everything the program printed, was identical in the two runs.

**66 of 72 cells ran boosted with the same answers and something compiled.** 6 not installed.

For servers the time is for the requests listed in `matrix.py` (median of three each, after a first call); for programs it is the whole run, start to exit, imports included: the middle time of three runs, after one run that is not timed, plain and boosted alike (Python fills its caches on a first run, and Party compiles a module the first time it is imported and keeps the result).

Pythons used: 3.10.20 (`/Users/gadre/.pyenv/versions/3.10.20/bin/python`), 3.11.15 (`/Users/gadre/.pyenv/versions/3.11.15/bin/python`), 3.12.13 (`/Users/gadre/.pyenv/versions/3.12.13/bin/python`), 3.13.13 (`/Users/gadre/.pyenv/versions/3.13.13/bin/python`), 3.14.7 (`/opt/homebrew/bin/python3.14`), 3.15.2 (`/opt/homebrew/bin/python3.15`).

## Django

`django_shop/`: runserver, with Django's reloader: the server is a child process of the one Mode starts.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| django 4.2.30 | 3.12.13 | 63 ms | 6 ms | 10.9× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 4.2.30 | 3.13.13 | 78 ms | 4 ms | 17.5× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 4.2.30 | 3.14.7 | 62 ms | 5 ms | 12.4× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 4.2.30 | 3.15.2 | 66 ms | 4 ms | 14.8× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 5.2.20 | 3.12.13 | 61 ms | 5 ms | 11.9× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 5.2.20 | 3.13.13 | 80 ms | 5 ms | 17.2× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 5.2.20 | 3.14.7 | 84 ms | 3 ms | 24.5× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 5.2.20 | 3.15.2 | 81 ms | 3 ms | 25.7× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 6.1.4 | 3.12.13 | 61 ms | 3 ms | 18.4× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 6.1.4 | 3.13.13 | 83 ms | 3 ms | 26.4× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 6.1.4 | 3.14.7 | 66 ms | 3 ms | 19.6× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 6.1.4 | 3.15.2 | 69 ms | 3 ms | 20.4× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |

## FastAPI

`fastapi_scores/`: uvicorn, one process.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| fastapi 0.168.1, uvicorn 0.57.0 | 3.12.13 | 35 ms | 2 ms | 16.3× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.168.1, uvicorn 0.57.0 | 3.13.13 | 35 ms | 2 ms | 16.6× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.168.1, uvicorn 0.57.0 | 3.14.7 | 35 ms | 2 ms | 15.4× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.168.1, uvicorn 0.57.0 | 3.15.2 | 33 ms | 2 ms | 16.2× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.110.3, uvicorn 0.57.0 | 3.12.13 | 33 ms | 2 ms | 15.3× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.110.3, uvicorn 0.57.0 | 3.13.13 | 33 ms | 2 ms | 14.7× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.110.3, uvicorn 0.57.0 | 3.14.7 | 34 ms | 2 ms | 15.5× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.110.3, uvicorn 0.57.0 | 3.15.2 | 34 ms | 2 ms | 13.6× | same answers | `scoring.py`: moving_average, score, spread, walk |

## FastAPI, 2 workers

`fastapi_scores/`: uvicorn with two worker processes, each a new Python that imports the app for itself.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| fastapi 0.168.1, uvicorn 0.57.0 | 3.12.13 | 34 ms | 2 ms | 16.7× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.168.1, uvicorn 0.57.0 | 3.14.7 | 35 ms | 2 ms | 16.9× | same answers | `scoring.py`: moving_average, score, spread, walk |

## Flask

`flask_text/`: Flask's own development server.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| flask 3.1.3 | 3.12.13 | 87 ms | 32 ms | 2.7× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 3.1.3 | 3.13.13 | 99 ms | 31 ms | 3.2× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 3.1.3 | 3.14.7 | 68 ms | 31 ms | 2.2× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 3.1.3 | 3.15.2 | 72 ms | 31 ms | 2.3× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 2.3.3 | 3.12.13 | 86 ms | 31 ms | 2.8× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 2.3.3 | 3.13.13 | 99 ms | 31 ms | 3.2× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 2.3.3 | 3.14.7 | 68 ms | 31 ms | 2.2× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 2.3.3 | 3.15.2 | 72 ms | 31 ms | 2.3× | same answers | `textstats.py`: edit_distance, nearest, total_distance |

## PyTorch

`torch_train/`: plain-Python loops make the data, PyTorch trains on it.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| torch 2.15.0 | 3.12.13 | 1.58 s | 1.37 s | 1.2× | same answers | `features.py`: escape_count, inside, labels |
| torch 2.15.0 | 3.13.13 | 1.54 s | 1.35 s | 1.1× | same answers | `features.py`: escape_count, inside, labels |
| torch 2.15.0 | 3.14.7 | 1.55 s | 1.33 s | 1.2× | same answers | `features.py`: escape_count, inside, labels |
| torch 2.15.0 | 3.15.2 | 1.49 s | 1.31 s | 1.1× | same answers | `features.py`: escape_count, inside, labels |

## NumPy pipeline

`numpy_pipeline/`: a command-line program with argparse.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| numpy 2.5.5 | 3.12.13 | 400 ms | 293 ms | 1.4× | same answers | `stats.py`: histogram, longest_run, readings |
| numpy 2.5.5 | 3.13.13 | 413 ms | 290 ms | 1.4× | same answers | `stats.py`: histogram, longest_run, readings |
| numpy 2.5.5 | 3.14.7 | 385 ms | 297 ms | 1.3× | same answers | `stats.py`: histogram, longest_run, readings |
| numpy 2.5.5 | 3.15.2 | 355 ms | 235 ms | 1.5× | same answers | `stats.py`: histogram, longest_run, readings |
| numpy 1.26.4 | 3.12.13 | 462 ms | 348 ms | 1.3× | same answers | `stats.py`: histogram, longest_run, readings |
| NumPy 1.26 | 3.13.13 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |
| NumPy 1.26 | 3.14.7 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |
| NumPy 1.26 | 3.15.2 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |

## scikit-learn report

`sklearn_report/`: scikit-learn trains and predicts; loops over its arrays make the report.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| scikit-learn 1.10.0 | 3.12.13 | 990 ms | 857 ms | 1.2× | same answers | `metrics.py`: average_precision, calibration_error, confusion, log_loss, top_k_accuracy |
| scikit-learn 1.10.0 | 3.13.13 | 931 ms | 814 ms | 1.1× | same answers | `metrics.py`: average_precision, calibration_error, confusion, log_loss, top_k_accuracy |
| scikit-learn 1.10.0 | 3.14.7 | 907 ms | 786 ms | 1.2× | same answers | `metrics.py`: average_precision, calibration_error, confusion, log_loss, top_k_accuracy |
| scikit-learn 1.10.0 | 3.15.2 | 900 ms | 786 ms | 1.1× | same answers | `metrics.py`: average_precision, calibration_error, confusion, log_loss, top_k_accuracy |

## PyTorch scoring

`torch_wer/`: PyTorch predicts; loops over arrays of token ids count the errors.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| torch 2.15.0, numpy 2.5.5 | 3.14.7 | 2.21 s | 679 ms | 3.3× | same answers | `scoring.py`: collapse_into, edit_distance |
| torch 2.15.0, numpy 2.5.5 | 3.15.2 | 2.07 s | 675 ms | 3.1× | same answers | `scoring.py`: collapse_into, edit_distance |

## NumPy Q-learning

`numpy_qlearning/`: reinforcement learning as loops over NumPy arrays.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| numpy 2.5.5 | 3.12.13 | 3.06 s | 156 ms | 19.6× | same answers | `learn.py`: greedy_steps, q_learning, values |
| numpy 2.5.5 | 3.13.13 | 3.38 s | 155 ms | 21.8× | same answers | `learn.py`: greedy_steps, q_learning, values |
| numpy 2.5.5 | 3.14.7 | 2.94 s | 154 ms | 19.2× | same answers | `learn.py`: greedy_steps, q_learning, values |
| numpy 2.5.5 | 3.15.2 | 2.95 s | 153 ms | 19.2× | same answers | `learn.py`: greedy_steps, q_learning, values |
| numpy 1.26.4 | 3.12.13 | 3.22 s | 194 ms | 16.6× | same answers | `learn.py`: greedy_steps, q_learning, values |
| NumPy 1.26 | 3.13.13 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |
| NumPy 1.26 | 3.14.7 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |
| NumPy 1.26 | 3.15.2 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |

## MLX character model

`mlx_chars/`: loops that fill NumPy arrays make the training rows; MLX trains on them.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| mlx 0.32.5, numpy 2.5.5 | 3.12.13 | 1.77 s | 582 ms | 3.0× | same answers | `data.py`: encode, pair_counts, reordered, shuffled, windows |
| mlx 0.32.5, numpy 2.5.5 | 3.13.13 | 1.91 s | 429 ms | 4.5× | same answers | `data.py`: encode, pair_counts, reordered, shuffled, windows |
| mlx 0.32.5, numpy 2.5.5 | 3.14.7 | 1.61 s | 424 ms | 3.8× | same answers | `data.py`: encode, pair_counts, reordered, shuffled, windows |
| mlx 0.32.5, numpy 2.5.5 | 3.15.2 | 1.65 s | 418 ms | 4.0× | same answers | `data.py`: encode, pair_counts, reordered, shuffled, windows |

## Transformers decoding

`hf_decode/`: Hugging Face models hand back float32 arrays; loops over them sample, tag and align.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| transformers 5.27.1, torch 2.15.0, numpy 2.5.5 | 3.14.7 | 1.72 s | 1.61 s | 1.1× | same answers | `decode.py`: align, nucleus, penalise_repeats, pick, softmax, viterbi |
| transformers 5.27.1, torch 2.15.0, numpy 2.5.5 | 3.15.2 | 1.74 s | 1.63 s | 1.1× | same answers | `decode.py`: align, nucleus, penalise_repeats, pick, softmax, viterbi |

## Models as classes

`class_models/`: k-means, a particle swarm and a Q-learning agent, each a class: their methods are compiled when first called.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| numpy 2.5.5 | 3.12.13 | 2.50 s | 183 ms | 13.7× | same answers | `models.py`: KMeans.fit, QAgent.learn, QAgent.way_out, Swarm.run |
| numpy 2.5.5 | 3.13.13 | 2.49 s | 184 ms | 13.5× | same answers | `models.py`: KMeans.fit, QAgent.learn, QAgent.way_out, Swarm.run |
| numpy 2.5.5 | 3.14.7 | 2.26 s | 178 ms | 12.7× | same answers | `models.py`: KMeans.fit, QAgent.learn, QAgent.way_out, Swarm.run |
| numpy 2.5.5 | 3.15.2 | 2.28 s | 177 ms | 12.9× | same answers | `models.py`: KMeans.fit, QAgent.learn, QAgent.way_out, Swarm.run |

## Worker pool

`workers/`: multiprocessing with spawned workers: every worker is a new Python process that imports the module for itself.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| standard library | 3.10.20 | 1.65 s | 134 ms | 12.3× | same answers | `primes.py`: count_between, is_prime |
| standard library | 3.11.15 | 1.13 s | 139 ms | 8.1× | same answers | `primes.py`: count_between, is_prime |
| standard library | 3.12.13 | 1.34 s | 149 ms | 9.0× | same answers | `primes.py`: count_between, is_prime |
| standard library | 3.13.13 | 1.63 s | 153 ms | 10.6× | same answers | `primes.py`: count_between, is_prime |
| standard library | 3.14.7 | 1.23 s | 154 ms | 8.0× | same answers | `primes.py`: count_between, is_prime |
| standard library | 3.15.2 | 1.06 s | 153 ms | 7.0× | same answers | `primes.py`: count_between, is_prime |
