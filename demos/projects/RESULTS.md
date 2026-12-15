# Results

`python3 demos/projects/matrix.py`, 2026-12-15, Party 0.1.0, on arm64 macOS 26.7.3.

Each row is one project on one Python with one version of its framework, run twice: on plain Python, and boosted (`python -m party.boost`: Python, with Party compiling the project's own modules as they are imported). "Same answers" means every reply of the server, or everything the program printed, was identical in the two runs.

**66 of 72 cells ran boosted with the same answers and something compiled.** 6 not installed.

For servers the time is for the requests listed in `matrix.py` (median of three each, after a first call); for programs it is the whole run, start to exit, imports included: the middle time of three runs, after one run that is not timed, plain and boosted alike (Python fills its caches on a first run, and Party compiles a module the first time it is imported and keeps the result).

Pythons used: 3.10.20 (`/Users/gadre/.pyenv/versions/3.10.20/bin/python`), 3.11.15 (`/Users/gadre/.pyenv/versions/3.11.15/bin/python`), 3.12.13 (`/Users/gadre/.pyenv/versions/3.12.13/bin/python`), 3.13.13 (`/Users/gadre/.pyenv/versions/3.13.13/bin/python`), 3.14.7 (`/opt/homebrew/bin/python3.14`), 3.15.2 (`/opt/homebrew/bin/python3.15`).

## Django

`django_shop/`: runserver, with Django's reloader: the server is a child process of the one Mode starts.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| django 4.2.30 | 3.12.13 | 69 ms | 3 ms | 19.9× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 4.2.30 | 3.13.13 | 88 ms | 4 ms | 24.3× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 4.2.30 | 3.14.7 | 76 ms | 4 ms | 18.2× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 4.2.30 | 3.15.2 | 80 ms | 4 ms | 22.3× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 5.2.20 | 3.12.13 | 66 ms | 4 ms | 18.5× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 5.2.20 | 3.13.13 | 86 ms | 3 ms | 26.4× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 5.2.20 | 3.14.7 | 69 ms | 3 ms | 20.7× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 5.2.20 | 3.15.2 | 72 ms | 3 ms | 20.9× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 6.1.4 | 3.12.13 | 67 ms | 3 ms | 19.7× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 6.1.4 | 3.13.13 | 87 ms | 3 ms | 26.4× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 6.1.4 | 3.14.7 | 70 ms | 3 ms | 21.2× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |
| django 6.1.4 | 3.15.2 | 71 ms | 4 ms | 17.4× | same answers | `catalog/pricing.py`: bulk_price, count_valid, luhn_valid, price_table |

## FastAPI

`fastapi_scores/`: uvicorn, one process.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| fastapi 0.168.1, uvicorn 0.57.0 | 3.12.13 | 34 ms | 2 ms | 16.0× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.168.1, uvicorn 0.57.0 | 3.13.13 | 42 ms | 2 ms | 18.2× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.168.1, uvicorn 0.57.0 | 3.14.7 | 39 ms | 3 ms | 14.8× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.168.1, uvicorn 0.57.0 | 3.15.2 | 37 ms | 2 ms | 16.0× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.110.3, uvicorn 0.57.0 | 3.12.13 | 38 ms | 2 ms | 15.5× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.110.3, uvicorn 0.57.0 | 3.13.13 | 36 ms | 2 ms | 14.8× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.110.3, uvicorn 0.57.0 | 3.14.7 | 38 ms | 3 ms | 15.1× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.110.3, uvicorn 0.57.0 | 3.15.2 | 41 ms | 3 ms | 14.1× | same answers | `scoring.py`: moving_average, score, spread, walk |

## FastAPI, 2 workers

`fastapi_scores/`: uvicorn with two worker processes, each a new Python that imports the app for itself.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| fastapi 0.168.1, uvicorn 0.57.0 | 3.12.13 | 39 ms | 2 ms | 15.8× | same answers | `scoring.py`: moving_average, score, spread, walk |
| fastapi 0.168.1, uvicorn 0.57.0 | 3.14.7 | 39 ms | 2 ms | 17.1× | same answers | `scoring.py`: moving_average, score, spread, walk |

## Flask

`flask_text/`: Flask's own development server.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| flask 3.1.3 | 3.12.13 | 96 ms | 33 ms | 2.9× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 3.1.3 | 3.13.13 | 108 ms | 35 ms | 3.1× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 3.1.3 | 3.14.7 | 75 ms | 34 ms | 2.2× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 3.1.3 | 3.15.2 | 79 ms | 34 ms | 2.3× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 2.3.3 | 3.12.13 | 95 ms | 34 ms | 2.8× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 2.3.3 | 3.13.13 | 107 ms | 33 ms | 3.2× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 2.3.3 | 3.14.7 | 75 ms | 33 ms | 2.3× | same answers | `textstats.py`: edit_distance, nearest, total_distance |
| flask 2.3.3 | 3.15.2 | 78 ms | 32 ms | 2.4× | same answers | `textstats.py`: edit_distance, nearest, total_distance |

## PyTorch

`torch_train/`: plain-Python loops make the data, PyTorch trains on it.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| torch 2.15.0 | 3.12.13 | 1.65 s | 1.49 s | 1.1× | same answers | `features.py`: escape_count, inside, labels |
| torch 2.15.0 | 3.13.13 | 1.62 s | 1.39 s | 1.2× | same answers | `features.py`: escape_count, inside, labels |
| torch 2.15.0 | 3.14.7 | 1.63 s | 1.38 s | 1.2× | same answers | `features.py`: escape_count, inside, labels |
| torch 2.15.0 | 3.15.2 | 1.55 s | 1.36 s | 1.1× | same answers | `features.py`: escape_count, inside, labels |

## NumPy pipeline

`numpy_pipeline/`: a command-line program with argparse.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| numpy 2.5.5 | 3.12.13 | 410 ms | 304 ms | 1.4× | same answers | `stats.py`: histogram, longest_run, readings |
| numpy 2.5.5 | 3.13.13 | 420 ms | 304 ms | 1.4× | same answers | `stats.py`: histogram, longest_run, readings |
| numpy 2.5.5 | 3.14.7 | 376 ms | 306 ms | 1.2× | same answers | `stats.py`: histogram, longest_run, readings |
| numpy 2.5.5 | 3.15.2 | 377 ms | 242 ms | 1.6× | same answers | `stats.py`: histogram, longest_run, readings |
| numpy 1.26.4 | 3.12.13 | 478 ms | 371 ms | 1.3× | same answers | `stats.py`: histogram, longest_run, readings |
| NumPy 1.26 | 3.13.13 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |
| NumPy 1.26 | 3.14.7 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |
| NumPy 1.26 | 3.15.2 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |

## scikit-learn report

`sklearn_report/`: scikit-learn trains and predicts; loops over its arrays make the report.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| scikit-learn 1.10.0 | 3.12.13 | 1.23 s | 910 ms | 1.3× | same answers | `metrics.py`: average_precision, calibration_error, confusion, log_loss, top_k_accuracy |
| scikit-learn 1.10.0 | 3.13.13 | 961 ms | 852 ms | 1.1× | same answers | `metrics.py`: average_precision, calibration_error, confusion, log_loss, top_k_accuracy |
| scikit-learn 1.10.0 | 3.14.7 | 936 ms | 810 ms | 1.2× | same answers | `metrics.py`: average_precision, calibration_error, confusion, log_loss, top_k_accuracy |
| scikit-learn 1.10.0 | 3.15.2 | 932 ms | 817 ms | 1.1× | same answers | `metrics.py`: average_precision, calibration_error, confusion, log_loss, top_k_accuracy |

## PyTorch scoring

`torch_wer/`: PyTorch predicts; loops over arrays of token ids count the errors.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| torch 2.15.0, numpy 2.5.5 | 3.14.7 | 2.26 s | 720 ms | 3.1× | same answers | `scoring.py`: collapse_into, edit_distance |
| torch 2.15.0, numpy 2.5.5 | 3.15.2 | 2.11 s | 712 ms | 3.0× | same answers | `scoring.py`: collapse_into, edit_distance |

## NumPy Q-learning

`numpy_qlearning/`: reinforcement learning as loops over NumPy arrays.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| numpy 2.5.5 | 3.12.13 | 3.13 s | 166 ms | 18.9× | same answers | `learn.py`: greedy_steps, q_learning, values |
| numpy 2.5.5 | 3.13.13 | 3.57 s | 165 ms | 21.6× | same answers | `learn.py`: greedy_steps, q_learning, values |
| numpy 2.5.5 | 3.14.7 | 3.08 s | 163 ms | 18.9× | same answers | `learn.py`: greedy_steps, q_learning, values |
| numpy 2.5.5 | 3.15.2 | 2.96 s | 164 ms | 18.0× | same answers | `learn.py`: greedy_steps, q_learning, values |
| numpy 1.26.4 | 3.12.13 | 3.42 s | 217 ms | 15.8× | same answers | `learn.py`: greedy_steps, q_learning, values |
| NumPy 1.26 | 3.13.13 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |
| NumPy 1.26 | 3.14.7 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |
| NumPy 1.26 | 3.15.2 |  |  |  | not installed. pip could not install numpy==1.26.*: ERROR: No matching distribution found for numpy==1.26.* |  |

## MLX character model

`mlx_chars/`: loops that fill NumPy arrays make the training rows; MLX trains on them.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| mlx 0.32.5, numpy 2.5.5 | 3.12.13 | 1.90 s | 520 ms | 3.6× | same answers | `data.py`: encode, pair_counts, reordered, shuffled, windows |
| mlx 0.32.5, numpy 2.5.5 | 3.13.13 | 1.81 s | 515 ms | 3.5× | same answers | `data.py`: encode, pair_counts, reordered, shuffled, windows |
| mlx 0.32.5, numpy 2.5.5 | 3.14.7 | 1.76 s | 501 ms | 3.5× | same answers | `data.py`: encode, pair_counts, reordered, shuffled, windows |
| mlx 0.32.5, numpy 2.5.5 | 3.15.2 | 1.78 s | 512 ms | 3.5× | same answers | `data.py`: encode, pair_counts, reordered, shuffled, windows |

## Transformers decoding

`hf_decode/`: Hugging Face models hand back float32 arrays; loops over them sample, tag and align.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| transformers 5.27.1, torch 2.15.0, numpy 2.5.5 | 3.14.7 | 1.80 s | 1.72 s | 1.0× | same answers | `decode.py`: align, nucleus, penalise_repeats, pick, softmax, viterbi |
| transformers 5.27.1, torch 2.15.0, numpy 2.5.5 | 3.15.2 | 1.83 s | 1.68 s | 1.1× | same answers | `decode.py`: align, nucleus, penalise_repeats, pick, softmax, viterbi |

## Models as classes

`class_models/`: k-means, a particle swarm and a Q-learning agent, each a class: their methods are compiled when first called.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| numpy 2.5.5 | 3.12.13 | 2.50 s | 194 ms | 12.9× | same answers | `models.py`: KMeans.fit, QAgent.learn, QAgent.way_out, Swarm.run |
| numpy 2.5.5 | 3.13.13 | 2.53 s | 196 ms | 12.9× | same answers | `models.py`: KMeans.fit, QAgent.learn, QAgent.way_out, Swarm.run |
| numpy 2.5.5 | 3.14.7 | 2.32 s | 188 ms | 12.3× | same answers | `models.py`: KMeans.fit, QAgent.learn, QAgent.way_out, Swarm.run |
| numpy 2.5.5 | 3.15.2 | 2.36 s | 187 ms | 12.6× | same answers | `models.py`: KMeans.fit, QAgent.learn, QAgent.way_out, Swarm.run |

## Worker pool

`workers/`: multiprocessing with spawned workers: every worker is a new Python process that imports the module for itself.

| Framework | Python | Plain | Boosted | Faster | Result | Compiled to assembly |
|---|---|---:|---:|---:|---|---|
| standard library | 3.10.20 | 1.83 s | 138 ms | 13.2× | same answers | `primes.py`: count_between, is_prime |
| standard library | 3.11.15 | 1.27 s | 144 ms | 8.8× | same answers | `primes.py`: count_between, is_prime |
| standard library | 3.12.13 | 1.47 s | 156 ms | 9.4× | same answers | `primes.py`: count_between, is_prime |
| standard library | 3.13.13 | 1.83 s | 157 ms | 11.6× | same answers | `primes.py`: count_between, is_prime |
| standard library | 3.14.7 | 1.33 s | 158 ms | 8.4× | same answers | `primes.py`: count_between, is_prime |
| standard library | 3.15.2 | 1.14 s | 157 ms | 7.3× | same answers | `primes.py`: count_between, is_prime |
