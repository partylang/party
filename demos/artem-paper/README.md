# Guidance as Variance Matching, compiled by Party

This folder reproduces the two-dimensional experiments of

> Ali Backour, Artem Lukoianov, Frank Permenter, Tommi Jaakkola, Justin Solomon, Vincent Sitzmann.
> **Guidance as Variance Matching.** arXiv:2611.34801, 2026.
> [Project page](https://ottogin.github.io/vmg/) · [the authors' code](https://github.com/ottogin/guidance-as-variance-matching)

in one plain Python file, [`vmg.py`](vmg.py), with no dependencies. The same
file runs under CPython and compiles to ARM64 assembly with Party. Both print
the same 77 lines of numbers, character for character; the Party
binary does it **17.5× faster** (31.7 s against 1.8 s).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/speed-dark.svg">
  <img src="figures/speed-light.svg" alt="Bar chart: each of the six experiments runs 6.7 to 32.5 times faster as a Party binary than under CPython" width="100%">
</picture>

**[`demo.html`](demo.html) is the interactive version**: open it in a browser,
move the guidance scale and watch the guided predictions fill the posterior.
Every point in it was computed by the Party binary.

```
cd demos/artem-paper
python3 vmg.py                  # CPython
party vmg.py && ./vmg           # the same file as a native binary
python3 measure.py              # run both, compare the output, time them
python3 figures.py              # redraw the figures from that run
python3 build_demo.py           # rebuild demo.html from that run
```

## What the paper says

A diffusion model generates a sample by repeatedly predicting the clean
sample from a noisy one. *Guidance* combines two such predictions, a strong
one `D1` and a weaker one `D0` (the unconditional branch in classifier-free
guidance, a smaller model in autoguidance):

```
D_w = D0 + w (D1 - D0)                                  (equation 1)
```

with a scale `w` well above 1 that everybody picks by hand: 7.5 for Stable
Diffusion 1.5, for example. The paper explains what that number is doing and
derives it:

1. A model is trained to predict the *mean* of all clean samples that could
   have produced a noisy input. Means have less variance than the data.
2. A model trained on finitely many samples misses that mean by a random
   error, and across retrainings these errors scatter in a **scaled-down copy
   of the posterior covariance**: `Cov(D_N) = Cov(x0 | xt) / m` (equation 12).
3. Guidance stretches the difference of two such errors. At the right scale
   the guided prediction has the posterior's mean **and** covariance
   (equation 14): it behaves like a sample of the posterior, which is what a
   good sampler wants (equation 10).
4. That gives a rule with no tuning, **variance-matched guidance**: choose
   `w` so that guided predictions have the variance of the data. It is the
   root of a quadratic whose three coefficients are measured from a few
   hundred noised examples (equations 17 to 21).

The paper shows that this rule recovers the published scales of eleven models
(images, video, audio, motion). Those experiments need the pretrained models
and GPUs. Its figures 2 and 5a and one prediction of section 7 use a
two-dimensional example where everything can be computed exactly, and that is
what is reproduced here.

## What `vmg.py` does

The data is the paper's: a mixture of ten Gaussians (standard deviation 0.15)
on an ellipse with semi-axes 2 and 1. For this data the posterior
`p(x0 | xt)` is known in closed form, so its mean, its covariance and exact
samples are all available.

**One substitution.** The paper trains 7,168 small neural networks (four
layers, 40,000 steps each) to get its "models trained on N points". Party has
no automatic differentiation, and no need of it here: the function such a
network converges to is the exact posterior mean of its N training points,
which is one line of arithmetic. The paper draws this as the grey reference
curve of its figure 2e and reports that its Adam-trained networks stay within
8% of it up to N = 512. `vmg.py` uses that function as the model. Every other
quantity is computed as in the paper.

### 1. Predictions have less variance than the data (section 5.1)

The variance of the exact posterior mean over noisy inputs, as a fraction of
the data's variance, measured on 20,000 points and predicted by the law of
total variance:

| Noise level σ | 0.1 | 0.2 | 0.4 | 0.8 | 1.6 | 3.2 |
|---|---|---|---|---|---|---|
| Measured | 0.987 | 0.972 | 0.930 | 0.731 | 0.401 | 0.142 |
| Law of total variance | 0.994 | 0.982 | 0.926 | 0.735 | 0.401 | 0.142 |

The more noise, the more variance a perfect model's predictions are missing.

### 2. Retrained models, and what guidance does to them (figure 2)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/figure2-dark.svg">
  <img src="figures/figure2-light.svg" alt="Left: predictions of models trained on 64 and on 512 points form small clouds along the long axis of the posterior covariance. Right: guided predictions fill the posterior covariance ellipse" width="100%">
</picture>

One noisy input at σ = 0.4; for each training-set size N, 1,024 models, each
trained on its own N points (the paper's protocol). The exact posterior there
has mean (1.152, 0.786), total variance 0.2694 and its long axis at 158.7°.

| N | Mean of the predictions | Spread, as a fraction of the posterior's | Spread × N | Long axis | Effective samples m |
|---|---|---|---|---|---|
| 64 | (1.150, 0.782) | 0.0763 | 4.88 | 158.9° | 13.1 |
| 128 | (1.154, 0.784) | 0.0382 | 4.89 | 161.1° | 26.2 |
| 256 | (1.152, 0.786) | 0.0205 | 5.25 | 158.8° | 48.8 |
| 512 | (1.154, 0.786) | 0.0094 | 4.84 | 159.7° | 105.8 |
| 1,024 | (1.153, 0.786) | 0.0046 | 4.67 | 160.7° | 219.1 |
| 2,048 | (1.153, 0.785) | 0.0023 | 4.65 | 159.4° | 440.7 |
| 4,096 | (1.152, 0.786) | 0.0012 | 5.03 | 160.6° | 815.0 |

As the paper's figure 2e shows: the predictions are centred on the posterior
mean (equation 11), their spread falls as 1/N (the "× N" column is flat), and
it keeps the posterior's axis.

Then guidance on a weak and a strong model, at the scale `w*` that equation
14 gives from the two effective sample counts:

| Weak / strong | w* | Covariance of the guided predictions (xx, xy, yy) | Total, as a fraction of the posterior's | w* in the paper's figure 2 |
|---|---|---|---|---|
| The posterior itself | | (0.2174, -0.0762, 0.0520) | 1.000 | |
| 64 / 512 | 4.29 | (0.2122, -0.0677, 0.0528) | 0.984 | 3.86 |
| 64 / 512, no guidance | 1.00 | (0.0021, -0.0007, 0.0005) | 0.009 | |
| 64 / 512, the negative root | -2.51 | (0.2129, -0.0694, 0.0538) | 0.990 | |
| 256 / 2,048 | 7.52 | (0.2156, -0.0754, 0.0512) | 0.990 | 7.05 |
| 256 / 2,048, the negative root | -5.72 | (0.2162, -0.0758, 0.0512) | 0.992 | |

Two estimates of a mean, each with a spread of a few percent of the
posterior's, combine into a prediction with the posterior's full covariance,
entry by entry. The scales come out near the paper's (4.29 against 3.86, 7.52
against 7.05); the paper's are for trained networks, whose errors are a little
larger than those of the function they converge to. The quadratic's second,
negative root works too, which is the paper's "guidance works in both
directions" (section 7).

### 3. A checkpoint needs a larger scale than an independent model (equation 22)

If the weak model is an earlier checkpoint of the strong one, it has seen part
of the same training samples, their errors partly cancel in `D1 - D0`, and
guidance has to stretch a smaller difference further. Here the strong model
saw 512 points and the weak one either a fraction r of those (checkpoint) or
as many points of its own (independent):

| r | Scale, independent | Scale, checkpoint | Ratio, measured | Ratio, the paper's theory |
|---|---|---|---|---|
| 1/8 | 4.32 | 4.77 | 1.10 | 1.14 |
| 1/4 | 5.37 | 6.58 | 1.22 | 1.26 |
| 1/2 | 6.46 | 11.05 | 1.71 | 1.66 |
| 3/4 | 7.21 | 18.94 | 2.63 | 2.53 |

This is the dashed theory line of the paper's figure 1d, with measurements
that follow it.

### 4. The rule itself (equations 17 to 21)

One weak model (64 points) and one strong model (512 points), 1,024 noised
calibration examples per noise level, no sampling. `a`, `b`, `c` are the
measured coefficients of equation 18 and `w_VM` the root of equation 19:

| σ | Var[D1] / Var[x0] | w_VM(σ) | MSE-optimal w (equation 8) | Denoising error at w_VM, relative to w = 1 |
|---|---|---|---|---|
| 0.1 | 0.995 | 1.35 | 0.95 | 1.13× |
| 0.2 | 0.980 | 1.95 | 0.90 | 1.30× |
| 0.4 | 0.926 | 3.64 | 0.83 | 1.59× |
| 0.8 | 0.704 | 5.81 | 1.05 | 2.06× |
| 1.6 | 0.393 | 8.76 | 1.09 | 4.28× |
| 3.2 | 0.135 | 18.19 | 1.03 | 19.27× |

One constant for all levels (equation 21): **w_VM = 7.25**.

This is the paper's section 4 in one table. The scale that makes the
prediction most accurate is about 1: by that measure guidance should not be
used at all. The scales that match the variance are well above 1, they make
the prediction *worse* as a prediction (last column), and they are the ones
that work in practice.

### 5. Samplers that use the covariance need fewer steps (figure 5a)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/samplers-dark.svg">
  <img src="figures/samplers-light.svg" alt="Line chart on logarithmic axes: the sampler that adds noise with the posterior covariance reaches the noise floor in 32 steps, the mean-only sampler needs 64, and the full-posterior sampler is at the floor from one step" width="100%">
</picture>

Three samplers with the exact posterior, on the Euler noise grid of Stable
Diffusion 3.5: each step moves toward the posterior mean (DDIM, equation 7),
toward the mean plus noise with the posterior's covariance (equation 10), or
toward an exact posterior sample (equation 9). Squared MMD to the data with
the paper's kernel (bandwidth 0.3), 2,000 samples each, sharing their starting
noise. Exact data samples score at most 0.00033.

| Steps | Mean (DDIM) | Mean + covariance | Full posterior |
|---|---|---|---|
| 1 | 1.07426 | 0.05537 | 0.00018 |
| 2 | 0.32814 | 0.05020 | -0.00003 |
| 4 | 0.08205 | 0.02934 | -0.00013 |
| 8 | 0.01335 | 0.00798 | -0.00003 |
| 16 | 0.00183 | 0.00055 | 0.00015 |
| 32 | 0.00045 | 0.00011 | 0.00004 |
| 64 | 0.00012 | -0.00005 | 0.00008 |
| 128 | 0.00004 | 0.00000 | -0.00007 |
| 256 | 0.00003 | 0.00005 | 0.00003 |

The same ordering as the paper's figure: the full posterior is at the floor
from the first step. The sampler with the covariance is closer to the data
than the mean-only sampler at every step count above the floor (20 times
closer in one step, 3 times at 16 steps) and reaches the floor in half as
many steps (32 against 64). (The paper uses a million
samples per point; 2,000 puts the floor at about 3 × 10⁻⁴ instead of 10⁻⁴.)

## Performance

| Experiment | What runs | CPython 3.15.2 | Party | Speedup |
|---|---|---|---|---|
| `deficit` | Exact posterior at 120,000 noisy points | 0.37 s | 0.03 s | **13.6×** |
| `retrain` | 7,168 retrained models, up to 4,096 points each | 3.87 s | 0.58 s | **6.7×** |
| `checkpoint` | 12,288 models: checkpoints and independent ones | 1.48 s | 0.21 s | **7.0×** |
| `rule` | Fitting the rule at 6 noise levels | 0.44 s | 0.02 s | **26.9×** |
| `samplers` | Three samplers at 9 step counts, and the MMD of each | 11.06 s | 0.53 s | **20.8×** |
| `guided` | Guided sampling with two models (see below) | 14.47 s | 0.45 s | **32.5×** |
| **All six** | | **31.7 s** | **1.8 s** | **17.5×** |

Whole-process wall-clock times on Apple silicon, best of the runs, from
`python3 measure.py`. Compiling `vmg.py` takes 0.4 s and gives a
184 KB binary that links only the system library.

What makes this possible:

- **The output is identical.** Party's floats are the machine's doubles, its
  `math` calls the same C library, and its `random` is the same Mersenne
  Twister seeded the same way, so every one of the 77 lines matches
  CPython's to the last digit. `measure.py` fails if one differs.
- **No changes for the compiler.** The file is the Python one would write
  anyway: functions, lists of floats, tuples, a small class, f-strings. The
  type annotations on the functions are ordinary Python annotations.
- **Where the time goes.** The experiments are loops over points with a few
  float operations and an `exp` each, and random numbers. Compiled, a loop
  iteration over a list costs 1 to 2 ns; CPython spends 30 to 40 ns on the
  same line.

Writing this demo improved Party itself. Its profile showed that reading an
item of a global list took and returned a reference each time; the compiler
now drops such pairs when nothing in between can free the list, which made
these experiments about a third faster and helps every program. It also
turned up two real bugs, both fixed with tests: a float comparison could lose
a value that had to survive a function call, and the clock functions could
overwrite memory.

## What is not reproduced

- **The eleven pretrained models** (figure 1, tables 1 to 4) and the
  ImageNet experiments. They need the models, their datasets and GPUs; the
  authors' repository has them.
- **Trained networks.** As said above, the models here are the functions the
  paper's networks converge to. The paper's finding that real networks follow
  that function to within 8% up to N = 512 is taken from the paper, not
  re-measured.
- **One thing tried that did not work**, kept in the file as `vmg.py guided`
  and not part of the paper's 2D experiments: sampling with the weak and
  strong model of experiment 4 under the fitted scale. The samples get worse,
  not better (squared MMD 0.41 with the fitted constant against 0.0016 for the
  strong model alone). These stand-in models are a poor test of that: at high
  noise their two predictions differ by one fixed offset for all inputs,
  whereas the rule assumes errors that are independent from input to input,
  and the strong model alone is already close to the noise floor.

## Files

| File | What it is |
|---|---|
| [`vmg.py`](vmg.py) | The experiments. Plain Python, no imports beyond `math`, `random`, `sys`, `time`. |
| [`measure.py`](measure.py) | Compiles it, runs both versions, compares their output, writes `results.json` and `output.txt`. |
| [`figures.py`](figures.py) | Draws the three figures above from that run. |
| [`demo.html`](demo.html) | The interactive page: one self-contained file. [`build_demo.py`](build_demo.py) makes it from [`demo.template.html`](demo.template.html) and the binary's point clouds. |
| [`output.txt`](output.txt) | Everything the program prints. |
| [`results.json`](results.json) | The timings. |
