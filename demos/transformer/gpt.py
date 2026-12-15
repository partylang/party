"""A transformer in plain Python: it is trained from random weights, then it writes.

Nothing is imported that computes: no NumPy, no PyTorch. The model is the
usual small GPT (token and position embeddings, blocks of causal self-attention
with several heads and a two-layer network, layer norms, residuals), the
gradients are worked out by hand, and Adam does the steps. Every number lives
in a flat list of floats, and every sum is a Python loop.

    python3 gpt.py          # CPython
    party gpt.py && ./gpt   # the same file as native code

Both print the same losses and the same text. The times go to stderr.

By itself it learns the few sentences below. Given a text file it learns that,
with a larger model, and keeps the last tenth of the file aside to be tested on:

    python3 fetch.py                                # Tiny Shakespeare, from Hugging Face
    ./gpt data/tiny_shakespeare.txt [steps]
"""
import math
import sys
import time

TEXT = (
    "the snake wrote a loop and the loop ran slow. "
    "the party came and the loop ran fast. "
    "the snake asked the party how the loop ran fast. "
    "the party said the loop is now a row of small steps for the chip. "
    "the snake wrote a sum and the sum ran slow. "
    "the party came and the sum ran fast. "
    "the snake asked the party how the sum ran fast. "
    "the party said the sum is now a row of small steps for the chip. "
    "the snake wrote a sort and the sort ran slow. "
    "the party came and the sort ran fast. "
    "the snake asked the party how the sort ran fast. "
    "the party said the sort is now a row of small steps for the chip. "
    "the snake said thank you and the party said any time. "
)

GIVEN = len(sys.argv) > 1       # a text file to learn
if GIVEN:
    with open(sys.argv[1]) as given:
        TEXT = given.read()

# ---- the sizes ---------------------------------------------------------------

CHARS = sorted(set(TEXT))
V = len(CHARS)                  # the vocabulary: one token for each character
T = 32 if GIVEN else 24         # how many tokens the model sees at once
D = 32 if GIVEN else 24         # the width of the model
H = 4 if GIVEN else 3           # attention heads
DH = D // H
L = 2                           # blocks
F = 4 * D                       # the width of the network inside a block
SCALE = 1.0 / math.sqrt(DH)

STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else (600 if GIVEN else 240)
BATCH = 8 if GIVEN else 6
RATE = 0.004 if GIVEN else 0.006
WRITE = 400 if GIVEN else 320   # characters the trained model writes
PROMPT = "First " if GIVEN else "the snake "

# ---- where each weight is, in the one list of weights --------------------------

# inside a block
LN1 = 0                         # gain, then bias
WQ = LN1 + 2 * D
WK = WQ + D * D
WV = WK + D * D
WO = WV + D * D
LN2 = WO + D * D
W1 = LN2 + 2 * D
B1 = W1 + F * D
W2 = B1 + F
B2 = W2 + D * F
BLOCK = B2 + D

WTE = 0                         # a row for each token
WPE = WTE + V * D               # a row for each position
BLOCKS = WPE + T * D
LNF = BLOCKS + L * BLOCK
WOUT = LNF + 2 * D
WEIGHTS = WOUT + V * D

# ---- where each value of a forward pass is, in the one list of values ----------

# inside a block
HIN = 0                         # what comes in: T rows of D
XH1 = HIN + T * D               # the same, normalised
INV1 = XH1 + T * D
A1 = INV1 + T                   # after the first layer norm
Q = A1 + T * D
K = Q + T * D
VV = K + T * D
ATT = VV + T * D                # H * T rows of T: who looks at whom
CTX = ATT + H * T * T
HMID = CTX + T * D              # after attention and its residual
XH2 = HMID + T * D
INV2 = XH2 + T * D
A2 = INV2 + T                   # after the second layer norm
U = A2 + T * D                  # inside the network: T rows of F
VALUES_BLOCK = U + T * F

XHF = T * D                     # after the last block, relative to its HIN
INVF = XHF + T * D
FOUT = INVF + T
PROBS = FOUT + T * D            # T rows of V
VALUES = L * VALUES_BLOCK + PROBS + T * V


def uniform(rng):
    """The next number in [0, 1) from a small generator of our own, the same everywhere."""
    rng[0] = (rng[0] * 1103515245 + 12345) % 2147483648
    return rng[0] / 2147483648.0


def start(rng):
    """Random weights: the matrices small and even, the gains one, the biases zero."""
    p = [0.0] * WEIGHTS
    for i in range(WTE, BLOCKS):
        p[i] = (uniform(rng) - 0.5) * 0.2
    for layer in range(L):
        base = BLOCKS + layer * BLOCK
        for i in range(D):
            p[base + LN1 + i] = 1.0
            p[base + LN2 + i] = 1.0
        wide = 1.0 / math.sqrt(D)
        for i in range(base + WQ, base + LN2):
            p[i] = (uniform(rng) - 0.5) * 2.0 * wide
        for i in range(base + W1, base + B1):
            p[i] = (uniform(rng) - 0.5) * 2.0 * wide
        narrow = 1.0 / math.sqrt(F)
        for i in range(base + W2, base + B2):
            p[i] = (uniform(rng) - 0.5) * 2.0 * narrow
    for i in range(D):
        p[LNF + i] = 1.0
    for i in range(WOUT, WEIGHTS):
        p[i] = (uniform(rng) - 0.5) * 2.0 / math.sqrt(D)
    return p


# ---- the pieces, each with the piece that sends its gradient back ---------------

def linear(p, w, a, x, y, rows, n_in, n_out):
    """a[y] = W a[x], for each row."""
    for r in range(rows):
        xr = x + r * n_in
        yr = y + r * n_out
        for j in range(n_out):
            wj = w + j * n_in
            s = 0.0
            for i in range(n_in):
                s += p[wj + i] * a[xr + i]
            a[yr + j] = s


def linear_back(p, g, w, a, da, x, y, rows, n_in, n_out):
    """From the gradient at y: adds the gradient of W to g, and the gradient at x to da."""
    for r in range(rows):
        xr = x + r * n_in
        yr = y + r * n_out
        for j in range(n_out):
            d = da[yr + j]
            wj = w + j * n_in
            for i in range(n_in):
                g[wj + i] += d * a[xr + i]
                da[xr + i] += d * p[wj + i]


def norm(p, gain, a, x, hat, inv, y, rows):
    """Layer norm: each row to mean zero and spread one, then a gain and a bias."""
    for r in range(rows):
        xr = x + r * D
        mean = 0.0
        for i in range(D):
            mean += a[xr + i]
        mean /= D
        spread = 0.0
        for i in range(D):
            c = a[xr + i] - mean
            spread += c * c
        scale = 1.0 / math.sqrt(spread / D + 0.00001)
        a[inv + r] = scale
        for i in range(D):
            xh = (a[xr + i] - mean) * scale
            a[hat + r * D + i] = xh
            a[y + r * D + i] = p[gain + i] * xh + p[gain + D + i]


def norm_back(p, g, gain, a, da, x, hat, inv, y, rows):
    for r in range(rows):
        hr = hat + r * D
        yr = y + r * D
        m1 = 0.0
        m2 = 0.0
        for i in range(D):
            d = da[yr + i]
            xh = a[hr + i]
            g[gain + i] += d * xh
            g[gain + D + i] += d
            dxh = d * p[gain + i]
            m1 += dxh
            m2 += dxh * xh
        m1 /= D
        m2 /= D
        scale = a[inv + r]
        xr = x + r * D
        for i in range(D):
            da[xr + i] += scale * (da[yr + i] * p[gain + i] - m1 - a[hr + i] * m2)


def attend(a, q, k, v, att, ctx, rows):
    """Each position looks back over the ones before it, once for each head."""
    for h in range(H):
        qh = q + h * DH
        kh = k + h * DH
        vh = v + h * DH
        ch = ctx + h * DH
        ah = att + h * T * T
        # every position's query against every position's key
        for t in range(rows):
            for s in range(rows):
                score = 0.0
                for i in range(DH):
                    score += a[qh + t * D + i] * a[kh + s * D + i]
                a[ah + t * T + s] = score
        # shares that add up to one over the positions up to this one; the later ones get nothing
        for t in range(rows):
            row = ah + t * T
            top = -1e30
            for s in range(t + 1):
                score = a[row + s] * SCALE
                a[row + s] = score
                if score > top:
                    top = score
            total = 0.0
            for s in range(t + 1):
                e = math.exp(a[row + s] - top)
                a[row + s] = e
                total += e
            for s in range(t + 1):
                a[row + s] /= total
            for s in range(t + 1, rows):
                a[row + s] = 0.0
        # each position's context: the values, by those shares
        for t in range(rows):
            for i in range(DH):
                c = 0.0
                for s in range(rows):
                    c += a[ah + t * T + s] * a[vh + s * D + i]
                a[ch + t * D + i] = c


def attend_back(a, da, q, k, v, att, ctx, rows):
    for h in range(H):
        qh = q + h * DH
        kh = k + h * DH
        vh = v + h * DH
        ch = ctx + h * DH
        ah = att + h * T * T
        for t in range(rows):                       # to the values
            for s in range(rows):
                for i in range(DH):
                    da[vh + s * D + i] += a[ah + t * T + s] * da[ch + t * D + i]
        for t in range(rows):                       # to the shares
            for s in range(rows):
                d = 0.0
                for i in range(DH):
                    d += da[ch + t * D + i] * a[vh + s * D + i]
                da[ah + t * T + s] = d
        for t in range(rows):                       # through the softmax, to the scores
            row = ah + t * T
            dot = 0.0
            for s in range(t + 1):
                dot += a[row + s] * da[row + s]
            for s in range(t + 1):
                da[row + s] = a[row + s] * (da[row + s] - dot) * SCALE
            for s in range(t + 1, rows):
                da[row + s] = 0.0
        for t in range(rows):                       # to the queries and the keys
            for s in range(rows):
                for i in range(DH):
                    da[qh + t * D + i] += da[ah + t * T + s] * a[kh + s * D + i]
                    da[kh + s * D + i] += da[ah + t * T + s] * a[qh + t * D + i]


def forward(p, a, tokens, rows):
    """Runs the model on `rows` tokens. Leaves in a[PROBS...] what it expects next, after each of them."""
    for t in range(rows):
        row = WTE + tokens[t] * D
        for i in range(D):
            a[t * D + i] = p[row + i] + p[WPE + t * D + i]
    for layer in range(L):
        w = BLOCKS + layer * BLOCK
        o = layer * VALUES_BLOCK
        norm(p, w + LN1, a, o + HIN, o + XH1, o + INV1, o + A1, rows)
        linear(p, w + WQ, a, o + A1, o + Q, rows, D, D)
        linear(p, w + WK, a, o + A1, o + K, rows, D, D)
        linear(p, w + WV, a, o + A1, o + VV, rows, D, D)
        attend(a, o + Q, o + K, o + VV, o + ATT, o + CTX, rows)
        linear(p, w + WO, a, o + CTX, o + HMID, rows, D, D)
        for i in range(rows * D):
            a[o + HMID + i] += a[o + HIN + i]
        norm(p, w + LN2, a, o + HMID, o + XH2, o + INV2, o + A2, rows)
        linear(p, w + W1, a, o + A2, o + U, rows, D, F)
        for t in range(rows):
            for j in range(F):
                u = a[o + U + t * F + j] + p[w + B1 + j]
                a[o + U + t * F + j] = u if u > 0.0 else 0.0
        out = o + VALUES_BLOCK              # the next block's HIN
        linear(p, w + W2, a, o + U, out, rows, F, D)
        for t in range(rows):
            for i in range(D):
                a[out + t * D + i] += p[w + B2 + i] + a[o + HMID + t * D + i]
    o = L * VALUES_BLOCK
    norm(p, LNF, a, o, o + XHF, o + INVF, o + FOUT, rows)
    linear(p, WOUT, a, o + FOUT, o + PROBS, rows, D, V)
    for t in range(rows):
        row = o + PROBS + t * V
        top = a[row]
        for j in range(1, V):
            if a[row + j] > top:
                top = a[row + j]
        total = 0.0
        for j in range(V):
            e = math.exp(a[row + j] - top)
            a[row + j] = e
            total += e
        for j in range(V):
            a[row + j] /= total


def backward(p, g, a, da, tokens, targets, rows, weight):
    """After forward(): adds to g the gradient of the loss on this sequence, times `weight`."""
    for i in range(VALUES):
        da[i] = 0.0
    o = L * VALUES_BLOCK
    for t in range(rows):
        row = o + PROBS + t * V
        for j in range(V):
            da[row + j] = a[row + j] * weight
        da[row + targets[t]] -= weight
    linear_back(p, g, WOUT, a, da, o + FOUT, o + PROBS, rows, D, V)
    norm_back(p, g, LNF, a, da, o, o + XHF, o + INVF, o + FOUT, rows)
    for back in range(L):
        layer = L - 1 - back
        w = BLOCKS + layer * BLOCK
        o = layer * VALUES_BLOCK
        out = o + VALUES_BLOCK
        linear_back(p, g, w + W2, a, da, o + U, out, rows, F, D)
        for t in range(rows):
            for i in range(D):
                d = da[out + t * D + i]
                g[w + B2 + i] += d
                da[o + HMID + t * D + i] += d
        for t in range(rows):
            for j in range(F):
                at = o + U + t * F + j
                if a[at] <= 0.0:
                    da[at] = 0.0
                g[w + B1 + j] += da[at]
        linear_back(p, g, w + W1, a, da, o + A2, o + U, rows, D, F)
        norm_back(p, g, w + LN2, a, da, o + HMID, o + XH2, o + INV2, o + A2, rows)
        linear_back(p, g, w + WO, a, da, o + CTX, o + HMID, rows, D, D)
        for i in range(rows * D):
            da[o + HIN + i] += da[o + HMID + i]
        attend_back(a, da, o + Q, o + K, o + VV, o + ATT, o + CTX, rows)
        linear_back(p, g, w + WQ, a, da, o + A1, o + Q, rows, D, D)
        linear_back(p, g, w + WK, a, da, o + A1, o + K, rows, D, D)
        linear_back(p, g, w + WV, a, da, o + A1, o + VV, rows, D, D)
        norm_back(p, g, w + LN1, a, da, o + HIN, o + XH1, o + INV1, o + A1, rows)
    for t in range(rows):
        row = WTE + tokens[t] * D
        for i in range(D):
            d = da[t * D + i]
            g[row + i] += d
            g[WPE + t * D + i] += d


def loss_of(a, targets, rows):
    """After forward(): how surprised the model was by the targets, on average."""
    o = L * VALUES_BLOCK + PROBS
    total = 0.0
    for t in range(rows):
        total -= math.log(a[o + t * V + targets[t]])
    return total / rows


# ---- training, and writing ----------------------------------------------------

def train(p, data, most, rng, steps, report):
    """Adam, on `steps` batches of BATCH stretches of the first `most` tokens. Returns the loss of each step."""
    g = [0.0] * WEIGHTS
    m = [0.0] * WEIGHTS
    v = [0.0] * WEIGHTS
    a = [0.0] * VALUES
    da = [0.0] * VALUES
    tokens = [0] * T
    targets = [0] * T
    losses = []
    b1 = 0.9
    b2 = 0.99
    p1 = 1.0
    p2 = 1.0
    for step in range(steps):
        for i in range(WEIGHTS):
            g[i] = 0.0
        loss = 0.0
        for _ in range(BATCH):
            at = int(uniform(rng) * (most - T - 1))
            for t in range(T):
                tokens[t] = data[at + t]
                targets[t] = data[at + t + 1]
            forward(p, a, tokens, T)
            loss += loss_of(a, targets, T)
            backward(p, g, a, da, tokens, targets, T, 1.0 / (T * BATCH))
        loss /= BATCH
        losses.append(loss)
        p1 *= b1
        p2 *= b2
        rate = RATE * (1.0 - step / steps * 0.9)         # the steps get smaller towards the end
        for i in range(WEIGHTS):
            gi = g[i]
            m[i] = b1 * m[i] + (1.0 - b1) * gi
            v[i] = b2 * v[i] + (1.0 - b2) * gi * gi
            p[i] -= rate * (m[i] / (1.0 - p1)) / (math.sqrt(v[i] / (1.0 - p2)) + 1e-8)
        if report > 0 and (step % report == 0 or step == steps - 1):
            print("step", step, "loss", round(loss, 4))
    return losses


def test(p, data, first, windows):
    """The loss on `windows` stretches of the text from `first` on, spread evenly: text the training never saw."""
    a = [0.0] * VALUES
    tokens = [0] * T
    targets = [0] * T
    total = 0.0
    for n in range(windows):
        at = first + n * (len(data) - first - T - 1) // windows
        for t in range(T):
            tokens[t] = data[at + t]
            targets[t] = data[at + t + 1]
        forward(p, a, tokens, T)
        total += loss_of(a, targets, T)
    return total / windows


def write(p, prompt, count, rng):
    """The model continues `prompt` by `count` tokens, one at a time, picking among its likelier guesses."""
    a = [0.0] * VALUES
    out = list(prompt)
    window = [0] * T
    for _ in range(count):
        rows = len(out) if len(out) < T else T
        first = len(out) - rows
        for t in range(rows):
            window[t] = out[first + t]
        forward(p, a, window, rows)
        row = L * VALUES_BLOCK + PROBS + (rows - 1) * V
        total = 0.0
        for j in range(V):
            total += a[row + j] * a[row + j]             # squared: the likelier guesses count for more
        pick = uniform(rng) * total
        chosen = V - 1
        for j in range(V):
            pick -= a[row + j] * a[row + j]
            if pick < 0.0:
                chosen = j
                break
        out.append(chosen)
    return out


def main():
    index = {}
    for i in range(V):
        index[CHARS[i]] = i
    data = [index[c] for c in TEXT]
    rng = [20261215]
    p = start(rng)
    print("a transformer of", WEIGHTS, "weights:", L, "blocks,", H, "heads, width", D, "context", T, "vocabulary", V)

    most = len(data) * 9 // 10 if GIVEN else len(data)      # of a given text, the last tenth is kept aside
    began = time.perf_counter()
    losses = train(p, data, most, rng, STEPS, STEPS // 6)
    trained = time.perf_counter() - began
    recent = losses[STEPS - 20:] if STEPS >= 20 else losses
    print("loss", round(losses[0], 4), "at the start,", round(sum(recent) / len(recent), 4), "over the last", len(recent), "of", STEPS, "steps")
    if GIVEN:
        print("loss", round(test(p, data, most, 200), 4), "on text kept aside")

    prompt = [index[c] for c in PROMPT]
    began = time.perf_counter()
    out = write(p, prompt, WRITE, rng)
    wrote = time.perf_counter() - began
    print("".join([CHARS[t] for t in out]))

    print("training:", round(trained, 3), "s for", STEPS * BATCH * T, "tokens", file=sys.stderr)
    print("writing: ", round(wrote, 3), "s for", WRITE, "tokens", file=sys.stderr)


if __name__ == "__main__":
    main()
