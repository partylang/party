"""Cleaning a noisy signal of 2 ** 18 samples through its spectrum, 40 times."""
import numpy as np

rng = np.random.default_rng(4)
t = np.arange(2 ** 18) / 48000
clean = np.sin(2 * np.pi * 440 * t) + 0.5 * np.sin(2 * np.pi * 1320 * t)
left = []
for round in range(40):
    noisy = clean + rng.normal(0, 1, t.size)
    spectrum = np.fft.rfft(noisy)
    strength = np.abs(spectrum)
    spectrum[strength < 0.05 * strength.max()] = 0
    left.append(np.sqrt(np.mean((np.fft.irfft(spectrum, t.size) - clean) ** 2)))
print(np.mean(left), np.argsort(strength)[-2:].tolist())
