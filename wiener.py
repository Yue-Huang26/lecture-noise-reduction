import numpy as np
from scipy import signal

FS = 16000
N_FFT = 512
HOP = 128
WIN = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT))  # sqrt Hann


def stft(x):
    # Y[m, k]: frame m, frequency bin k
    Y = signal.stft(x, FS, window=WIN, nperseg=N_FFT, noverlap=N_FFT - HOP)[2]
    return Y.T   # scipy gives [bin, frame]


def istft(Y, length):
    x = signal.istft(Y.T, FS, window=WIN, nperseg=N_FFT, noverlap=N_FFT - HOP)[1]
    return x[:length]


# Track the noise PSD sigma_d^2[m, k] with the speech presence probability.
def noise_psd_spp(Y, fs=FS, hop=HOP, init_segment=0.1, xi_db=15.0, eps=1e-12):
    """
    Gerkmann & Hendriks, "Unbiased MMSE-based noise power estimation with low complexity and low tracking delay", IEEE TASLP 2012.
    """
    power = np.abs(Y) ** 2

    # alpha: parameters of the moving averages. The paper gives 0.8 and 0.9 for a 16 ms hop.
    hop_seconds = hop / fs
    reference_hop_seconds = 0.016
    alpha_psd = 0.8 ** (hop_seconds / reference_hop_seconds)
    alpha_spp = 0.9 ** (hop_seconds / reference_hop_seconds)

    # prior SNR
    xi = 10.0 ** (xi_db / 10.0)
    xi_ratio = xi / (1.0 + xi)

    # initialization of noise estimation: the average of the power of Y over the init_segment
    n_init = max(1, int(init_segment * fs / hop))
    noise = np.maximum(np.mean(power[:n_init], axis=0), eps)
    # p_h1_mean: the moving average of the probability of the hypothesis H1 (speech is present)
    p_h1_mean = np.full(power.shape[1], 0.5)

    out = np.empty_like(power)
    for m in range(power.shape[0]):
        # posteriori SNR
        snr_post = power[m] / np.maximum(noise, eps)
        # the estimation of the probability of H1
        p_h1 = 1.0 / (1.0 + (1.0 + xi) * np.exp(-xi_ratio * snr_post))
        # smooth the p_h1
        p_h1_mean = alpha_spp * p_h1_mean + (1.0 - alpha_spp) * p_h1
        # prevent stagnation when speech probability remains near one.
        p_h1 = np.where(p_h1_mean > 0.99, np.minimum(p_h1, 0.99), p_h1)
        # noise estimate
        estimate = p_h1 * noise + (1.0 - p_h1) * power[m]
        noise = alpha_psd * noise + (1.0 - alpha_psd) * estimate
        out[m] = noise
    return out


# compute the Wiener gain from the noise PSD sigma_d2 and the noisy STFT Y
def wiener_gain(Y, sigma_d2, alpha=0.98, floor_db=-15.0, xi_min_db=-25.0):
    power = np.abs(Y) ** 2
    gain = np.empty_like(power)
    prev_clean_pow = np.zeros(power.shape[1])
    for m in range(len(power)):
        xi = alpha * prev_clean_pow / sigma_d2[m] + (1.0 - alpha) * np.maximum(power[m] / sigma_d2[m] - 1.0, 0.0)
        xi = np.maximum(xi, 10.0 ** (xi_min_db / 10.0))
        g = xi / (1.0 + xi)
        prev_clean_pow = g ** 2 * power[m]
        gain[m] = np.maximum(g, 10.0 ** (floor_db / 20.0))
    return gain


def wiener(y, fs=FS):
    y = np.asarray(y, dtype=np.float64)
    Y = stft(y)
    return istft(wiener_gain(Y, noise_psd_spp(Y, fs)) * Y, len(y))
