from math import gcd
from pathlib import Path


import numpy as np
import torch
from df.enhance import enhance
from torchaudio.functional import resample
from scipy.io import wavfile
from scipy.signal import resample_poly

# audio sampling rates (Hz)
FS = 16000
# DeepFilterNet's sampling rate
MODEL_FS = 48000

# name: (file, end of test region in seconds, end of validation region in seconds)
RECORDINGS = {
    "lecture": ("clean/lecture.wav", 600, 1020),
    "simulation_acceleration": ("clean/simulation_acceleration.wav", 180, 240),
}
# test samples must be in the test split; these are used in my prelliminary experiments to listen to the denoised output
FORCED_TEST = ["musan/noise/sound-bible/noise-sound-bible-%s.wav" % n for n in ("0048", "0049", "0075", "0076")]
# my own noise recording
STREET = "noise/street.wav"


def load_audio(path):
    fs, x = wavfile.read(str(path))
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float64) / float(2 ** (8 * x.dtype.itemsize - 1))
    if x.ndim == 2:
        x = x.mean(axis=1)
    if fs != FS:
        g = gcd(int(fs), FS)
        x = resample_poly(x, FS // g, int(fs) // g)
    return x.astype(np.float32)


# load clean speech, split into test / val / train regions
def load_clean(data, name):
    path, test_end, val_end = RECORDINGS[name]
    x = load_audio(Path(data) / path)
    return {"test": x[:test_end * FS], "val": x[test_end * FS:val_end * FS], "train": x[val_end * FS:]}


# split noise files into test / val / train
def noise_split(data, seed=0):
    root = Path(data)
    files = sorted(str(p.relative_to(root)) for p in (root / "musan/noise").glob("*/*.wav"))
    rest = [f for f in files if f not in FORCED_TEST]
    rest = [rest[i] for i in np.random.default_rng(seed).permutation(len(rest))]
    n = len(files) // 10
    k = n - len(FORCED_TEST)
    return {"test": sorted(FORCED_TEST + rest[:k]) + [STREET], "val": sorted(rest[k:k + n]), "train": sorted(rest[k + n:])}


def load_noise(path):
    d = load_audio(path)
    d = d - d.mean()
    return d if len(d) >= FS // 10 and np.sqrt(np.mean(d ** 2)) > 1e-5 else None


# upsample 16 kHz to 48 kHz for DeepFilterNet
def to48(x16):
    return resample(torch.from_numpy(np.ascontiguousarray(x16)), FS, MODEL_FS).numpy()


# denoise a 16 kHz signal with a DeepFilterNet model
def dfn_denoise(model, df_state, y16):
    with torch.no_grad():
        y = torch.from_numpy(np.asarray(y16, dtype=np.float32))[None]
        out = enhance(model, df_state, resample(y, FS, MODEL_FS))
        return resample(out, MODEL_FS, FS)[0, :len(y16)].numpy().astype(np.float64)
