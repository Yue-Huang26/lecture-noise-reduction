import argparse
from pathlib import Path

import numpy as np
import torch
from df.config import config
from df.enhance import df_features, init_df
from df.loss import Istft, Loss
from df.model import ModelParams
from df.modules import get_device
from libdf import DF
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset

import utils


# settings
# clean recordings
RECORDINGS = ["lecture", "simulation_acceleration"]
# number of optimization steps
STEPS = 100
BATCH_SIZE = 64
# Learning rate: linear warm-up (first WARMUP(10) steps), then cosine decay
LR, LR_MIN, WARMUP = 1e-4, 1e-6, 10
WEIGHT_DECAY = 1e-3
# length of one training example (seconds)
SEG_SECONDS = 10.0
# each training example gets a random SNR in this range, dB
SNR_RANGE = (-10.0, 25.0)
# random level change of the speech, dB
GAIN_RANGE = (-10.0, 6.0)
# the probability of injecting a second noise into a training example
P_TWO_NOISES = 0.3
# the probability of a clean example in training
P_CLEAN = 0.05
# print the validation loss every "EVAL_EVERY" steps
EVAL_EVERY = 25
PADDING = 160


# Root mean square of signal x
def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-20))


# RMS over frames that contain speech
def active_rms(x, frame=1600, floor_db=-50.0):
    # [frames, 1600 samples]
    f = x[:len(x) // frame * frame].reshape(-1, frame)
    # power of each frame
    e = np.mean(f.astype(np.float64) ** 2, axis=1)
    # keep frames louder than -50 dB, average their power, take the root
    return float(np.sqrt(e[e > 10.0 ** (floor_db / 10.0)].mean()))


# A random stretch of a random noise file, looped if the file is short
def noise_crop(noises, length, rng):
    for _ in range(8):
        # pick a noisefile
        d = noises[int(rng.integers(len(noises)))]
        # pick a start position
        off = int(rng.integers(len(d)))
        if len(d) >= length:
            # long file: cut `length` samples from a random place
            off = int(rng.integers(len(d) - length + 1))
            c = d[off:off + length]
        else:
            # short file: repeat it end to end, then cut from the start position
            c = np.tile(d, int(np.ceil((length + off) / len(d))))[off:off + length]
        if rms(c) > 1e-4:
            # normalize to unit RMS
            return c / rms(c)


# Scale unit-RMS noise d against speech x for the target SNR
def mix(x, d, ref_rms, snr_db):
    # SNR = 20 log10(speech RMS / noise RMS)  =>  noise RMS = speech RMS / 10^(SNR / 20)
    d = d * (ref_rms / 10.0 ** (snr_db / 20.0))
    # If the mixture exceed full scale, turn speech and noise down together
    k = min(1.0, 0.99 / float(np.max(np.abs(x + d))))
    return (x * k).astype(np.float32), (d * k).astype(np.float32)

# input: 10 s of clean speech, 10 s of noise, SNR in dB, number of DeepFilterNet bins
# output: clean spectrum, noisy spectrum, ERB features, spectral features, SNR
def featurize(df_state, x16, d16, snr, nb_df):
    # Upsample both to 48 kHz (the model's rate) and cut the padding off:
    # PADDING samples at 16 kHz are 3 * PADDING samples at 48 kHz. Each becomes [1, samples].
    x48, d48 = torch.from_numpy(utils.to48(np.stack([x16, d16]))[:, None, 3 * PADDING:-3 * PADDING])
    # df_state is DeepFilterNet's STFT. It remembers the end of the previous signal, so it is reset before every new signal.
    df_state.reset()
    # df_features returns the spectrum [1, 1, T, F, 2], ERB features and complex spectral features
    # clean: the spectrum of the clean speech
    clean = df_features(x48, df_state, nb_df)[0]
    df_state.reset()
    # noisy: the spectrum of the noisy signal
    # erb_feat: energy in 32 coarse frequency bands
    # spec_feat: the lowest nb_df bins of the spectrum
    noisy, erb_feat, spec_feat = df_features(x48 + d48, df_state, nb_df)

    return clean[0], noisy[0], erb_feat[0], spec_feat[0], torch.tensor(snr, dtype=torch.float32)


# datasets
class TrainMixtures(Dataset):

    def __init__(self, cleans, noises, stft, nb_df, seed):
        self.cleans, self.noises, self.stft, self.nb_df, self.seed = cleans, noises, stft, nb_df, seed
        self.refs = [active_rms(c) for c in cleans]       # speech level of each recording
        # length of one example in samples at 16 kHz
        self.len16 = int(SEG_SECONDS * utils.FS) + 2 * PADDING
        # the STFT
        self.df = None

    def __len__(self):
        return STEPS * BATCH_SIZE

    def __getitem__(self, i):
        if self.df is None:  # one STFT state per worker process
            torch.set_num_threads(1)
            self.df = DF(**self.stft)
        # random generator
        rng = np.random.default_rng([self.seed, i])

        # Speech: a random stretch of a clean recording at a random loudness
        r = int(rng.integers(len(self.cleans)))
        clean, ref = self.cleans[r], self.refs[r]
        s = int(rng.integers(len(clean) - self.len16))
        gain = 10.0 ** (rng.uniform(*GAIN_RANGE) / 20.0)   # dB -> amplitude factor
        x = clean[s:s + self.len16] * gain

        # Noise: none, one noise, or two noises added 
        d = None if rng.random() < P_CLEAN else noise_crop(self.noises, self.len16, rng)
        if d is not None and rng.random() < P_TWO_NOISES:
            d2 = noise_crop(self.noises, self.len16, rng)
            if d2 is not None:
                # second noise, 0 to 10 dB quieter
                d = d + d2 * 10.0 ** (rng.uniform(-10.0, 0.0) / 20.0)
                d = d / rms(d)

        # Mix at a random SNR
        if d is None:
            snr, d = 100.0, np.zeros_like(x)
        else:
            snr = float(rng.uniform(*SNR_RANGE))
        x, d = mix(x, d, ref * gain, snr)

        return featurize(self.df, x, d, snr, self.nb_df)


def validation_set(clean, noises, ref, df_state, nb_df, seg_s=5.0, snrs=(-5, 0, 5, 10, 15), seed=1):
    """Fixed: consecutive 5 s stretches of the validation region, one noise and SNR each.

    Built once before training (fixed seed), so the validation loss is measured
    on exactly the same mixtures every time and the numbers are comparable.
    """
    rng = np.random.default_rng(seed)
    n = int(seg_s * utils.FS)
    items = []
    for k, s in enumerate(range(0, len(clean) - n - 2 * PADDING, n)):   # s: start of the k-th stretch
        x = clean[s:s + n + 2 * PADDING]
        snr = float(snrs[k % len(snrs)])                            # cycle through -5, 0, 5, 10, 15 dB
        x, d = mix(x, noise_crop(noises, len(x), rng), ref, snr)
        items.append(featurize(df_state, x, d, snr, nb_df))
    # items is a list of 5-tuples; turn it into 5 tensors, each with all the examples stacked.
    return [torch.stack(t) for t in zip(*items)]


# loss of model on batch
def loss_func(model, loss_fn, batch, dev):
    clean, noisy, erb_feat, spec_feat, snrs = (t.to(dev) for t in batch)

    # enh: the enhanced spectrum (its estimate of the clean speech)
    # m: the gain it applied per ERB band
    # lsnr: its estimate of the local SNR in each frame
    enh, m, lsnr, _ = model(spec=noisy.clone(), feat_erb=erb_feat, feat_spec=spec_feat)
    # return the loss
    return loss_fn(torch.view_as_complex(clean), torch.view_as_complex(noisy), enh, m, lsnr, snrs=snrs)


# validation loss on val_sets
@torch.no_grad()
def validate(model, loss_fn, val_sets, dev, bs=28):
    model.eval()
    losses = []
    for val in val_sets:
        total = sum(loss_func(model, loss_fn, [t[i:i + bs] for t in val], dev).item() * len(val[0][i:i + bs]) for i in range(0, len(val[0]), bs))
        losses.append(total / len(val[0]))
    model.train()
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/dfn3_finetuned")
    ap.add_argument("--data", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    # Pretrained model; this also loads its config, which the loss reads its weights from.
    # df_state is the model's STFT (48 kHz, 20 ms frames, 10 ms hop)
    model, df_state, _ = init_df(log_level="WARNING", log_file=None)
    # save the config
    config.save(str(out / "config.ini"))
    p = ModelParams()
    # pretrained STFT settings
    stft = dict(sr=p.sr, fft_size=p.fft_size, hop_size=p.hop_size, nb_bands=p.nb_erb, min_nb_erb_freqs=p.min_nb_freqs)
    # training device
    dev = get_device()
    # The loss also compares waveforms, so it needs an inverse STFT that gradients can pass through.
    istft = Istft(p.fft_size, p.hop_size, torch.as_tensor(df_state.fft_window().copy())).to(dev)
    loss_fn = Loss(df_state, istft).to(dev)

    # data preparation
    # load the noises for train and val
    split = utils.noise_split(args.data)
    noises = {k: [d for d in (utils.load_noise(Path(args.data) / f) for f in split[k]) if d is not None] for k in ("train", "val")}
    # load the clean recordings for train and val
    cleans = [utils.load_clean(args.data, n) for n in RECORDINGS]
    val_sets = [validation_set(c["val"], noises["val"], active_rms(c["train"]), df_state, p.nb_df) for c in cleans]
    train_loader = DataLoader(TrainMixtures([c["train"] for c in cleans], noises["train"], stft, p.nb_df, args.seed),
                              batch_size=BATCH_SIZE, num_workers=args.workers)

    # optimiser
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # Learning rate schedule: linear warm-up for the first WARMUP steps, then cosine decay to LR_MIN
    sched = SequentialLR(opt, [LinearLR(opt, start_factor=0.1, total_iters=WARMUP),
                               CosineAnnealingLR(opt, T_max=STEPS - WARMUP, eta_min=LR_MIN)], milestones=[WARMUP])


    # start training
    print(f"step   0 | val {validate(model, loss_fn, val_sets, dev):.4f}  (pretrained)", flush=True)
    model.train()
    # log training losses
    log_loss = []
    for step, batch in enumerate(train_loader, start=1):
        opt.zero_grad()
        # compute loss
        loss = loss_func(model, loss_fn, batch, dev)
        # compute gradient
        loss.backward()
        # gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        # update model
        opt.step()
        # update lr
        sched.step()
        log_loss.append(loss.item())
        if step % EVAL_EVERY == 0:
            print(f"step {step:3d} | train {np.mean(log_loss):.4f} | val {validate(model, loss_fn, val_sets, dev):.4f}",
                  flush=True)
            log_loss = []
    # save checkpoint
    torch.save(model.state_dict(), out / "checkpoints" / f"model_{STEPS}.ckpt.best")
    print(f"model in {out}/")


if __name__ == "__main__":
    main()
