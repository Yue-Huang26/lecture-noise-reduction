import argparse
import csv
from pystoi import stoi
from pathlib import Path

from df.enhance import init_df
import numpy as np

import utils
from wiener import wiener

FS = utils.FS


# mix clean speech x with noise d at the given SNR snr_db
def mix_at_snr(x, d, snr_db, seed):
    offset = int(np.random.default_rng(seed).integers(0, len(d)))
    d = np.tile(d, int(np.ceil((len(x) + offset) / len(d))))[offset:offset + len(x)]
    d = d - np.mean(d)
    d = d * np.sqrt(np.sum(x ** 2) / (np.sum(d ** 2) * 10.0 ** (snr_db / 10.0)))
    y = x + d
    k = min(1.0, 0.99 / np.max(np.abs(y)))
    return y * k, x * k


# Segmental SNR (dB), clamped to [lo, hi] dB
def seg_snr(ref, est, frame_s=0.03, overlap=0.75, lo=-10.0, hi=35.0):
    n = int(round(frame_s * FS))
    hop = int(n * (1.0 - overlap))
    win = np.hanning(n + 2)[1:-1]
    r = np.lib.stride_tricks.sliding_window_view(ref, n)[::hop] * win
    e = np.lib.stride_tricks.sliding_window_view(est, n)[::hop] * win
    eps = np.finfo(np.float64).eps
    snr = 10.0 * np.log10(np.sum(r ** 2, axis=1) / (np.sum((r - e) ** 2, axis=1) + eps) + eps)
    return float(np.mean(np.clip(snr, lo, hi)))


# PESQ
def pesq_wb(ref, est, chunk_s=30.0):
    from pesq import pesq
    n = int(chunk_s * FS)
    scores = []
    for s in range(0, len(ref), n):
        if len(ref[s:s + n]) >= FS:
            try:
                scores.append(pesq(FS, ref[s:s + n], est[s:s + n], "wb"))
            except Exception:
                pass
    return float(np.mean(scores)) if scores else float("nan")


def score(ref, est):
    return {"segsnr": seg_snr(ref, est), "pesq": pesq_wb(ref, est), "stoi": float(stoi(ref, est, FS))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", default="lecture", choices=list(utils.RECORDINGS))
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=None)
    ap.add_argument("--snrs", type=float, nargs="+", default=[-5, 0, 5, 10, 15])
    args = ap.parse_args()

    # the four systems: each maps a noisy signal to its estimate of the clean one
    pretrained, pretrained_state, _ = init_df(log_level="WARNING", log_file=None)
    finetuned, finetuned_state, _ = init_df(args.model_dir, log_level="WARNING", log_file=None)
    systems = {
        "noisy": lambda y: y,
        "wiener": wiener,
        "pretrained": lambda y: utils.dfn_denoise(pretrained, pretrained_state, y),
        "finetuned": lambda y: utils.dfn_denoise(finetuned, finetuned_state, y),
    }

    clean = utils.load_clean(args.data, args.recording)["test"].astype(np.float64)
    noise_files = utils.noise_split(args.data)["test"]

    out = Path(args.out or f"results/{args.recording}")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["noise", "snr_in", "system", "segsnr", "pesq", "stoi"])
        w.writeheader()
        for idx, path in enumerate(noise_files):
            d = utils.load_noise(Path(args.data) / path)
            if d is None:
                continue
            for snr in args.snrs:
                y, x = mix_at_snr(clean, d.astype(np.float64), snr, seed=idx)
                for name, denoise in systems.items():
                    w.writerow({"noise": Path(path).stem, "snr_in": snr, "system": name, **score(x, denoise(y))})
                f.flush()
            print(f"{idx + 1}/{len(noise_files)} noise files", flush=True)
    print(f"wrote {out}/metrics.csv")


if __name__ == "__main__":
    main()
