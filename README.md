# Noise reduction for lecture recordings: Wiener filter vs. DeepFilterNet3

## Files

| File | Use |
| --- | --- |
| `wiener.py` | The Wiener filter: STFT, blind noise estimate, gain, inverse STFT. Imported by `evaluate.py`. |
| `utils.py` | Shared helpers: audio loading, the train/validation/test split, DeepFilterNet inference. Imported by `train.py` and `evaluate.py`. |
| `train.py` | Fine-tunes the pretrained DeepFilterNet3 on the two recordings and saves the model. |
| `evaluate.py` | Builds the test mixtures and scores the noisy input, the Wiener filter, and the pretrained and fine-tuned DeepFilterNet3. Writes `results/<recording>/metrics.csv`. |
| `plot.py` | Draws segmental SNR gain, PESQ and STOI against input SNR from a `metrics.csv`. |
| `requirements.txt` | Python packages needed. |

## How to run

Install the packages (Python 3.10, CUDA build of PyTorch):

```bash
pip install -r requirements.txt
```

Put the audio under `data/` (or pass `--data DIR` to `train.py` and `evaluate.py`):

```
data/clean/lecture.wav
data/clean/simulation_acceleration.wav
data/musan/noise/free-sound/*.wav
data/musan/noise/sound-bible/*.wav
data/noise/street.wav
```
The street.wav is my own recording made in my room.

Then run the three steps in order:

```bash
# 1. Fine-tune (about 1 minute on one GPU)
python train.py --out models/dfn3_finetuned

# 2. Score all four systems on each recording
python evaluate.py --recording lecture                 --model-dir models/dfn3_finetuned
python evaluate.py --recording simulation_acceleration --model-dir models/dfn3_finetuned

# 3. Plot
python plot.py results/lecture
python plot.py results/simulation_acceleration
```

`evaluate.py` is the slow step: roughly 4 to 5 hours for `lecture` and 1.5 hours for
`simulation_acceleration`. `--snrs` runs a subset of the input SNRs, for example `--snrs 5`.
