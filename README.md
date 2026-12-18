# Heat Diffusion PDE

A Fourier neural operator (FNO) written in PyTorch that learns how heat waves travel along metal
rods from real temperature measurements. The data comes from a thermal waves lab practical, and this
is a side experiment to see how well an FNO can learn the physics from it.

## Experiment

A heat pump at one end of a 41 mm cylinder is driven with a sinusoidal voltage. Eight thermistors,
5 mm apart (3 to 38 mm), record the temperature wave as it travels along the rod and decays. Runs
use different drive periods (5 to 60 s) and cylinder materials.

Recordings go in the Data folder, which is not in git. Filenames give the voltage, period, material
(optional) and run number, for example "7V 10s Al 4.1.csv". Brass and steel runs can also go in
Brass and Steel subfolders.

Many files are unlabelled and the "Al" runs are actually steel, so the material is worked out from
the thermal diffusivity (alpha) of each run, measured with Angstrom's method:

| material | alpha (m^2/s) | runs |
|---|---|---|
| steel | 1.07e-5 | 21 |
| brass | 3.24e-5 | 24 |
| aluminium | 7.36e-5 | 13 |

## Method

The model gets the temperature at thermistor 0 over 4 drive cycles and the starting temperature
profile, and predicts the temperature at the other thermistors.

- Runs are trimmed to whole drive cycles and resampled to 64 points per period.
- The model is a 2D FNO over thermistor and time with about 100k parameters. Both directions are
  padded because the FFT assumes periodic inputs.
- Time is divided by the drive period P, and alpha * P / L^2 is an input, where L is the rod length.
- Each window is shifted by its starting temperature and scaled by its forcing amplitude, so runs
  with large amplitudes don't dominate the loss.
- Splits are by whole run. Validation is the 30 s runs, test is the 6, 55 and 60 s runs, and the
  rest are for training.

## Results

The best model is [fno_all_wnorm](configs/fno_all_wnorm.yaml), with a mean RMSE of 0.0058 C over the
11 held-out runs (6 validation, 5 test) and thermistors 1 to 7. This leaves out the start-up
transient of one run. The temperature waves swing by up to about 3 C either way.

## Setup

With [uv](https://docs.astral.sh/uv/):

    uv sync
    uv run pytest

Or with pip on Windows:

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

PyTorch is installed with CUDA 13.0 on Windows and Linux. For an older driver, change the index URL
in pyproject.toml.

To update requirements.txt after changing dependencies:

    uv export --all-groups --no-hashes --emit-index-url -o requirements.txt

## Usage

    uv run python scripts/summarize_data.py
    uv run python scripts/fit_angstrom.py
    uv run python scripts/train.py configs/fno_all_wnorm.yaml
    uv run python scripts/evaluate.py outputs/fno_all_wnorm/best.pt --plots

The evaluate script uses the test split by default. Use --split val when comparing configs.
