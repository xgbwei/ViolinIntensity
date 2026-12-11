# Editable Playing Intensity in Solo Violin Recordings

CS 4824 / ECE 4424 Machine Learning (Fall 2026), Virginia Tech. Solo capstone project by Kevin Huang.

- **Final report and class-survey contribution:** [`report/final/final.pdf`](report/final/final.pdf) (source: [`report/final/final.tex`](report/final/final.tex))
- **Milestone report and poster:** [`report/milestone/milestone.pdf`](report/milestone/milestone.pdf), [`report/milestone/poster/poster.pdf`](report/milestone/poster/poster.pdf)
- **Validation summary tables:** [`runs/validation/`](runs/validation/)

**Final thesis:** For a musician or engineer deciding how to change the playing intensity of a recorded solo violin passage, the evidence supports using gain or gain plus a fixed EQ instead of this DDSP model on the three sample libraries tested at a calibrated input level, but does not support using the model on real recordings, unseen libraries, or audio of unknown level, or claiming that it changes tone the way real playing does; a model that reproduces its input to within the difference between two real takes, a full-bandwidth evaluation, a third library, and a scored blind listening test are needed before a broader claim can be made.

## Main findings

- **Timbre error before any edit:** Unedited DDSP output is 4.7–5.0 dB (log-mel distance) from its own input on libraries it trained on, about four times the 1.0–1.3 dB difference between two real takes. After an edit, DDSP is 4.9–5.1 dB from the real target render, losing to plain gain (3.5–3.9 dB) and gain + fixed EQ (3.6–3.7 dB).
- **Legato failure:** Model B beats plain gain on 28–29% of separate-note edits, but on only 6 of 288 legato edits.
- **Loudness vs. tone:** Loudness control lands within ~1 dB (median error 0.5–1.0 dB), but brightening follows recording-specific details of each library layer's loudness curve rather than average loudness shift.
- **Distribution shifts:** On an unseen sample-library maker (Model A on Spitfire), mel error rises to 8.06 dB (worse than doing nothing at 5.83 dB). An uncalibrated $\pm 3\text{ dB}$ input gain offset halves Spitfire brightening, and $+9\text{ dB}$ drives Stradivari/Guarneri edits darker ($-2.87\text{ dB}$).
- **Pitch and bandwidth limits:** CREPE pitch-tracking errors synthesize wrong notes directly into the audio (up to an 8.6 s wrong-pitch stretch on Spitfire bowed legato with `tiny` CREPE), though feeding exact MIDI pitch does not fix the timbre error. Running at 16 kHz also drops the 8–20 kHz band, where original 48 kHz renders show the largest relative energy rise from softest to loudest playing (2.0–4.9 dB across 8 of 9 patch/mode combinations).

## Environment setup

Tested on macOS (Apple Silicon `mps` / `cpu`) with Python 3.11:

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Optional dependencies:
- **Re-rendering audio from MIDI:** Native Instruments Kontakt 8 (VST3 installed at `/Library/Audio/Plug-Ins/VST3/Kontakt 8.vst3`) and licensed copies of *e-instruments Cremona Quartet* (Stradivari Violin, Guarneri Violin) and *Spitfire Solo Strings* (Violin 1st Desk).
- **Rebuilding report PDFs:** [`tectonic`](https://tectonic-typesetting.github.io/).

## Data and model artifacts (tracked vs. gitignored)

- **Tracked in this repository:** All rendering, feature-extraction, training, evaluation, and validation code; per-patch loudness calibration ([`kontakt_render/calibration.json`](kontakt_render/calibration.json)); the CSV summary tables backing every table and figure in the final report ([`runs/validation/`](runs/validation/)); figure scripts and PNGs; and all report sources and PDFs.
- **Not distributed (gitignored):** Kontakt patch-state binaries (`kontakt_render/states/*.bin`, which embed proprietary library state), rendered audio and extracted features (`data/`), listening WAV exports (`renders/`), and raw training checkpoints (`runs/*/*.pt`). Follow Steps 1–3 below to regenerate them locally if you own the three sample libraries.

## Reproducing the pipeline

### 1. Save Kontakt patch states and render paired phrases

Open Kontakt once per patch to configure keyswitches/controllers and save its state (`stradivari`, `guarneri`, `spitfire_1st_desk`, `spitfire_1st_desk_legato`), calibrate CC1 dynamics, and render the 40/4/6 train/val/test phrase splits (5 dynamic levels per phrase plus legato repeat takes = 2,286 renders):

```bash
.venv/bin/python kontakt_render/save_state.py stradivari
.venv/bin/python kontakt_render/calibrate.py
for p in stradivari guarneri spitfire_1st_desk spitfire_1st_desk_legato; do
  .venv/bin/python kontakt_render/render_set.py "$p" --train 40 --val 4 --test 6 --data data
done
```

### 2. Extract 16 kHz model features

Computes 16 kHz mono audio (scaled per patch so loudest calibrated level sits at $-2\text{ dB}$), `tiny` CREPE pitch and periodicity, A-weighted loudness (100 frames/s), and 30-MFCC tone vectors:

```bash
.venv/bin/python model/extract.py --data data --device mps
```

### 3. Train DDSP models

```bash
# Model A: single maker (Stradivari + Guarneri); Spitfire held out
.venv/bin/python model/train.py --name A_ni --patches stradivari guarneri

# Model B: both makers (adds Spitfire Long and Legato patches)
.venv/bin/python model/train.py --name B_ni_spitfire \
  --patches stradivari guarneri spitfire_1st_desk spitfire_1st_desk_legato

# Edit-matched input variants (A2, B2)
.venv/bin/python model/train.py --name A2_ni_edit --edit-inputs 1.0 \
  --patches stradivari guarneri
.venv/bin/python model/train.py --name B2_ni_spitfire_edit --edit-inputs 1.0 \
  --patches stradivari guarneri spitfire_1st_desk spitfire_1st_desk_legato
```

### 4. Evaluate test edits and run diagnostics

```bash
.venv/bin/python model/evaluate.py --run runs/A_ni
.venv/bin/python model/evaluate.py --run runs/B_ni_spitfire
.venv/bin/python model/tone_probe.py --run runs/B_ni_spitfire
.venv/bin/python model/pitch_check.py

# Post-milestone validation tables (writes runs/validation/*.csv)
.venv/bin/python model/validate_reliability.py
.venv/bin/python model/validate_sensitivity.py
.venv/bin/python model/validate_pitch_isolation.py

# Optional: loudness-matched blind listening set (unscored)
.venv/bin/python model/listening_blind.py
```

### 5. Rebuild figures and final report PDF

Figures 1–3 can be regenerated directly from the tracked CSVs in `runs/validation/` without audio data or checkpoints:

```bash
.venv/bin/python report/spotlight/make_slide_figures.py
cp report/spotlight/figures/fig*.png report/final/figures/
(cd report/final && tectonic final.tex)
```

## Repository layout

- [`kontakt_render/`](kontakt_render/): Kontakt 8 VST3 batch renderer (`pedalboard`), patch definitions (`patches.py`), loudness calibration (`calibrate.py`, `calibration.json`), random phrase generator (`phrases.py`), and split renderer (`render_set.py`).
- [`model/`](model/): 16 kHz PyTorch DDSP harmonic-plus-noise synthesizer (`ddsp.py`), feature extractor (`features.py`, `extract.py`), training (`train.py`), resynthesis and test-edit evaluation (`resynth.py`, `evaluate.py`), input-swap tone probe (`tone_probe.py`), pitch checks (`pitch_check.py`), post-milestone validation scripts (`validate_*.py`), and listening-set builders (`listening_set.py`, `listening_blind.py`).
- [`runs/validation/`](runs/validation/): Tracked summary CSVs and validation charts used in the final report.
- [`report/`](report/): Final report and class-survey contribution (`final/`), figure generator (`spotlight/make_slide_figures.py`), and milestone report/poster (`milestone/`).
- [`notes/design-decisions.md`](notes/design-decisions.md): Modeling, split, rendering, and evaluation design record.
- [`proposal/`](proposal/) and [`requirements/`](requirements/): Project proposal, September 30 proposal feedback, and course capstone rubrics/overview.

## AI-use disclosure

Claude (Anthropic) wrote the Python and LaTeX code and assisted in running experiments and drafting the reports, under the direction and review of Kevin Huang.
