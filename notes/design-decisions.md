# Design decisions and open questions

From discussions on October 28, 2026. "Decided" means agreed in discussion.

## Model

- **Plain DDSP** (differentiable digital signal processing: a neural network that drives a harmonic synthesizer from pitch and loudness curves), not MIDI-DDSP.
  - Its inputs are continuous pitch and loudness curves, not separate notes. Legato pitch changes are just smooth curves, so legato is not a special case for the synthesizer.
  - MIDI-DDSP (cited in the proposal) represents music as separate notes, which makes legato harder. Its multi-stage training also takes too long for the milestone.
- **Intensity edit:** raise or lower the loudness curve given to the model, so the model also changes tone (louder playing is brighter).
- **Baseline:** gain/EQ/envelope shaping applied to the output, which changes volume and tone balance but not the instrument's playing character.
- **Fallback (from the proposal):** Google's pretrained DDSP solo-violin checkpoint, with no training. Train our own model if time allows.
- **Known setup risk:** Google's `ddsp` package depends on old TensorFlow versions and is no longer maintained. Use an older-Python image on RunPod, or a PyTorch reimplementation.

### Implementation (built October 28, `model/`)

- **Own PyTorch DDSP** ([model/ddsp.py](../model/ddsp.py)), not Google's TensorFlow package. 16 kHz audio, 100 frames/s (250 frames/s made the recurrent layer 2.5x slower on the Apple GPU).
- **Inputs per frame:** pitch (CREPE small model, [model/features.py](../model/features.py)) and A-weighted loudness. **Per phrase:** a tone vector (mean and spread of 30 MFCCs over clearly pitched frames). This is the proposal's "audio features retaining timbral information".
- **Synthesizer:** 40 harmonics + filtered noise + a reverb whose per-band gain and decay are predicted from the tone vector (each library has its own room).
- **Swapped-level training** ([model/train.py](../model/train.py)): tone vector from one dynamic level of a phrase, pitch/loudness/target audio from another level of the same phrase. The tone vector then can't carry intensity, so intensity must come from loudness. Works with the random legato variation in e-instruments renders, because the tone vector is a phrase average.
- **Edit-matched inputs (`--edit-inputs`, added October 29; an optional change to the proposal's training):** with probability P, an example takes pitch, loudness curve and tone vector all from level i, shifts the loudness curve by the median loudness difference between levels j and i, and still trains against level j's audio. These are the inputs the edit gives the model. Added because the swapped-level models read tone from the fine shape of the loudness curve instead of its level (see Results). Runs A2/B2 used P = 1, so i = j in about 1 in 5 examples. It did not fix the problem (see Results).
- **Per-patch gain:** each patch is scaled so its loudest calibrated level has the same loudness (Spitfire +9 to +10 dB; e-instruments about 0 dB). Without it the model would read quietly recorded libraries as soft playing. For an unseen recording the right gain is unknown: a limitation to test.
- Loss: multi-resolution spectrogram distance. Batch 16 three-second windows, Adam 1e-3 decaying 2% per 1000 steps.

## Training compute

- **Decided October 28: train on this Mac's GPU (M3 Max, PyTorch MPS)**, not RunPod. About 0.14 s per step alone; about 0.19 s with renders running.
- CREPE's full model was too slow (about 4x real time on the GPU); the small model is about 25x real time and within a median 9 cents of the full model on a test scale.
- Measured October 29: 0.23–0.33 s per step with two runs training at once (slower while CPU evaluations run).
- **Overfitting:** validation loss stops improving after 20,000–37,000 steps while training loss keeps falling. Run A's validation loss rose from 4.03 (step 31,000) to 4.27 (step 159,000). Long runs are wasted; `ckpt_best.pt` (lowest validation loss) is what gets evaluated.
- **Resuming on another machine (for example RunPod) is possible:** `train.py` resumes from `ckpt_latest.pt` (model, optimizer, schedule, step; saved every 1,000 steps). Needs the code, `data/features/train` and `val` (2.0 GB), `data/manifest`, the run folder, and `--device cuda`. Known bug: on resume, the best validation loss is forgotten, so the first check after resuming overwrites `ckpt_best.pt` even if worse.

## Data sources (checked on this Mac, October 28)

| Library | Maker | Solo? | Installed | Dynamics |
|---|---|---|---|---|
| Stradivari Violin | e-instruments / Native Instruments | Yes | Yes | Mod wheel (CC1); expression on CC11 |
| Guarneri Violin | e-instruments / Native Instruments | Yes | Yes | Mod wheel (CC1); expression on CC11 |
| Spitfire Solo Strings | Spitfire | Yes | Yes: `~/Music/Spitfire Audio/` (40 GB; the first check missed it) | Mod wheel (CC1) crossfades recorded layers; expression CC11; vibrato CC21 |
| Kontakt Factory "Solo Violin" (legacy VSL) | Vienna Symphonic Library | Yes | Yes | Not checked |
| Vir2 VI.ONE Violin Solo | Vir2 | Yes | Yes | Not checked |
| Appassionata Strings | Spitfire | No: large section | Plugin only, no samples | — |
| BBC SO Core/Discover, Albion series | Spitfire | No: sections | Yes | — |
| Session Strings (Pro) | Native Instruments | No: section | No | — |

Stradivari and Guarneri share a maker, so a test on one after training on the other is not an independent test.

## Patch settings (Stradivari / Guarneri)

- Default articulation "Virtuoso" is adaptive. Use **Sustain** instead.
- Sustain offers legato modes **Fingered** (pitch changes within one bow stroke) and **Bowed** (bow change on each note). Both apply only when notes overlap. Notes with gaps get fresh attacks.
- Avoid "Runs" and "Portamento".
- **Vibrato:** has its own control; mapping unknown. Keep it fixed (send no vibrato MIDI). Check by ear that vibrato depth does not change with the mod wheel.
- **Expression (CC11):** hold constant in every render. Only CC1 (dynamics) differs between pairs.
- **Keyswitches (Stradivari, set up October 28):** C1 = Sustain with Fingered legato, D1 = Sustain with Bowed legato. Kontakt names MIDI note 60 "C3", so these are MIDI notes **36** and **38**. Every phrase starts with one, including separate-note phrases, so Sustain is always active. Confirmed by ear.

## Playing modes

- Train on all three: **separate notes, bowed legato, fingered legato**. Each phrase uses one mode.
- Each soft/loud pair uses the same notes and the same mode; only CC1 differs.
- Label every file with its mode. Keep the modes roughly balanced. Report results per mode.
- Goal: the edit should work on legato, since separated notes alone are not practically useful.

## Phrases and dynamic levels (decided October 28, `kontakt_render/phrases.py`)

- **Generated phrases:** random melodies, G3–E6, random major/minor key, mostly steps and small leaps, note lengths 0.2–2.2 s, 10–18 s per phrase. One mode per phrase. Seeds differ between train, validation and test; the same seed gives the same melody in every library.
- **Dynamics curve per phrase:** flat (25%), crescendo, diminuendo, swell, swells on long notes, or slow wandering. Swing at most ±0.15 of the calibrated range.
- **5 levels per phrase:** the same curve shifted to offsets 0.15, 0.325, 0.5, 0.675, 0.85 of the calibrated range. Only CC1 differs between levels. Any two levels form a soft/loud pair.
- **Calibration** (`kontakt_render/calibrate.py`, `calibration.json`): for each patch and mode, loudness of a scale at 13 CC1 values. Each patch's range is its top loudness (CC1 127) down 18 dB; levels are positions in that range, converted to CC1 by interpolation.
  - e-instruments: about 21 dB from CC1 10 to 127, smooth. Levels use CC1 about 15–127.
  - Spitfire 1st Desk basic: flat (about -30 dB) from CC1 10 to 40, then rising.
  - **Spitfire 1st Desk Legato: loudness jumps about 18 dB between CC1 20 and 40**, then rises slowly. Its two softest levels sit in CC1 33–44, likely a volume fade below the softest recorded layer, not real soft playing. Limitation for model B.
- **Counts per patch and mode:** 40 train, 4 validation, 6 test phrases × 5 levels. Test legato phrases are also rendered a second time at the middle level (take-to-take floor).
- Velocity is fixed per patch and mode (`kontakt_render/patches.py`); Spitfire vibrato CC21 fixed at 70.
- Spitfire renders are fully repeatable; e-instruments legato renders vary at random.

## Train/test split

**Revised October 28 (later): two models, compared on a library neither saw.**

| Model | Trains on |
|---|---|
| A | Stradivari + Guarneri (one maker) |
| B | Stradivari + Guarneri + Spitfire Solo Strings 1st Desk |

- Question: does adding a library from a different maker help on an unseen library? (Proposal's cross-cutting question: reliability under changes in recording source.) Motivation: training on two libraries from one maker may teach that maker's recording and layering traits, not violin intensity in general.
- **Decided October 29 for the milestone:** model A on Spitfire is the unseen-library result. A library neither model saw is set up for the final report.
- **Test library: not set up yet.** Candidates: VSL Violin Solo (Kontakt Factory), Vir2 VI.ONE Violin Solo, BBC SO solo violin (downloading; made by Spitfire, so not independent of Spitfire Solo Strings, and it would favour model B).
- Both models also get held-out phrases (test seeds) from their own training libraries.
- Spitfire 1st Desk patches used: basic patch ("Long") for separate notes; "Legato" patch for fingered (velocity 50) and bowed (velocity 110). Its velocity ranges match the Total Performance patch: 1-19 portamento, 20-84 fingered, 85-127 bowed. Monophonic in renders (checked).
- Plus 1–2 real recordings as an unpaired stress test.

Earlier plan (superseded): train Stradivari + Guarneri, hold out Spitfire Solo Strings.
- Test sets use different note sequences from training.
- CC1 values are not equivalent across libraries. Define soft and loud within each library (for example from its measured loudness range), as the proposal says.

Options considered: train Stradivari + Spitfire and test Guarneri (rejected: Guarneri shares a maker with Stradivari); train on all three and test on real recordings only (rejected: no paired target to score against).

## Evaluation measures

- **Frame-by-frame pitch error, in cents** (1 cent = 1/100 of a semitone). Works for all playing modes. Onset error does not work for fingered legato.
- Loudness and brightness (energy in higher overtones relative to the fundamental) per note: does intensity rise steadily with the control?
- Spectral difference against the paired rendered target.
- Listening examples, loudness-matched.
- Pitch-tracker check: inspect pitch curves on fingered-legato transitions for glitches.

### Implementation (`model/evaluate.py`, built October 29)

- **Edits:** level i → level j for pairs (0,2), (2,0), (2,4), (4,2), (0,4), (4,0), (1,3), (3,1). Requested change = median loudness difference between the real renders j and i.
- **Methods:** model (shift the loudness curve of level i, keep its pitch and tone vector); gain only; gain+EQ (the average spectral change for that level step in the model's own training libraries, then scaled to the requested loudness); input unchanged (doing nothing). Envelope shaping is not implemented yet; decided October 29 to state that in the milestone and list it in the completion plan.
- **Metrics:** mel distance to the real level-j render (dB); loudness change vs requested; brightness change vs the real change; pitch error in cents (model only). Plus mel distance from the model's edit to the model's own no-edit output for level j, which separates the edit from reconstruction error. The baselines start from real audio, so a raw mel-distance comparison favors them.
- **Brightness measure (changed October 29):** energy above 2 kHz relative to 50 Hz–2 kHz, in dB. It replaced the harmonic centroid, which located each harmonic from the pitch track: that missed upper harmonics on real audio (pitch tracker about 9 cents off, and each dynamic level is a different recording with different vibrato) but not on model output (exact pitch), so the two weren't measured alike. Model edits are measured against the model's own no-edit output for level i (the edit alone); model no-edit rows give the reconstruction's brightness offset. The summary reports brightness change per level step up, for output and real recording.
- **Floors:** two takes of the same legato phrase at the middle level (e-instruments only differ; Spitfire renders are identical).
- **Intensity sweep:** shift −9 to +9 dB in 3 dB steps on the middle level; record loudness change and brightness change against the model's unshifted output.
- **Fixes:** the gain+EQ curves skip renders with no clearly pitched frames (5 training renders; see Results), which had made model B's gain+EQ results undefined. The model's noise part is not seeded, so model rows vary slightly between evaluation runs (up to 0.05 dB mel distance, 1.5 cents); medians are unchanged.
- About 1 minute per test phrase on the CPU, so about an hour per model for the 54 test phrases.
- **Early observation (run A, step 5000, 3–4 phrases only):** loudness follows the request within about 0.5 dB; pitch within about 9 cents (roughly the pitch tracker's own noise). On the unseen Spitfire Legato patch, louder edits made the tone slightly *darker*, while real louder renders are slightly brighter. No-edit reconstruction error was 5–8 dB mel distance, against 2.3–3.0 for the baselines; the edit alone was about 2.6 dB on Stradivari. Two Stradivari takes differ by about 1.1 dB. (Brightness here used the harmonic centroid, since replaced.)

## Results (October 29)

### Runs

| Run | Trains on | Training | Best validation | Evaluated folder |
|---|---|---|---|---|
| A | Stradivari + Guarneri (240 phrases, 328 min) | swapped-level | 4.035 at step 31,000 | `runs/A_ni/eval_upper/` |
| B | + Spitfire 1st Desk, both patches (360 phrases, 491 min) | swapped-level | 4.200 at step 20,000 | `runs/B_ni_spitfire/eval_upper/` |
| A2 | as A | edit-matched inputs, P = 1 | 4.099 at step 30,000 | `runs/A2_ni_edit/eval_step30000/` |
| B2 | as B | edit-matched inputs, P = 1 | 4.157 at step 37,000 | `runs/B2_ni_spitfire_edit/eval_step37000/` |

A and B were stopped at step 159,000, A2 and B2 at step 39,000 (validation flat since about 30,000). A2/B2 validation losses can't be compared with A/B, because the training examples differ. A has never seen Spitfire; no library is unseen by B yet.

### Test results (54 test phrases, 8 edits each; medians)

Mel distance to the real target render, dB (lower is better):

| | Stradivari / Guarneri | Spitfire |
|---|---|---|
| Gain only | 3.52 | 3.88 |
| Gain + EQ | 3.53–3.57 | 3.70–3.75 |
| Doing nothing | 6.87 | 5.83 |
| A / A2 | 5.14 / 5.02 | 8.06 / 8.52 |
| B / B2 | 5.02 / 4.99 | 4.93 / 4.83 |
| Two real takes (floor) | 1.0–1.3 | 0 (identical renders) |

- The model's edit alone (against its own no-edit output for the target level) is 3.0–3.8 dB, similar to gain. Most of the model's error is reconstruction: its no-edit output is already 4.3–5.3 dB from the real audio (7.7–8.0 for A on Spitfire).
- Loudness error: 0.4–1.0 dB (A2/B2 0.4–0.65). Pitch error about 8.5 cents (about the pitch tracker's own noise).

Brightness change per level step up, dB (median over phrases; 90% bootstrap interval over phrases):

| | Stradivari / Guarneri | Spitfire |
|---|---|---|
| Real recordings | +0.23 [+0.15, +0.33] | +0.44 [+0.37, +0.55] |
| A / A2 | −0.04 / +0.00 [−0.11, +0.09] | +0.04 / −0.09 |
| B | −0.04 [−0.11, +0.05] | +0.38 [+0.24, +0.51] |
| B2 | +0.10 [−0.03, +0.16] | +0.36 [+0.14, +0.46] |
| Gain + EQ | +0.21 to +0.31 | +0.20 to +0.27 |

- Only models trained on Spitfire brighten, and only on Spitfire. A fixed EQ comes closer to the real average than any model on Stradivari/Guarneri.
- B2 at step 18,000 brightened more (tone test below: +0.45 and +0.80 dB for two levels up) than at its best-validation step 37,000 (+0.19 and +0.42). Validation loss doesn't measure brightness, and choosing the step 18,000 checkpoint from test results would be choosing on the test set.

### How much real renders change tone between levels

Measured on training renders with the brightness measure above:

- Level 0 → level 4 (about 12 dB louder): +0.8 to +1.9 dB. Brighter at level 4 than level 0 in 68–100% of phrases (Spitfire Legato 100%, most consistent).
- At 48 kHz, for e-instruments much of the change is above 8 kHz (+2–3 dB relative at level 4 vs level 2). The 16 kHz model drops everything above 8 kHz. Energy above 8 kHz is 32–37 dB below the total.
- Within one e-instruments render, louder moments are slightly *darker* (−0.13 to −0.40 dB per dB of frame loudness, probably from note attacks and pitch). Across levels, louder is brighter (+0.06 to +0.17 dB per dB). So frame loudness is a conflicting cue for tone in the training data.

### Why the edit doesn't change tone (tone test, October 29)

On test phrases, start from level-2 inputs and swap in one level-4 part at a time; measure the brightness change against the model's own level-2 output. Model B, level 2 → level 4, dB:

| Input | Stradivari / Guarneri | Spitfire |
|---|---|---|
| Real recordings | +0.81 | +0.78 |
| The edit (level-2 loudness shifted to level 4) | −0.04 | +0.45 |
| Level-4 tone vector only | −0.01 | 0.00 |
| Level-4 loudness curve (same overall level as the edit) | +0.28 | +0.70 |
| All real level-4 inputs | +0.23 | +0.89 |

- The level-4 loudness curve's shape alone gives nearly all of the brightening the model produces from full level-4 inputs. Each level uses different samples, so its curve has its own details (attacks, vibrato wobble, flattening near the top of the range). In swapped-level training the loudness curve always comes from the target's own render, so the model learned "these details → this tone" instead of "louder → brighter". The tone vector carries no level information, as intended.
- The edit-matched training (A2/B2) was meant to remove that shortcut. It helped B2 slightly on Stradivari/Guarneri, not at all on A2.
- Script: [model/tone_probe.py](../model/tone_probe.py) (`real` for the real-render measurements above, `model` for this table). The model's noise part is random, so reruns differ slightly.

### Pitch-tracking failures

- In 5 of 2,400 training renders the small CREPE model found no clearly pitched frames and reported about 2,000 Hz throughout: Spitfire Legato fingered seeds 110009 (levels 0–3) and 110015 (level 2), two phrases sitting around G3–A♯3. The renders themselves are fine.
- The model trained on these with wrong pitch (0.2% of training renders). No validation or test renders are affected.

### Takeaways for the milestone

- Pipeline works end to end: rendering, calibration, features, training, evaluation with baselines.
- Early result is negative: the model changes loudness accurately but loses to gain and gain+EQ on spectral distance, and its edits barely change tone except on Spitfire.
- Diagnosed cause (loudness-curve shape carries tone) and one tested fix that didn't work.
- The real tone change in these libraries is small below 8 kHz, which limits what any method can show.

## Real recordings

- Milestone: listening only, plus direction checks (does loudness/brightness rise when asked?).
- Final report option: a violinist records the same passage soft, loud, and loud again. Compare per-note summary features: edited soft → loud take, gain-only → loud take, and loud take 1 → loud take 2 (the second shows how much two real takes differ anyway).

## Rendering tool (decided October 28)

**Custom Python tool using `pedalboard`** ([kontakt_render/](../kontakt_render/)), hosting Kontakt 8 (VST3). REAPER was dropped: unlicensed copy, and more setup than the task needs.

- The patch is loaded by hand once in Kontakt's window (`save_state.py`), and Kontakt's state is saved to `kontakt_render/states/<library>.bin`.
- pedalboard tells Kontakt it is rendering offline, so Kontakt waits for samples from disk instead of dropping notes.
- pedalboard reloads instrument plugins on every call unless `reset=False`. The tool always passes `reset=False` and stops notes itself between files.
- **Kontakt needs its audio thread running while its window is open.** Kontakt runs instrument scripts on the audio thread. Without it, Stradivari loaded with only the Virtuoso articulation slot filled. `save_state.py` feeds Kontakt empty audio at real-time speed while the window is open.
- **The state is reloaded before every file** (about 0.5 s). Otherwise the patch's cycle through alternate recordings carries over between files, and the same MIDI renders differently (up to ±2.5 dB per note).
- Each render is checked for silence, clipping, and notes more than 30 dB below the file's median note (possible dropped notes). Results go to `render_log.csv`.

### Render findings (Stradivari, October 28)

- Test: G major scale G3–G5, 3 modes × CC1 20/50/80/110/127, CC11 = 100. All 15 files have sound, with no flagged notes and no clipping.
- **Loudness rises steadily with CC1**: median note level about −47 dB at CC1 20 to −30 dB at 127, in all modes.
- **Brightness** (spectral centroid, a rough measure): separate notes rise from about 2270 to 2640 Hz, mostly between CC1 50 and 80, which fits a crossfade between recorded layers. Legato barely changes on this measure. Needs a better brightness measure.
- **Separate notes render identically** each time once the state is reloaded.
- **Legato renders vary at random** throughout each note, even after a reload and even at real-time speed. This comes from the library, not the tool. Consequences:
  - Soft/loud legato pairs also differ by random take-to-take variation, so compare per-frame or per-note features (loudness, spectral envelope, pitch), not waveforms.
  - Suggested: render each legato phrase twice at the same CC1 to measure how much two takes differ, as a floor for model errors.
- Listening check by the user: the dynamics pair and the fingered/bowed pair sound correct.

## Open questions

- How does the Spitfire 1st Desk Legato patch choose fingered vs bowed (keyswitch, velocity, or playing speed)? The manual doesn't say.
- What controls vibrato in Stradivari/Guarneri?
- Do the library license terms allow training a model on rendered audio?
- Reconstruction error (4.3–5.3 dB no-edit) is the model's largest weakness, and the models overfit after 20,000–37,000 steps. More phrases, a smaller model, or both?
- Why does only Spitfire training produce brightening? Is the e-instruments level-to-tone relation too weak, or confused by the within-render relation (louder moments darker)?
- Checkpoint choice: should a validation brightness measure be used alongside validation loss?
- Should the model use a higher sample rate to keep the tone change above 8 kHz?
