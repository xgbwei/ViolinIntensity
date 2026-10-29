# Design decisions and open questions

From discussion on October 28, 2026. "Decided" means agreed in discussion; nothing below is built yet.

## Model

- **Plain DDSP** (differentiable digital signal processing: a neural network that drives a harmonic synthesizer from pitch and loudness curves), not MIDI-DDSP.
  - Its inputs are continuous pitch and loudness curves, not separate notes. Legato pitch changes are just smooth curves, so legato is not a special case for the synthesizer.
  - MIDI-DDSP (cited in the proposal) represents music as separate notes, which makes legato harder. Its multi-stage training also takes too long for the milestone.
- **Intensity edit:** raise or lower the loudness curve given to the model, so the model also changes tone (louder playing is brighter).
- **Baseline:** gain/EQ/envelope shaping applied to the output, which changes volume and tone balance but not the instrument's playing character.
- **Fallback (from the proposal):** Google's pretrained DDSP solo-violin checkpoint, with no training. Train our own model if time allows.
- **Known setup risk:** Google's `ddsp` package depends on old TensorFlow versions and is no longer maintained. Use an older-Python image on RunPod, or a PyTorch reimplementation.

## Training compute

- Rent a GPU on RunPod if training our own model.
- Rough estimate: a few hours for a small DDSP model on tens of minutes of audio. Not verified.

## Data sources (checked on this Mac, October 28)

| Library | Maker | Solo? | Installed | Dynamics |
|---|---|---|---|---|
| Stradivari Violin | e-instruments / Native Instruments | Yes | Yes | Mod wheel (CC1); expression on CC11 |
| Guarneri Violin | e-instruments / Native Instruments | Yes | Yes | Mod wheel (CC1); expression on CC11 |
| Spitfire Solo Strings | Spitfire | Yes | **No** (not found on disk) | Mod wheel |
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

## Train/test split

Options discussed (not final):

| Option | Train | Test | Issue |
|---|---|---|---|
| A (user) | Stradivari + Spitfire Solo Strings | Guarneri | Test library shares a maker with a training library |
| B (user) | All three | Real recording | No paired target; can't score correctness |
| Suggested | Stradivari + Guarneri | Spitfire Solo Strings (paired, different maker), or VSL if Spitfire can't be installed in time; plus 1–2 real recordings as an unpaired stress test | Needs Spitfire Solo Strings installed |

Also: test sets use different note sequences from training.

## Evaluation measures

- **Frame-by-frame pitch error, in cents** (1 cent = 1/100 of a semitone). Works for all playing modes. Onset error does not work for fingered legato.
- Loudness and brightness (energy in higher overtones relative to the fundamental) per note: does intensity rise steadily with the control?
- Spectral difference against the paired rendered target.
- Listening examples, loudness-matched.
- Pitch-tracker check: inspect pitch curves on fingered-legato transitions for glitches.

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

- Is Spitfire Solo Strings owned, and how large is the download?
- Which legato modes, if any, does the VSL patch have?
- What controls vibrato in Stradivari/Guarneri?
- Do the library license terms allow training a model on rendered audio?
