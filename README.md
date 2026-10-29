# Violin Intensity

CS 4824 / ECE 4424 Machine Learning (Fall 2026) capstone. Solo project.

**Thesis (proposal):** For musicians editing recorded violin, examine whether learned analysis and resynthesis can change perceived playing intensity while preserving musical content, compared with gain, EQ and envelope shaping, using paired sample-library renders and an unseen violin library.

## Deadlines (Eastern time)

| Deliverable | Due | Status (Canvas, October 28) |
|---|---|---|
| Milestone report (20 pts) | **Fri October 30, 11:59 p.m.** | Unsubmitted |
| Milestone poster PDF + ~2-min video (10 pts) | **Fri October 30, 11:59 p.m.** | Unsubmitted |
| Poster discussion (individual) | Fri November 6, 11:59 p.m. | — |
| Spotlight slides | Fri December 4, 11:59 p.m. | — |
| Spotlight presentations | December 7 / 9 (in class) | — |
| Final report + class-survey contribution | Wed December 9, 11:59 p.m. | — |

Later dates are from the course schedule as of October 1 and have not been rechecked.

## Folder contents

- `requirements/`
  - [milestone-report.md](requirements/milestone-report.md): assignment text, rubric, checklist.
  - [milestone-poster.md](requirements/milestone-poster.md): virtual poster and discussion requirements. Supersedes the poster section of the September 16 rubric copy.
  - [capstone-rubrics-2026-09-16.md](requirements/capstone-rubrics-2026-09-16.md): all capstone rubrics. Milestone report section rechecked unchanged October 28; poster section outdated.
  - [capstone-overview.md](requirements/capstone-overview.md): course project overview. Rechecked October 28: no content changes.
- `proposal/`: submitted proposal PDF, slides PDF, proposal text, and the September 30 class feedback. Graded 10/10 with no written comments; assigned TA is Qingze (Guo).
- `notes/design-decisions.md`: model, data, split, evaluation and rendering decisions and open questions.
- `kontakt_render/`: renders MIDI through Kontakt with a saved patch state (Python + pedalboard). Setup: `python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt`.
  - `save_state.py`: opens Kontakt's window to load and set up a patch by hand, then saves the state.
  - `render_midi.py`: renders MIDI files to WAV and logs checks to `render_log.csv`.
  - `make_test_midi.py`: test scales in separate, fingered or bowed mode at several CC1 levels.
  - `states/stradivari.bin`: Stradivari, Sustain articulation, keyswitches C1 (fingered) and D1 (bowed).

## Course rules to remember

- PDFs that can't be opened count as missing. Download and open after uploading.
- Include an AI-use disclosure in deliverables.
- Grading questions go to Qingze's office hours.

## Sources

- [Canvas course](https://canvas.vt.edu/courses/234469)
- [Course rubric doc](https://docs.google.com/document/d/1b1L0pGoXljxnNjJNEGAzGJfaxvMPxNr1L_DshiAkK4E/edit)
- [Project overview doc](https://docs.google.com/document/d/1zqN9Sj1RylrIgy07088v3tW2DtdkMT07lhRBdzG2UXw/edit)
- [Poster template](https://docs.google.com/presentation/d/1ZuxJBoNif6_x7N_7GXwdbebtpEsPjK6Na5FxdgZnJFg/edit)
- Course reference (school notes): `~/Desktop/School/CS4824 - Machine Learning/COURSE.md`
