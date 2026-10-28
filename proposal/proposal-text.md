> Text of the submitted written proposal (Canvas, September 23, 2026, 8:01 p.m.; graded 10/10, no written comments).
> Authoritative copy: CS4824-project-proposal.pdf. This text was compared against the submitted PDF in Canvas on October 25, 2026.

# Editable Playing Intensity in Solo Violin Recordings

Solo project: Kevin Huang
Branch/major: CS  |  Student ID: khuang23
Primary category: Application to a domain / case study
Domain family: Music production
Cross-cutting question: Reliability under changes in recording source

For musicians editing recorded violin passages, I will examine whether a learned audio analysis-and-resynthesis system can change perceived playing intensity while preserving musical content, compared with gain, equalization, and envelope shaping, using paired sample-library renders and tests on an unseen library.

When source MIDI or another take is unavailable, musicians may want a recorded passage to sound more gently or forcefully played. This involves timbre as well as loudness: [Spitfire’s documentation](https://support.spitfireaudio.com/en/articles/11816091-what-is-the-difference-between-dynamics-vibrato-and-expression) distinguishes recorded dynamic layers from volume adjustment. Useful editing should preserve pitch, timing, and the original instrument’s character. The musician ultimately decides whether an edit serves the performance; unintended changes could make an otherwise convincing result unusable.

The prototype will process short, isolated, single-note-at-a-time violin passages with sustained bowing. Existing pitch and note estimators will produce an editable representation, supplemented by audio features retaining timbral information. A trained, intensity-conditioned synthesizer will reconstruct the passage after editing. [MIDI-DDSP](https://midi-ddsp.github.io/) demonstrates hierarchical control of notes, expression, and synthesis; I will adapt this approach rather than develop a complete audio editor. My contribution will be evaluating intensity editing, preservation, and transfer across recording sources. Polyphony and articulation conversion are outside scope.

Subject to permitted use, training pairs will render identical note sequences at different dynamics from available solo-violin libraries. Dynamics will be calibrated within each library rather than treating controller values as equivalent across products. Development and evaluation will use separate musical sequences, with one independently recorded library reserved entirely for testing. I will document shared sample sources to avoid misleading independence. Public violin recordings will provide an additional exploratory test, without claiming they supply matching target-intensity recordings.

Evaluation will first measure reconstruction without edits, then requested intensity changes. Comparisons will include a tuned gain/EQ/envelope baseline, pitch and onset errors, and spectral differences against rendered targets. Loudness-matched listening examples will document intensity, identity, and artifacts; numerical similarity alone will not establish musical quality. Failure to outperform the baseline, excessive reconstruction damage, or failure on the held-out library will narrow or reject the usefulness claim. Originals will remain available for reversible comparison. I will set pitch/timing tolerances on development data before testing. Broader use would require musician evaluation and more diverse recordings.

Before the milestone, I will establish data access, baselines, and no-edit reconstruction. The final target is an intensity-editing prototype with independent evaluation and a class-survey case contribution. If extraction fails, supplied or corrected notes will isolate synthesis performance. If training access fails, public data and an existing model will support a narrower reconstruction/control evaluation. Kevin Huang is responsible for data, baselines, modeling, evaluation, and reporting.

AI assistance: OpenAI Codex helped refine scope, identify related work, draft and organize text, check requirements, and format files. I supplied the project idea and constraints, reviewed the drafts, and retained the proposed plan.

AI assistance: OpenAI Codex helped refine scope, find related work, draft and review text, check requirements, and format the files. The project idea and constraints are mine; I reviewed and retained the proposed plan.
