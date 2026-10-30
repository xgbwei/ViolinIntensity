// One-page milestone poster (24 x 13.5 in), built with pptxgenjs.
// Usage: NODE_PATH=<folder with pptxgenjs> node report/milestone/poster/build_poster.js
const path = require("path");
const pptxgen = require("pptxgenjs");

const HERE = __dirname;
const FIG = path.join(HERE, "..", "figures", "results.png");
const OUT = path.join(HERE, "poster.pptx");

const INK = "1F1F1F", MUTED = "55524E", WINE = "6D2E46", TINT = "F4F1F2", LINE = "D9D2D5";
const BLUE = "2A78D6", ORANGE = "EB6834";
const HEAD = "Cambria", BODY = "Calibri";

const pres = new pptxgen();
pres.defineLayout({ name: "POSTER", width: 24, height: 13.5 });
pres.layout = "POSTER";
pres.author = "Kevin Huang";
pres.title = "Editable Playing Intensity in Solo Violin Recordings";
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

const s = pres.addSlide();
s.background = { color: "FFFFFF" };

const text = (t, o) => s.addText(t, { isTextBox: true, fontFace: BODY, color: INK, valign: "top", margin: 0, ...o });
const header = (t, x, y, w) => text(t, { x, y, w, h: 0.5, fontFace: HEAD, fontSize: 26, bold: true, color: WINE });
const para = (runs, x, y, w, h, size = 18) => text(runs, { x, y, w, h, fontSize: size, paraSpaceAfter: 6 });

// Title block
text("Editable Playing Intensity in Solo Violin Recordings", {
  x: 0.6, y: 0.4, w: 22.8, h: 0.9, fontFace: HEAD, fontSize: 52, bold: true,
});
text("Kevin Huang  ·  CS 4824 / ECE 4424 Machine Learning, Virginia Tech  ·  Milestone, October 2026  ·  Code: github.com/xgbwei/ViolinIntensity (private, access on request)", {
  x: 0.6, y: 1.33, w: 22.8, h: 0.4, fontSize: 18, color: MUTED,
});

// Strongest preliminary conclusion
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 1.9, w: 22.8, h: 1.2, fill: { color: TINT }, line: { color: TINT }, rectRadius: 0.12 });
text([
  { text: "Strongest preliminary conclusion  ", options: { bold: true, color: WINE } },
  { text: "The model changes loudness accurately but does not reproduce the violin's timbre, even with no edit. That is most of why plain gain + EQ stays closer to the real recordings. Louder edits also do not reliably get brighter, and pitch-tracker errors reach the output." },
], { x: 0.95, y: 1.97, w: 22.1, h: 1.05, fontSize: 23, valign: "middle" });

// Column geometry
const top = 3.4;
const c1 = { x: 0.6, w: 6.7 }, c2 = { x: 7.75, w: 9.3 }, c3 = { x: 17.5, w: 5.9 };

// Column 1: problem, question, approach
header("Problem", c1.x, top, c1.w);
para([
  { text: "Musicians sometimes want a recorded violin passage to sound more gently or forcefully played, without re-recording. Real intensity changes tone, not just volume: louder playing is brighter.", options: { breakLine: true } },
  { text: "Current tools: ", options: { bold: true } },
  { text: "gain, EQ and envelope shaping change volume and tone balance, not playing character." },
], c1.x, top + 0.55, c1.w, 2.3);

header("Question", c1.x, top + 2.95, c1.w);
para("Can a learned analysis-and-resynthesis model change playing intensity, tone included, while keeping pitch and timing — better than gain + EQ, and on a library it never saw?",
  c1.x, top + 3.5, c1.w, 1.45);

header("Approach", c1.x, top + 5.05, c1.w);
const steps = [
  ["1", "Render the same melody at 5 dynamic levels", "Kontakt sample libraries: Stradivari, Guarneri (one maker), Spitfire; separate, bowed and fingered notes. 3,048 renders."],
  ["2", "Train a DDSP synthesizer", "Neural net turns pitch, loudness and a tone summary into harmonics + noise."],
  ["3", "Edit = shift the loudness curve", "Score against the real render at the target level."],
];
steps.forEach(([n, head, body], i) => {
  const y = top + 5.65 + i * 1.3;
  s.addShape(pres.shapes.OVAL, { x: c1.x, y: y + 0.05, w: 0.5, h: 0.5, fill: { color: WINE }, line: { color: WINE } });
  text(n, { x: c1.x, y: y + 0.05, w: 0.5, h: 0.5, fontSize: 18, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
  text([
    { text: head, options: { bold: true, breakLine: true } },
    { text: body, options: { color: MUTED, fontSize: 15 } },
  ], { x: c1.x + 0.7, y, w: c1.w - 0.7, h: 1.2, fontSize: 17 });
});

// Column 2: evidence
header("Evidence (test melodies never used in training)", c2.x, top, c2.w);
const figH = c2.w / 1.614;
s.addImage({ path: FIG, x: c2.x, y: top + 0.6, w: c2.w, h: figH, altText: "Results: distance after edit, brightness change, and loudness and brightness sweeps for model B" });
text("Model A: trained on Stradivari + Guarneri (Spitfire unseen). Model B: adds Spitfire. A2/B2: retrained with the edit's own inputs. (a) median and spread over phrases; (b) median and 90% interval; (c, d) model B shifting loudness by −9 to +9 dB. Loudness error after an edit: 0.5–1.0 dB.", {
  x: c2.x, y: top + 0.7 + figH, w: c2.w, h: 0.8, fontSize: 14, color: MUTED,
});

header("Main failure: timbre (listening by author only)", c2.x, top + 1.5 + figH, c2.w);
para([
  { text: "With no edit, output does not sound like the input or a convincing violin: 4.8–5.0 dB from the input where pitch is right (two real takes: 1.1 dB).", options: { bullet: true, breakLine: true } },
  { text: "Nearly all of the model's error in (a) is there before any edit; gain and EQ start from the real audio.", options: { bullet: true, breakLine: true } },
  { text: "Edits sound louder; any tone change is too subtle to separate from gain (not loudness-matched).", options: { bullet: true, breakLine: true } },
  { text: "Pitch is wrong where the tracker fails (0.9–14% of loud frames); the pitch score skips most of these.", options: { bullet: true } },
], c2.x, top + 2.05 + figH, c2.w, 1.65, 15);

// Column 3: why, limits, next, survey
header("Why tone doesn't follow", c3.x, top, c3.w);
const th = { bold: true, color: WINE, fontSize: 14, fontFace: BODY };
const td = { fontSize: 14, fontFace: BODY, color: INK };
const num = (t) => ({ text: t, options: { ...td, align: "right" } });
s.addTable([
  [{ text: "Input swapped in from level 4", options: th }, { text: "Strad./Guar.", options: { ...th, align: "right" } }, { text: "Spitfire", options: { ...th, align: "right" } }],
  [{ text: "Real recordings (level 2 → 4)", options: td }, num("+0.81"), num("+0.78")],
  [{ text: "The edit (loudness shifted)", options: td }, num("−0.04"), num("+0.45")],
  [{ text: "Loudness curve shape", options: td }, num("+0.28"), num("+0.70")],
  [{ text: "Tone summary", options: td }, num("−0.01"), num("0.00")],
], { x: c3.x, y: top + 0.55, w: c3.w, colW: [3.3, 1.4, 1.2], rowH: 0.34, border: { type: "solid", pt: 0.75, color: LINE }, margin: 0.05 });
text("Brightness change (dB) of model B's output when one level-2 input is replaced by its level-4 version.",
  { x: c3.x, y: top + 2.35, w: c3.w, h: 0.5, fontSize: 13, color: MUTED });
para("Each level uses different samples, so its loudness curve has its own details. The model learned those details, not “louder is brighter.” Retraining with the edit's own inputs changed little.",
  c3.x, top + 2.95, c3.w, 0.95, 15);

header("Limitations", c3.x, top + 4.0, c3.w);
para([
  { text: "Cause of the wrong timbre is not yet known.", options: { bullet: true, breakLine: true } },
  { text: "Sample-library renders only; informal listening only.", options: { bullet: true, breakLine: true } },
  { text: "Real tone change is small (0.8–1.9 dB softest to loudest), partly above 8 kHz, which the 16 kHz model drops.", options: { bullet: true, breakLine: true } },
  { text: "Model A fails on Spitfire (unseen maker).", options: { bullet: true } },
], c3.x, top + 4.55, c3.w, 1.5, 15);

header("Next test", c3.x, top + 6.3, c3.w);
para("Fix the pitch input (simple), then the main work: getting the timbre right. Then a library neither model saw (VSL or Vir2): does training on two makers help? Then real recordings.",
  c3.x, top + 6.85, c3.w, 0.8, 15);

header("Class survey connection", c3.x, top + 7.75, c3.w);
para("A good score on familiar recordings does not justify use on a new one. Without evidence that tone changes correctly, the musician should use gain/EQ and keep the original.",
  c3.x, top + 8.3, c3.w, 1.05, 15);

// Footer: references and AI use
text("References: Engel et al., DDSP, ICLR 2020 · Wu et al., MIDI-DDSP, ICLR 2022 · Kim et al., CREPE, ICASSP 2018 · Spotify pedalboard. AI assistance: Claude Code (Anthropic) wrote the code under my direction, ran the experiments and drafted this poster; I set the design, set up the libraries, checked renders and model output by ear and reviewed the text.", {
  x: 0.6, y: 12.95, w: 22.8, h: 0.4, fontSize: 12, color: MUTED,
});

pres.writeFile({ fileName: OUT }).then(() => console.log("wrote " + OUT));
