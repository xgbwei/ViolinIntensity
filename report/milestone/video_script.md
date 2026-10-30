# Poster video script (about 2 minutes)

Record with the poster on screen and zoom to each section named in brackets. Play the clip out loud during the take, or add it when editing. If it runs long, cut "and my score skips most of them" first.

- **Clip 1:** `renders/video_clips/clip1_tone_stradivari.wav` (input, then model B with no edit)

---

**[Title, then Problem]**
Say a violin passage should have been played more gently or forcefully. Gain changes volume and EQ changes tone balance, but real intensity also changes timbre and how notes start and fade.

**[Question]**
Can a machine learning model make that change, keep pitch and timing, beat gain and EQ, and work on a violin it never trained on?

**[Approach]**
I rendered melodies at five dynamic levels, using two solo violin libraries by Native Instruments and one by Spitfire. The model, DDSP, is a neural network that controls a synthesizer from pitch, loudness and a tone summary. An edit shifts the loudness, and I compare the result with the real render at that level.

**[Conclusion box]**
The strongest result so far is that the model changes loudness accurately, within about a decibel, but doesn't sound like the violin it's given.

**[Main failure: timbre, first bullet]**
Here's an input, then the model rebuilding it with no edit.

**[Play clip 1]**

Right notes, but to my ear not a convincing violin. It's about 5 decibels from the input, and two real takes differ by about 1.

**[Evidence figure, panel a]**
Nearly all of the model's error in panel a is there before any edit. Gain and EQ start from the real audio, so they stay closer. Model A, which never saw Spitfire, does worse there than doing nothing.

**[Panel b]**
Real recordings also get brighter when louder, panel b, but the model's edits barely do, except model B on Spitfire, which it trained on.

**[Main failure: timbre, pitch bullet]**
Pitch also goes wrong where my tracker fails, on 1 to 14 percent of loud moments, and my score skips most of them.

**[Limitations, then Next test]**
These are sample libraries, not real players, and the listening is only mine. Next: fix pitch, which is simple, then the hard part: getting the timbre right. Then test an unseen library and real recordings.

**[Class survey connection]**
For the class survey: a good score on familiar recordings doesn't justify using this on a new one. For now, musicians should use gain and EQ.
