# Poster video script (about 2 minutes)

Read with the poster on screen. About 340 words, which runs slightly over 2 minutes at 150 words per minute; the "Why tone doesn't follow" paragraph is the easiest to shorten. Brackets say what to point at.

---

**[Title and problem, left column]**
Sometimes you want a recorded violin passage to sound more gently or forcefully played. Turning it up or adding EQ changes the volume and tone balance, but real playing intensity also changes the tone: louder playing is brighter. My question is whether a learned model can make that change while keeping pitch and timing, do it better than gain and EQ, and still work on a sample library it never saw.

**[Approach]**
I rendered the same random melodies at five dynamic levels from commercial sample libraries: two violins from one maker, and a Spitfire violin. That gives pairs where only the playing intensity differs. I trained a DDSP model, a neural network that drives a harmonic synthesizer from pitch and loudness. The edit shifts the loudness curve, and I compare the result with the real render at the target level.

**[Conclusion box, then Evidence figure]**
The strongest result so far: the model changes loudness accurately, within about a decibel. But it is further from the real recordings than plain gain or gain plus EQ, panel a. And in panel b, real recordings get brighter as they get louder, while the model's edits barely change the tone, except for model B on Spitfire, a library it trained on. Model A, which never saw Spitfire, fails there.

**[What listening found, below the figure]**
Listening showed what the scores missed: timbre sounds wrong even with no edit, and pitch is audibly off in places. The pitch errors come from the pitch tracker, and my pitch score skips the frames where the tracker is unsure.

**[Why tone doesn't follow]**
Swapping the model's inputs one at a time showed that tone comes from small details in the loudness curve, not from how loud the input is.

**[Limitations and next test]**
These are sample-library renders only, and the real tone change is small. Next: fix the pitch input and retrain, then test on a library neither model has seen, then on real recordings.

**[Class survey connection]**
For the class survey: a good score on familiar recordings doesn't justify using the edit on a new one. Without evidence that the tone changes correctly, the musician should stick with gain and EQ and keep the original.
