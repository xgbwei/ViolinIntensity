"""MIDI settings for each saved patch state (kontakt_render/states/<name>.bin).

For each playing mode a patch supports:
    keyswitch  note sent before the phrase to select the mode, or None
    velocity   velocity of every played note (Spitfire legato patches pick the transition type by velocity)
constant_cc: controllers sent at the start of every file and never changed. CC1 (dynamics) is
set per file and is the only controller that differs within a soft/loud set.

Kontakt names MIDI note 60 "C3", so its C1 is note 36 and D1 is note 38.
"""

E_INSTRUMENTS = {
    # Stradivari / Guarneri, Sustain articulation. Keyswitches set up by hand in each state:
    # C1 = Sustain with Fingered legato, D1 = Sustain with Bowed legato.
    # Separate notes don't depend on legato mode, but a keyswitch still selects Sustain.
    "modes": {
        "separate": {"keyswitch": 36, "velocity": 80},
        "fingered": {"keyswitch": 36, "velocity": 80},
        "bowed": {"keyswitch": 38, "velocity": 80},
    },
    "constant_cc": {11: 100},
}

# Spitfire Solo Strings: CC21 is vibrato. 70 is a moderate amount; the value is a choice, held fixed.
SPITFIRE_CC = {11: 100, 21: 70}

# Patch -> instrument it records. The two Spitfire patches are the same violin and player.
LIBRARY = {
    "stradivari": "stradivari",
    "guarneri": "guarneri",
    "spitfire_1st_desk": "spitfire_1st_desk",
    "spitfire_1st_desk_legato": "spitfire_1st_desk",
}

PATCHES = {
    "stradivari": E_INSTRUMENTS,
    "guarneri": E_INSTRUMENTS,
    # Basic 1st Desk patch, "Long" articulation (the default, restored before every render).
    "spitfire_1st_desk": {
        "modes": {"separate": {"keyswitch": None, "velocity": 80}},
        "constant_cc": SPITFIRE_CC,
    },
    # 1st Desk Legato patch. Velocity of the joining note picks the transition:
    # 1-19 portamento, 20-84 fingered, 85-127 bowed.
    "spitfire_1st_desk_legato": {
        "modes": {
            "fingered": {"keyswitch": None, "velocity": 50},
            "bowed": {"keyswitch": None, "velocity": 110},
        },
        "constant_cc": SPITFIRE_CC,
    },
}
