"""Plain-language descriptions of every state and suggested step the app can return, so a client can show more than a code."""

STATES = {
    "calm": "Settled and at ease.",
    "focused": "Attention is steady and pointed at something.",
    "mixed": "More than one feeling at once.",
    "neutral": "Neither up nor down.",
    "overwhelmed": "Too much at once to process.",
    "restless": "Hard to settle; energy without a direction.",
    "stressed": "Under pressure or tense.",
}

ACTIONS = {
    "box_breathing": "Breathe in 4, hold 4, out 4, hold 4, for a few minutes.",
    "grounding": "Name five things you can see, four you can touch, three you can hear.",
    "deep_work": "Pick one task and work on it without switching for a set block of time.",
    "journaling": "Write freely for a few minutes about what is on your mind.",
    "rest": "Give yourself a proper break: lie down, stretch or take a short nap.",
    "light_planning": "Jot down the next two or three small things, nothing more.",
    "movement": "A short walk or stretch to let the energy out.",
    "sound_therapy": "Calm sounds or music to wind down.",
}

TIMINGS = {
    "now": "Right away.",
    "within_15_min": "In the next quarter of an hour.",
    "later_today": "Later today.",
    "tonight": "This evening.",
}


def describe(state=None, action=None, timing=None):
    """Descriptions for whichever of state, action and timing are given (unknown names map to None)."""
    return {
        "state": STATES.get(state) if state is not None else None,
        "action": ACTIONS.get(action) if action is not None else None,
        "timing": TIMINGS.get(timing) if timing is not None else None,
    }
