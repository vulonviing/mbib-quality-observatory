"""GABRIEL-based LLM validation of MBIB labels.

For each MBIB task we draw the same 5k sample the audit pipeline uses,
ask `gabriel.classify` whether each sentence matches a single binary label
that mirrors the task definition, then compare the LLM judgment to the
given MBIB label and to the cleanlab-flagged rows.

This is the validation layer that follows the three embedding-based
cleanlab probes. It is not itself part of the probe ensemble.
"""
from __future__ import annotations

# One positive-class definition per MBIB task. Wording mirrors the task
# definitions used by Wessel et al. (2023) so the LLM is told to apply the
# same rubric the human annotators were given.
LABEL_DEFS: dict[str, dict[str, str]] = {
    "linguistic_bias": {
        "biased": "The sentence contains linguistically biased language: loaded or emotionally charged wording, framing devices, partisan word choice, or other lexical cues of media bias.",
    },
    "cognitive_bias": {
        "biased": "The sentence reflects a cognitive bias such as one-sided framing, selective emphasis, confirmation-style reasoning, or stereotyping.",
    },
    "text_level_bias": {
        "biased": "Considered as a whole, the sentence exhibits media bias at the discourse / text level (not just an isolated loaded word).",
    },
    "hate_speech": {
        "hateful": "The sentence is hate speech: derogatory, dehumanizing, or hostile language directed at a person or group based on identity.",
    },
    "gender_bias": {
        "biased": "The sentence contains gender bias: gendered stereotypes, sexist framing, or unequal treatment of people based on gender.",
    },
    "racial_bias": {
        "biased": "The sentence contains racial bias: racial stereotypes, racist framing, or unequal treatment of people based on race or ethnicity.",
    },
    "fake_news": {
        "fake": "The sentence is part of a misleading or false news claim (fake news / disinformation).",
    },
    "political_bias": {
        "biased": "The sentence shows clear political or partisan bias toward one side of the political spectrum.",
    },
}


def positive_label_for(task: str) -> str:
    """Return the single positive-class key for a task (e.g. 'biased', 'hateful')."""
    return next(iter(LABEL_DEFS[task].keys()))
