"""Pitch-shift based voice obfuscation (Q3).

Pitch shifting moves F0 and, with this phase-vocoder implementation, the spectral
envelope with it. It is a perceptual disguise, not a privacy guarantee: shifts are
invertible and speaker-verification systems can still link shifted voices
(docs/REPORT.md, issue Q3-4).
"""

import torchaudio.transforms as T


class PrivacyTransformer:
    def __init__(self, sample_rate=16000):
        self.sr = sample_rate

    def obfuscate(self, waveform, n_steps=4.0):
        """Shift pitch by ``n_steps`` semitones; ``waveform`` is a (channels, time) tensor."""
        pitch_shift = T.PitchShift(self.sr, n_steps=n_steps)
        return pitch_shift(waveform)
