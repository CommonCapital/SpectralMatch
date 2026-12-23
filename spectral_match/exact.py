"""Exact landmark hash-table reference implementation.

Uses identical feature extraction and temporal decision rule as the vector engine.
Tuple keys have equality semantics even when Python hash values collide.
This is a controlled baseline, not Shazam's proprietary implementation.
"""
from collections import defaultdict
import numpy as np
from .fingerprint import fingerprint, SCALE
from .engine import resolve_votes

class ExactIndex:
    def __init__(self):
        self.index = defaultdict(list)
        self.titles = {}

    def add(self, x, title, track_id):
        lm = fingerprint(x)
        self.titles[track_id] = title
        for raw, frame in zip(np.rint(lm.vectors * SCALE).astype(int), lm.frames):
            self.index[tuple(raw)].append((track_id, int(frame)))

    def recognize(self, x, **kwargs):
        lm = fingerprint(x)
        votes = defaultdict(set)
        for i, (raw, frame) in enumerate(zip(np.rint(lm.vectors * SCALE).astype(int), lm.frames)):
            for track, anchor in self.index.get(tuple(raw), ()):
                offset = anchor - int(frame)
                for delta in (-1, 0, 1):
                    votes[track, offset + delta].add(i)
        return resolve_votes(votes, self.titles, lm, **kwargs)
