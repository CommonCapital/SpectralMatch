"""Qdrant landmark index and temporal consensus recognizer."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import uuid
import numpy as np
from qdrant_client import QdrantClient, models
from .fingerprint import COLLECTION, HOP, RATE, fingerprint, read_audio

@dataclass(frozen=True)
class Result:
    track_id: str
    title: str
    offset_seconds: float
    votes: int
    matched_fraction: float
    aligned_span_seconds: float
    runner_up_votes: int

class Engine:
    def __init__(self, path="spectral_db", url=None, api_key=None):
        self.client = QdrantClient(url=url, api_key=api_key) if url else QdrantClient(path=path)
        if not self.client.collection_exists(COLLECTION):
            self.client.create_collection(collection_name=COLLECTION,
                vectors_config=models.VectorParams(size=3, distance=models.Distance.EUCLID))

    def close(self):
        self.client.close()

    def add(self, x, title, track_id=None):
        x = np.asarray(x, dtype=np.float32)
        lm = fingerprint(x)
        if not len(lm.frames):
            raise ValueError("Audio has no usable landmarks.")
        track_id = track_id or hashlib.sha256(x.tobytes()).hexdigest()[:24]
        # Replace rows for this track to avoid stale fingerprints.
        self.client.delete(collection_name=COLLECTION, wait=True,
            points_selector=models.FilterSelector(filter=models.Filter(must=[
                models.FieldCondition(key="track_id", match=models.MatchValue(value=track_id))])))
        for start in range(0, len(lm.frames), 512):
            points = [models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{track_id}:{i}")),
                vector=lm.vectors[i].tolist(),
                payload={"track_id": track_id, "title": title, "frame": int(lm.frames[i])})
                for i in range(start,min(start+512,len(lm.frames)))]
            self.client.upsert(collection_name=COLLECTION, points=points, wait=True)
        return track_id, len(lm.frames)

    def add_file(self, path, title=None):
        from pathlib import Path
        return self.add(read_audio(path), title or Path(path).stem)

    def recognize(self, x, radius=2.0, neighbors=24, min_votes=12,
                  min_fraction=0.045, min_span=0.65):
        if radius <= 0 or neighbors < 1:
            raise ValueError("radius and neighbors must be positive")
        lm = fingerprint(x)
        if not len(lm.frames):
            return None
        votes = defaultdict(set)
        titles = {}
        for start in range(0, len(lm.frames), 128):
            requests = [models.QueryRequest(query=v.tolist(), limit=neighbors, with_payload=True)
                        for v in lm.vectors[start:start+128]]
            responses = self.client.query_batch_points(collection_name=COLLECTION, requests=requests)
            for i, response in enumerate(responses, start):
                for hit in response.points:
                    # For Euclidean distance, lower is closer.
                    if hit.score > radius:
                        continue
                    p = hit.payload
                    track = p["track_id"]
                    titles[track] = p["title"]
                    offset = int(p["frame"]) - int(lm.frames[i])
                    # ±1 frame tolerance; each query pair can vote once per bin.
                    for delta in (-1,0,1):
                        votes[track, offset+delta].add(i)
        return resolve_votes(votes, titles, lm, min_votes, min_fraction, min_span)

    def recognize_file(self, path, **kwargs):
        return self.recognize(read_audio(path), **kwargs)


def resolve_votes(votes, titles, lm, min_votes=12, min_fraction=0.045, min_span=0.65):
    """Shared temporal consensus for both retrieval methods."""
    if not votes:
        return None
    per_track = {}
    for (track, offset), indices in votes.items():
        rank = (len(indices), -abs(offset))
        if track not in per_track or rank > per_track[track][0]:
            per_track[track] = (rank, offset, indices)
    ranking = sorted(per_track.items(), key=lambda entry: entry[1][0], reverse=True)
    track, (_, offset, indices) = ranking[0]
    n = len(indices)
    fraction = n / len(lm.frames)
    span = float(np.ptp(lm.frames[list(indices)]))*HOP/RATE
    runner = ranking[1][1][0][0] if len(ranking)>1 else 0
    if n < min_votes or fraction < min_fraction or span < min_span or n < 1.3*runner:
        return None
    return Result(track, titles[track], offset*HOP/RATE, n, fraction, span, runner)
