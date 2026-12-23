# Benchmark methodology

## Design

The two methods share the FFT, peak detector, pair selector, scaling, query, offset tolerance and rejection thresholds. The baseline uses integer landmark tuples as hash-table keys and retrieves all exact matches. The proposed method uses Qdrant Euclidean nearest-neighbor retrieval (radius 2.0, top 24). Both use the same temporal consensus implementation. There is no model fitting or training. This isolates retrieval semantics, not the commercial Shazam system.

Four 15-second deterministic synthetic harmonic sequences (seeds 0–3) are indexed. The query is a five-second excerpt of track 2 beginning 4 seconds plus 73 samples into the audio. White noise uses a fixed seed and 8 dB SNR; gain is 0.17; pitch is changed by regenerating the same note sequence at 1.004× frequency without changing note timings, not by a general-purpose pitch-shifter; speed uses polyphase resampling at 1000/1003. Negative controls are another sequence and digital silence.

## Observations

| Query condition | Exact hash votes | Fuzzy vector votes | Evidence multiplier |
| --- | ---: | ---: | ---: |
| Clean recording | 635 | 993 | 1.56× |
| Reduced volume | 635 | 993 | 1.56× |
| White noise (8 dB SNR) | 423 | 732 | 1.73× |
| Pitch shift (+0.4%) | 166 | 961 | 5.79× |
| Speed increase (+0.3%) | 225 | 959 | 4.26× |

Both identify all five known queries and reject both controls under the fixed thresholds. The positive queries are transformations of a single reference excerpt, not five independent songs. A vote counts a unique query landmark that participates in the selected track/offset bin. This is not a recall estimate against manually labeled true landmark correspondences or a statistical accuracy uplift.

Raw evidence includes per-case matched fraction, offsets, runner-up votes, temporal span, and wall-clock timings in results.json. Latencies were collected once on the current CPU using embedded Qdrant and an in-memory hash table; this is not a fair production database speed test. It shows the prototype's overhead. The fuzzy implementation uses a broader candidate set and may have lower precision on real corpora. The exact implementation does not impose a top-K cap. Server/HNSW performance is not measured.

## Reproduce

From the repository root with dependencies installed:

```bash
python -m benchmarks.run --out benchmark-local.json
python -m unittest discover -s tests -v
```

The benchmark does not require FFmpeg, but the CLI integration test requires it. The synthetic generator is in the benchmark script; no audio recordings are distributed.

## Follow-up evaluation

Use many independently held-out tracks and segments, real microphone captures, lossy compression, reverb, noise, and controlled transformations. Measure track-level top-1 recall and open-set false accepts at fixed operating points, compare latency distributions and index sizes at multiple corpus scales, and publish corpus rights, seeds, versions, and configurations. Compare directly to the commercial service only with a documented, permitted protocol.
