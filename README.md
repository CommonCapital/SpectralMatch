# SpectralMatch

MIT-licensed • Python 3.10+ • Research prototype

An experimental, original music recognizer inspired by classical audio-landmark fingerprinting, replacing exact hash lookup with **fuzzy vector search in Qdrant**. No neural networks, training, GPU, or third-party music corpus required.

![SpectralMatch pipeline from audio decoding through Fourier transform, landmark pairing, vector retrieval and temporal voting](docs/images/architecture.png)

## Desktop workspace

After installation, run `spectral-match studio` with a Tk-enabled Python. Choose **Add recordings** to index reference audio, then **Choose excerpt** to identify a clip. Session results show the matched title, time offset, and aligned votes. To open another local index, run `spectral-match --db /path/to/index studio`.

## Why fuzzy lookup is an advantage

Classical Shazam-style fingerprinting encodes time-frequency landmark pairs into discrete hash keys. Slight quantization changes can make otherwise corresponding landmarks produce different keys. SpectralMatch instead searches a continuous neighborhood of weighted frequency and time values; this can recover displaced landmarks before verifying the temporal alignment.

**Measured result: 5.79× more aligned fingerprint votes on a +0.4% pitch-shifted sample** (961 vs 166), compared with our independent exact-hash reference, which uses the same features and voting logic. With a slight speed change we observed 4.26× more votes. Both methods recognized all five known queries and rejected both negative queries in this small test.

![Benchmark: exact hash versus fuzzy vector aligned fingerprint votes across five conditions](docs/images/benchmark_comparison.png)

| Query condition | Exact hash votes | Fuzzy vector votes | Evidence multiplier |
| --- | ---: | ---: | ---: |
| Clean recording | 635 | 993 | 1.56× |
| Reduced volume | 635 | 993 | 1.56× |
| White noise (8 dB SNR) | 423 | 732 | 1.73× |
| Pitch shift (+0.4%) | 166 | 961 | 5.79× |
| Speed increase (+0.3%) | 225 | 959 | 4.26× |

The corpus contains four synthetic 15-second tracks (12,376 indexed landmarks). Each known query is a five-second excerpt from one indexed track, with deterministic alterations. Vote counts are supporting evidence, not recognition accuracy or a calibrated confidence probability.

**Scope:** this is an advantage over our controlled implementation of the classical exact-landmark retrieval approach—not evidence that SpectralMatch outperforms the current Shazam product. The commercial system was not tested. Fuzzy retrieval also admits more irrelevant matches and was substantially slower than the in-memory exact hash baseline in this small local benchmark. A large real-recording corpus, calibrated rejection rates and server-mode latency tests are needed before claiming an end-to-end advantage.

See [benchmark methodology](docs/BENCHMARK.md), [machine-readable results](benchmarks/results.json), and the original paper by Avery Wang, [An Industrial-Strength Audio Search Algorithm (ISMIR 2003)](https://www.ee.columbia.edu/~dpwe/papers/Wang03-shazam.pdf).

## Architecture

1. FFmpeg decodes audio to 11,025 Hz mono PCM.
2. A Hann-windowed short-time Fourier transform (1024 samples, hop 256) generates time-frequency magnitudes.
3. A 7×7 maximum filter locates salient spectral peaks; retain up to 18 per ~0.51 s block. Ignore low energy peaks and frequencies outside ~86–4511 Hz.
4. Pair each anchor with up to eight subsequent peaks between 4 and 52 frames later.
5. Insert floating-point vectors into Qdrant, with Euclidean distance:

   `v = [f_anchor / 1.5, f_target / 1.5, delta_frames / 2.0]`

   Frequencies are FFT bin indices; delta is in STFT frames. This scaling acts as a weighted distance, so frequencies and time can each tolerate small changes. One frequency bin is ~10.77 Hz; one frame is ~23.22 ms.
6. For each query vector, retrieve up to 24 nearest neighbors within radius 2.0. Qdrant payloads hold the track identifier, title and anchor frame.
7. For each hit, vote for `database_frame - query_frame`. Spread votes over adjacent offset bins to absorb frame rounding; deduplicate query-pair votes per track and offset. A candidate must show enough votes, coverage, temporal span and separation from the next track. Otherwise return no match.

![Actual synthetic audio spectrogram and extracted landmark pairing](docs/images/spectral_landmarks.png)

Distance alone doesn't identify a song: short spectral pairs are ambiguous. Temporal consensus is the essential second stage. Matched fraction is heuristic evidence, **not** a calibrated probability.

## Install

Python 3.10+ and FFmpeg on PATH. On Ubuntu: `sudo apt install ffmpeg`. On macOS: `brew install ffmpeg`. On Windows install FFmpeg and add its bin directory to PATH.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
```

## Run

```bash
spectral-match --db ./music_db index song1.wav song2.mp3 song3.flac
spectral-match --db ./music_db identify recording.wav
spectral-match --db ./music_db identify recording.wav --radius 2.5 --neighbors 48
```

To obtain a sample recording from an audio file you have rights to use:

```bash
ffmpeg -ss 15 -i song1.wav -t 5 recording.wav
```

Results are JSON with track name, estimated position in the reference track, voting statistics, and matched fraction, or `{"match": null}`. Reindexing identical decoded PCM replaces existing records. Local Qdrant storage persists across runs; only one client process should open a local database at a time.

### Server mode (optional)

For a larger experimental collection, run a Qdrant server separately and pass its URL. Use authenticated TLS for remote deployments and set QDRANT_API_KEY if configured.

```bash
spectral-match --url http://localhost:6333 index song1.wav song2.wav
spectral-match --url http://localhost:6333 identify recording.wav
```

Embedded Qdrant mode uses local exact vector search; a standalone Qdrant server can use its HNSW index when the collection has sufficient data and indexing is enabled. Standalone server mode is provided but not tested here.

## Test

```bash
python -m unittest discover -s tests -v
```

Tests generate their own deterministic harmonic clips, index four tracks, reopen the persistent Qdrant database, then test clean, gain-shifted, noisy, slightly pitch-shifted and slightly speed-shifted queries, unknown audio and silence. They also compare the independent exact-hash baseline with the fuzzy database engine. See test-log.txt for the executed test output.

Run the standalone benchmark and generate machine-readable output:

```bash
python -m benchmarks.run --out benchmark-local.json
```

Regenerate the included figures from the synthetic audio and saved benchmark data:

```bash
python -m pip install matplotlib
python -m benchmarks.plot_results
```

For reproduction of the captured Python 3.12 environment, install requirements-benchmark.txt first. Other supported versions may yield small numeric or timing differences.

## Limitations and next steps

- This is a research prototype, not a production catalog. Synthetic audio is useful for regression testing but not a substitute for real music, device recordings, compression, reverberation and large-scale evaluation.
- The current absolute-frequency representation is tolerant to small jitter, not invariant to pitch or tempo. Strong changes, new covers, humming or live rearrangements may not be recognized.
- Radius, peak selection and rejection thresholds are prototype choices. Calibrate using a separate held-out corpus before drawing conclusions about real accuracy.
- Exact 3-D vectors may be densely shared across songs. Larger catalogs need stronger features, more candidate neighbors, efficient batch queries, frequency rarity weighting, and larger real-world benchmarks against hash lookup. Wider search trades precision/latency for recall.
- Current ingestion decodes entire files in memory. Add chunking with overlap for long recordings, an atomic ingestion protocol, microphone streaming, stronger duplicate control and service concurrency for production.
- Index only music you are authorized to process. No music is distributed in this repository.

## Project resources

- [MIT license](LICENSE)
- [Contributing](CONTRIBUTING.md)
- [Security](SECURITY.md)
- [Changelog](CHANGELOG.md)
- [Citation](CITATION.cff)

SpectralMatch is independent and is not affiliated with Shazam or Apple. The repository contains no Shazam software or audio catalog.
# SpectralMatch
