# Contributing

Fork the repository, create a branch, and submit a pull request that explains the problem, change and validation. Install Python 3.10+ and FFmpeg, then run:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m benchmarks.run --out benchmark-local.json
```

Use deterministic seeds for synthetic signals and add regression tests for changes. Report corpus sizes, versions, query duration, false accept/reject cases, latency and both baseline and proposed methods for performance claims. Do not submit copyrighted recordings unless redistribution is authorized. Submit only contributions that you have permission to license under MIT.

Do not claim performance against the commercial Shazam service unless directly measured. Keep algorithmic comparisons distinct from product comparisons.
