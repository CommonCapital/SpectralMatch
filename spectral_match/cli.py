import argparse
import json
import os
from dataclasses import asdict
from .engine import Engine

def main():
    p = argparse.ArgumentParser(description="FFT landmark music search using Qdrant")
    p.add_argument("--db", default="spectral_db")
    p.add_argument("--url", default=os.getenv("QDRANT_URL"))
    subs = p.add_subparsers(dest="command", required=True)
    add = subs.add_parser("index")
    add.add_argument("audio", nargs="+")
    query = subs.add_parser("identify")
    query.add_argument("audio")
    query.add_argument("--radius", type=float, default=2.0)
    query.add_argument("--neighbors", type=int, default=24)
    subs.add_parser("studio", help="Open the desktop audio workspace")
    a = p.parse_args()
    if a.command == "studio":
        try:
            from .studio import launch
        except ImportError as exc:
            if exc.name in {"tkinter", "_tkinter"}:
                p.error("Studio requires Tk support for your Python installation.")
            raise
        launch(a.db, a.url, os.getenv("QDRANT_API_KEY"))
        return
    engine = Engine(a.db, a.url, os.getenv("QDRANT_API_KEY"))
    try:
        if a.command == "index":
            for path in a.audio:
                track, count=engine.add_file(path)
                print(json.dumps({"file":path,"track_id":track,"landmarks":count}))
        else:
            result=engine.recognize_file(a.audio, radius=a.radius, neighbors=a.neighbors)
            print(json.dumps(asdict(result) if result else {"match":None}, indent=2))
    finally:
        engine.close()

if __name__ == "__main__":
    main()
