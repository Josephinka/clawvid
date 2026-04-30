#!/usr/bin/env python3
"""
Run this first to verify your encodings.pickle is valid.
source ~/doc-env/bin/activate && python check_encodings.py
"""
import pickle, sys, os

paths = [
    "/home/josephine/face_recognition/encodings.pickle",
    "/home/josephine/face_recognition/embeddings.pickle",
]

for path in paths:
    if not os.path.exists(path):
        print(f"[SKIP] {path} – not found")
        continue
    with open(path, "rb") as f:
        data = pickle.load(f)
    print(f"\n{'='*50}")
    print(f"File : {path}")
    print(f"Type : {type(data)}")
    if isinstance(data, dict):
        for k, v in data.items():
            try:
                print(f"  Key '{k}': {len(v)} entries, type={type(v[0])}")
            except Exception:
                print(f"  Key '{k}': {v}")
    if "names" in data:
        from collections import Counter
        counts = Counter(data["names"])
        print(f"  People: {dict(counts)}")
    if "labels" in data:
        from collections import Counter
        counts = Counter(data["labels"])
        print(f"  People: {dict(counts)}")
