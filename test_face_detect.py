#!/usr/bin/env python3
"""
Test face detection on a saved capture — no camera needed.
Usage:  python test_face_detect.py /tmp/face_captures/capture_0002.jpg
"""
import sys, cv2, face_recognition, numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/face_captures/capture_0002.jpg"
bgr  = cv2.imread(path)
if bgr is None:
    print(f"Cannot open {path}"); sys.exit(1)

rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
print(f"Image size: {rgb.shape[1]}x{rgb.shape[0]}")

# CLAHE
lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
l, a, b = cv2.split(lab)
l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8)).apply(l)
enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)

# Save enhanced version next to original for visual comparison
enh_path = path.replace(".jpg", "_enhanced.jpg")
cv2.imwrite(enh_path, cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR))
print(f"Enhanced saved → {enh_path}")

for label, img in [("original", rgb), ("enhanced", enhanced)]:
    for w in (800, 640, 480):
        h = int(img.shape[0] * w / img.shape[1])
        small = cv2.resize(img, (w, h))
        for up in (1, 2):
            locs = face_recognition.face_locations(small,
                       number_of_times_to_upsample=up, model="hog")
            status = f"✓ {len(locs)} face(s)" if locs else "✗ none"
            print(f"  {label:10s} w={w} upsample={up} → {status}")
