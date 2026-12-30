#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Smoke test: run the full pipeline on a short clip without the UI.

Usage: python smoke_test.py <video_path>
"""
import os
import sys
import tempfile
import time

import pipeline

video = sys.argv[1]
t0 = time.time()
records = pipeline.analyze_video(
    video,
    progress_cb=lambda f, m: print(f"[{f*100:5.1f}%] {m}", flush=True),
    preview_cb=lambda img, t: print(f"  preview @{t:.0f}s, {img.shape}", flush=True),
    preview_every=30)
print(f"records: {len(records)} in {time.time()-t0:.0f}s")

groups = pipeline.group_characters(records)
print(f"groups: {[(r, len(g)) for r, g in groups]}")
names = [f"角色{r+1}" for r, _ in groups]

tmp = tempfile.mkdtemp()
fig = pipeline.timeline_figure(records, groups, names, title="smoke test")
fig.savefig(os.path.join(tmp, "timeline.png"), dpi=100)
fig2 = pipeline.profile_figure(records, groups, names)
fig2.savefig(os.path.join(tmp, "profile.png"), dpi=100)
for row in pipeline.character_stats(records, groups, names):
    print(row)
for r, g in groups:
    alb = pipeline.character_album(records, g)
    pk = pipeline.emotion_peaks(records, g)
    print(f"rank{r}: album {alb.shape}, peaks {pk.shape}")
print("ARTEFACTS_DIR:", tmp)
print("SMOKE TEST PASSED")
