#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Meme generator: find the most dramatic frames and caption them.

Two kinds of moments:
  - 突变帧 (swing): largest change of the emotion distribution between
    consecutive samples of one character  ||E[t] - E[t-1]||
  - 峰值帧 (peak): highest single-emotion confidence per character

Captions come from an offline template library (see TEMPLATES below); users
can extend it by editing meme_templates.txt next to this file (format:
trigger|caption, one per line, trigger = rise_<emotion> or peak_<emotion>).
"""
import os
import random

import cv2
import numpy as np

import pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
STUDIO = pipeline.STUDIO

# ---------------------------------------------------------------------------
# caption templates
# ---------------------------------------------------------------------------

RISE_TEMPLATES = {  # emotion whose probability jumped the most
    "angry":    ["破防了，彻底破防了", "我刀呢？？？", "怒气值正在加载…", "你再说一遍试试"],
    "disgust":  ["你退半步的动作是认真的吗", "嫌弃已经写在脸上了", "这是什么人间疾苦"],
    "fear":     ["当时我害怕极了", "你不要过来啊！！", "汗，流了下来", "心跳漏了一拍"],
    "happy":    ["绷不住了", "笑容逐渐变态", "笑容逐渐缺德", "他笑了，他装的"],
    "sad":      ["这是一个悲伤的故事", "泪，可以流吗", "破防了家人们", "笑容凝固在脸上"],
    "surprise": ["啊？", "还有这种操作？？", "我人傻了", "瞳孔地震"],
    "neutral":  ["瞬间职业假笑", "表情管理大师", "稳如老狗", "我装的.jpg"],
}

PEAK_TEMPLATES = {  # dominant emotion at the peak frame
    "angry":    ["愤怒的含金量还在上升", "全 员 恶 人", "气到模糊"],
    "disgust":  ["嫌弃.jpg", "地铁 老人 手机"],
    "fear":     ["害怕.jpg", "救命", "童年阴影预定"],
    "happy":    ["他真的很开心", "快乐溢出屏幕", "嘻嘻"],
    "sad":      ["悲伤逆流成河", "心疼giegie", "emo了"],
    "surprise": ["目瞪狗呆", "震惊我一整年"],
    "neutral":  ["面无表情.jpg", "我只会心疼哥哥", "泰山崩于前而色不变"],
}


def _load_user_templates():
    """Optional meme_templates.txt: lines of 'rise_happy|你的文案'."""
    path = os.path.join(HERE, "meme_templates.txt")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "|" not in line:
                continue
            key, caption = line.split("|", 1)
            kind, _, emo = key.strip().partition("_")
            bank = RISE_TEMPLATES if kind == "rise" else PEAK_TEMPLATES
            if emo in bank:
                bank[emo].append(caption.strip())


_load_user_templates()

# ---------------------------------------------------------------------------
# moment detection
# ---------------------------------------------------------------------------

MIN_DET = 0.6  # meme candidates need confident detections (filters false positives)


def find_swing_moments(records, idxs, top_k=3, min_gap=4.0, max_dt=3.0):
    """Largest emotion-distribution changes within one character.
    Returns [(t, emo_prev, emo_now, score)] sorted by score desc."""
    members = sorted((records[i] for i in idxs if records[i]["det_prob"] >= MIN_DET),
                     key=lambda r: r["t"])
    swings = []
    for a, b in zip(members, members[1:]):
        dt = b["t"] - a["t"]
        if dt <= 0 or dt > max_dt:  # ignore scene-cut gaps
            continue
        score = float(np.abs(b["emo"] - a["emo"]).sum())
        swings.append((b["t"], a["emo"], b["emo"], score))
    swings.sort(key=lambda s: -s[3])
    picked, times = [], []
    for s in swings:
        if all(abs(s[0] - t) > min_gap for t in times):
            picked.append(s)
            times.append(s[0])
        if len(picked) == top_k:
            break
    return picked


def find_peak_moments(records, idxs, top_k=3, min_gap=4.0):
    """Highest max-emotion-confidence frames of one character."""
    members = sorted((records[i] for i in idxs if records[i]["det_prob"] >= MIN_DET),
                     key=lambda r: -r["emo"].max())
    picked, times = [], []
    for r in members:
        if all(abs(r["t"] - t) > min_gap for t in times):
            picked.append((r["t"], None, r["emo"], float(r["emo"].max())))
            times.append(r["t"])
        if len(picked) == top_k:
            break
    return picked


def caption_for(emo_prev, emo_now, rng):
    """Choose a template based on the emotion transition (or pure peak)."""
    dom = STUDIO[int(np.argmax(emo_now))]
    if emo_prev is None:
        return rng.choice(PEAK_TEMPLATES[dom]), "峰值"
    d = emo_now - emo_prev
    rise = STUDIO[int(np.argmax(d))]
    if d.max() < 0.05:  # no real movement -> treat as peak
        return rng.choice(PEAK_TEMPLATES[dom]), "峰值"
    return rng.choice(RISE_TEMPLATES[rise]), "突变"

# ---------------------------------------------------------------------------
# frame grabbing & rendering
# ---------------------------------------------------------------------------

class FrameGrabber:
    """Sequential frame access: reliable on any container (POS_MSEC seek can
    land on the wrong shot in re-encoded clips). Feed timestamps ascending."""

    def __init__(self, video_path):
        self.cap = cv2.VideoCapture(video_path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.cur = -1  # index of last frame read

    def frame_at(self, t):
        target = int(round(t * self.fps))
        if target < self.cur:  # rewind (rare; timestamps should be ascending)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            self.cur = target - 1
        frame = None
        while self.cur < target:
            ok, f = self.cap.read()
            if not ok:
                break
            self.cur += 1
            frame = f
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if frame is not None else None

    def close(self):
        self.cap.release()


_FONT_CANDIDATES = [
    "msyhbd.ttc", "msyh.ttc", "simhei.ttf",                      # Windows
    "PingFang SC", "STHeiti",                                     # macOS
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",     # Linux
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]


def _find_font():
    from PIL import ImageFont
    for name in _FONT_CANDIDATES:
        try:
            ImageFont.truetype(name, 20)
            return name
        except OSError:
            continue
    return None


def render_meme(img_rgb, caption, max_w=720):
    """Classic meme: image + big stroked caption centered at the bottom."""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.fromarray(img_rgb)
    if img.width > max_w:
        img = img.resize((max_w, int(img.height * max_w / img.width)))
    draw = ImageDraw.Draw(img)
    font_name = _find_font()

    def fit(text, frac):
        size = max(16, int(img.width * frac))
        while size > 12:
            font = ImageFont.truetype(font_name, size) if font_name else ImageFont.load_default()
            if draw.textlength(text, font=font) <= img.width * 0.94:
                return font
            size -= 2
        return font

    font = fit(caption, 0.075)
    stroke = max(2, font.size // 12)
    x = (img.width - draw.textlength(caption, font=font)) / 2
    y = img.height - font.size * 1.35
    draw.text((x, y), caption, font=font, fill="white",
              stroke_width=stroke, stroke_fill="black")
    return img


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------

def generate_memes(records, groups, names, video_path, total=6, style="frame",
                   seed=None, swings_share=0.6):
    """Generate `total` memes across all characters.
    style: "frame" (full video frame) or "crop" (face close-up).
    Returns [(PIL.Image, gallery_caption)]."""
    rng = random.Random(seed)
    # collect candidate moments across characters
    cand = []  # (score, t, emo_prev, emo_now, char_name)
    n_swing = max(1, round(total * swings_share))
    for (rank, idxs), cname in zip(groups, names):
        for t, ep, en, sc in find_swing_moments(records, idxs, top_k=n_swing):
            cand.append((sc, t, ep, en, cname))
        for t, ep, en, sc in find_peak_moments(records, idxs, top_k=total - n_swing):
            cand.append((sc, t, ep, en, cname))
    cand.sort(key=lambda c: -c[0])

    # pick final moments first (score order, de-duplicated), then grab frames
    picks, used = [], []
    for sc, t, ep, en, cname in cand:
        if any(abs(t - u) < 3.0 and cname == n for u, n in used):
            continue
        picks.append((t, ep, en, cname))
        used.append((t, cname))
        if len(picks) == total:
            break

    grabber = None
    if style == "frame" and video_path:
        grabber = FrameGrabber(video_path)
        picks = sorted(picks, key=lambda p: p[0])  # ascending for sequential read

    memes = []
    for t, ep, en, cname in picks:
        caption, kind = caption_for(ep, en, rng)
        img = None
        if grabber is not None:
            img = grabber.frame_at(t)
        else:
            # face crop: nearest record of this character by time
            best, best_dt = None, 1e9
            for (rank, idxs), n2 in zip(groups, names):
                if n2 != cname:
                    continue
                for i in idxs:
                    dt = abs(records[i]["t"] - t)
                    if dt < best_dt:
                        best, best_dt = records[i], dt
            if best is not None:
                img = best["crop"]
        if img is None:
            continue
        memes.append((render_meme(img, caption),
                      f"{cname} @{t/60:.1f}min · {kind}帧 · "
                      f"{STUDIO[int(en.argmax())]} {en.max()*100:.0f}%「{caption}」"))
    if grabber is not None:
        grabber.close()
    return memes
