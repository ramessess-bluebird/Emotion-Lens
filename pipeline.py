#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""EmotionLens pipeline: video -> per-character emotion timelines.

Stages (all local, no network except one-time facenet weight download):
  1. BlazeFace (mediapipe tasks) detects faces every `sample_sec` seconds
  2. DDAMFN classifies 7 basic emotions (Studio order, see STUDIO)
  3. InceptionResnetV1 (VGGFace2) embeds each face for character clustering
  4. Greedy leader clustering groups faces into characters
  5. matplotlib renders timeline / profile charts

The emotion model reads *facial expression*, not inner feelings.
"""
import os
import time

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BLAZE_MODEL = os.path.join(HERE, "models", "blaze_face_short_range.tflite")
EMOTION_CKPT = os.path.join(HERE, "models", "face_expression_ddamfn_affectnet_ft.pth")

STUDIO = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
STUDIO_CN = ["愤怒", "厌恶", "恐惧", "高兴", "中性", "悲伤", "惊讶"]
PERM = [6, 5, 4, 1, 0, 2, 3]  # DDAMFN raw output order -> STUDIO order
NEG_IDX = [0, 1, 2, 5]        # angry + disgust + fear + sad
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# clustering hyper-parameters (cosine similarity on L2-normalized embeddings)
ASSIGN_SIM = 0.55   # join a cluster if similarity to its centroid exceeds this
MERGE_SIM = 0.50    # merge two clusters whose centroids are this similar
MIN_CLUSTER = 15    # clusters smaller than this are treated as bystanders
MOMENT_GAP = 3.0    # seconds; de-duplicate nearby "extreme moment" picks


# ---------------------------------------------------------------------------
# model loading
# ---------------------------------------------------------------------------

class Models:
    """Lazy singleton for the three networks."""

    _inst = None

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        from facenet_pytorch import InceptionResnetV1
        import sys
        sys.path.insert(0, HERE)
        from ddamfn.DDAM import DDAMNet

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        options = mp_vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=BLAZE_MODEL),
            running_mode=mp_vision.RunningMode.IMAGE,
            min_detection_confidence=0.45)
        self.detector = mp_vision.FaceDetector.create_from_options(options)
        self.mp = mp
        self.embedder = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)
        emo = DDAMNet(num_class=7, num_head=2, pretrained=False)
        emo.load_state_dict(
            torch.load(EMOTION_CKPT, map_location="cpu", weights_only=True)["model_state_dict"])
        self.emotion = emo.eval().to(self.device)

    @classmethod
    def get(cls):
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst


def _prep(crops, size, imagenet=True):
    """ crops (list of HxWx3 uint8 RGB) -> NCHW float tensor. """
    from PIL import Image
    arr = np.stack([np.asarray(Image.fromarray(c).resize((size, size), Image.BILINEAR),
                             dtype=np.float32) for c in crops])
    x = torch.from_numpy(arr).permute(0, 3, 1, 2) / 255.0
    if imagenet:
        x = (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
    else:
        x = x * 2 - 1  # facenet expects [-1, 1]
    return x


# ---------------------------------------------------------------------------
# stage 1: scan video
# ---------------------------------------------------------------------------

def analyze_video(video_path, sample_sec=0.5, min_face=32, pad=0.25,
                  progress_cb=None, preview_cb=None, preview_every=6):
    """Scan a video, return a list of face records.

    record: {t, box, det_prob, emo (7,), emb (512,), crop (RGB uint8 <=160px)}

    progress_cb(frac0to1, message)  — for progress bars
    preview_cb(annotated_rgb, t)    — called every `preview_every` sampled frames
    """
    m = Models.get()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = n_frames / fps if n_frames else 0
    step = max(1, int(round(fps * sample_sec)))

    records, pending = [], []
    frame_idx, sampled = 0, 0

    def detect(rgb):
        img = m.mp.Image(image_format=m.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = m.detector.detect(img)
        h, w = rgb.shape[:2]
        out = []
        for d in res.detections:
            b = d.bounding_box
            x1, y1 = max(0, int(b.origin_x)), max(0, int(b.origin_y))
            x2, y2 = min(w, int(b.origin_x + b.width)), min(h, int(b.origin_y + b.height))
            if x2 - x1 >= min_face and y2 - y1 >= min_face:
                out.append((x1, y1, x2, y2, float(d.categories[0].score)))
        return out

    def flush():
        if not pending:
            return
        crops = [p[3] for p in pending]
        with torch.inference_mode():
            logits, _, _ = m.emotion(_prep(crops, 112).to(m.device))
            probs = torch.softmax(logits[:, PERM], dim=1).cpu().numpy()
            embs = m.embedder(_prep(crops, 160, imagenet=False).to(m.device)).cpu().numpy()
        for (t, box, pr, crop), ep, eb in zip(pending, probs, embs):
            records.append({"t": t, "box": box, "det_prob": pr,
                            "emo": ep.astype(np.float32), "emb": eb.astype(np.float32),
                            "crop": crop})
        pending.clear()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            boxes = detect(rgb)
            for (x1, y1, x2, y2, pr) in boxes:
                bw, bh = x2 - x1, y2 - y1
                px, py = int(bw * pad), int(bh * pad)
                crop = rgb[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]
                if crop.size:
                    if max(crop.shape[:2]) > 160:  # bound memory
                        s = 160 / max(crop.shape[:2])
                        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)),
                                                 max(1, int(crop.shape[0] * s))))
                    pending.append((frame_idx / fps, (x1, y1, x2, y2), pr, crop))
            if len(pending) >= 64:
                flush()
            sampled += 1
            if preview_cb and sampled % preview_every == 0:
                t_now = frame_idx / fps
                n_before = len(records)
                flush()  # make this frame's emotions available for labels
                det_emo = [(r["box"], r["emo"]) for r in records[n_before:]
                           if abs(r["t"] - t_now) < 1e-6]
                preview_cb(annotate_preview(rgb, det_emo), t_now)
        frame_idx += 1
        if progress_cb and duration and frame_idx % (step * 4) == 0:
            progress_cb(min(frame_idx / n_frames, 1.0),
                        f"扫描 {frame_idx/fps:.0f}/{duration:.0f}s, 已检出 {len(records)+len(pending)} 张脸")
    flush()
    cap.release()
    if progress_cb:
        progress_cb(1.0, f"完成: {len(records)} 张脸")
    return records


# ---------------------------------------------------------------------------
# stage 2: character clustering
# ---------------------------------------------------------------------------

def cluster_embeddings(embs):
    """Greedy leader clustering + centroid merge. embs: L2-normalized rows."""
    centroids, labels = [], np.full(len(embs), -1, int)
    for i, e in enumerate(embs):
        if centroids:
            C = np.stack(centroids)
            C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
            sims = C @ e
            j = int(sims.argmax())
            if sims[j] > ASSIGN_SIM:
                labels[i] = j
                centroids[j] += e  # running sum; normalized on next use
                continue
        labels[i] = len(centroids)
        centroids.append(e.copy())
    C = np.stack([c / (np.linalg.norm(c) + 1e-9) for c in centroids])
    parent = list(range(len(C)))
    for a in range(len(C)):
        for b in range(a + 1, len(C)):
            if float(C[a] @ C[b]) > MERGE_SIM:
                parent[b] = a

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x

    remap = {i: root(i) for i in range(len(C))}
    uniq = {v: k for k, v in enumerate(sorted(set(remap.values())))}
    return np.array([uniq[remap[lb]] for lb in labels])


def group_characters(records, min_cluster=MIN_CLUSTER):
    """Cluster records; return groups = [(rank, [record indices])] by size."""
    if not records:
        return []
    embs = np.stack([r["emb"] for r in records])
    embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
    labels = cluster_embeddings(embs)
    clusters = {}
    for i, lb in enumerate(labels):
        clusters.setdefault(lb, []).append(i)
    big = sorted(((lb, idxs) for lb, idxs in clusters.items() if len(idxs) >= min_cluster),
                 key=lambda kv: -len(kv[1]))
    return [(rank, idxs) for rank, (lb, idxs) in enumerate(big)]


# ---------------------------------------------------------------------------
# stage 3: charts & galleries (all return matplotlib Figure / PIL Image)
# ---------------------------------------------------------------------------

COLORS = ["#d62728", "#7f7f7f", "#9467bd", "#2ca02c", "#1f77b4", "#8c564b", "#ff7f0e"]


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                                       "WenQuanYi Zen Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _smooth(y, k):
    if k <= 1 or len(y) < k:
        return y
    return np.convolve(y, np.ones(k) / k, mode="same")


def timeline_figure(records, groups, names, title="", bin_sec=5.0, smooth_k=3):
    """Per-character 7-emotion probability curves over time."""
    plt = _mpl()
    t_max = max(r["t"] for r in records)
    n_bins = int(t_max // bin_sec) + 1
    centers = (np.arange(n_bins) + 0.5) * bin_sec / 60
    fig, axes = plt.subplots(len(groups), 1, figsize=(14, 3.2 * len(groups)), sharex=True)
    if len(groups) == 1:
        axes = [axes]
    for ax, (rank, idxs), cname in zip(axes, groups, names):
        ts = np.array([records[i]["t"] for i in idxs])
        E = np.stack([records[i]["emo"] for i in idxs])
        for c in range(7):
            y = np.full(n_bins, np.nan)
            for b in range(n_bins):
                m = (ts >= b * bin_sec) & (ts < (b + 1) * bin_sec)
                if m.sum() >= 1:
                    y[b] = E[m, c].mean()
            mask = ~np.isnan(y)
            y_s = _smooth(np.interp(np.arange(n_bins), np.where(mask)[0], y[mask]), smooth_k)
            ax.plot(centers, y_s, color=COLORS[c],
                    label=f"{STUDIO[c]} {STUDIO_CN[c]}",
                    lw=2 if c in (3, 4) else 1.2,
                    alpha=1.0 if c in (0, 3, 5) else 0.55)
        ax.set_title(f"{cname}  (n={len(idxs)})", fontsize=12)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(ncol=7, fontsize=8, loc="upper center")
    axes[-1].set_xlabel("time (min)")
    if title:
        fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    return fig


def profile_figure(records, groups, names):
    """Per-character mean emotion profile, grouped bar chart."""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.arange(7)
    width = 0.8 / max(len(groups), 1)
    for k, ((rank, idxs), cname) in enumerate(zip(groups, names)):
        E = np.stack([records[i]["emo"] for i in idxs])
        mean = E.mean(0)
        ax.bar(x + k * width, mean, width, label=f"{cname} (n={len(idxs)})")
    ax.set_xticks(x + width * (len(groups) - 1) / 2)
    ax.set_xticklabels([f"{a}\n{b}" for a, b in zip(STUDIO, STUDIO_CN)], fontsize=10)
    ax.set_ylabel("mean probability")
    ax.set_ylim(0, None)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def character_stats(records, groups, names):
    """Rows of per-character summary numbers (for a dataframe/table)."""
    rows = []
    for (rank, idxs), cname in zip(groups, names):
        E = np.stack([records[i]["emo"] for i in idxs])
        ts = [records[i]["t"] for i in idxs]
        mean = E.mean(0)
        rows.append({
            "角色": cname,
            "样本数": len(idxs),
            "出镜区间": f"{min(ts)/60:.1f}–{max(ts)/60:.1f} min",
            "主导情绪": f"{STUDIO_CN[int(mean.argmax())]} {mean.max()*100:.0f}%",
            "负面占比": f"{E[:, NEG_IDX].sum(1).mean()*100:.0f}%",
            **{STUDIO_CN[i]: f"{mean[i]*100:.0f}%" for i in range(7)},
        })
    return rows


def _sheet(crops, cols=4, cell=160, labels=None):
    """RGB contact sheet as numpy array."""
    n = len(crops)
    rows = (n + cols - 1) // cols
    img = np.full((rows * (cell + 22), cols * cell, 3), 245, np.uint8)
    for i, c in enumerate(crops):
        h, w = c.shape[:2]
        s = cell / max(h, w)
        c = cv2.resize(c, (int(w * s), int(h * s)))
        r, col = divmod(i, cols)
        y, x = r * (cell + 22), col * cell
        img[y:y + c.shape[0], x:x + c.shape[1]] = c
        if labels:
            cv2.putText(img, labels[i], (x + 2, y + cell + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    return img


def character_album(records, idxs, top_k=8):
    """Most-confident faces of a character, spread over time."""
    members = [records[i] for i in idxs]
    ex = []
    for r in sorted(members, key=lambda r: -r["det_prob"]):
        if all(abs(r["t"] - e["t"]) > MOMENT_GAP for e in ex):
            ex.append(r)
        if len(ex) == top_k:
            break
    crops = [r["crop"] for r in ex]
    labels = [f"{r['t']/60:.1f}m" for r in ex]
    return _sheet(crops, cols=4, labels=labels)


def emotion_peaks(records, idxs):
    """One peak face per emotion for a character (7 crops)."""
    members = [records[i] for i in idxs]
    crops, labels = [], []
    for ei in range(7):
        best = max(members, key=lambda r: r["emo"][ei])
        crops.append(best["crop"])
        labels.append(f"{STUDIO[ei]} {best['emo'][ei]*100:.0f}% @{best['t']/60:.1f}m")
    return _sheet(crops, cols=4, labels=labels)


def annotate_preview(rgb, detections_with_emo):
    """Draw boxes + top-emotion labels on an RGB frame (for live preview)."""
    ann = rgb.copy()
    for (x1, y1, x2, y2), emo in detections_with_emo:
        cv2.rectangle(ann, (x1, y1), (x2, y2), (46, 204, 64), 2)
        if emo is not None:
            top = int(emo.argmax())
            txt = f"{STUDIO[top]} {emo[top]*100:.0f}%"
            cv2.putText(ann, txt, (x1, max(14, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (46, 204, 64), 2)
    return ann
