#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""EmotionLens — upload a short video, watch faces get analyzed live,
get per-character emotion timeline charts.

Run:  python app.py   then open http://127.0.0.1:7860
"""
import os
import queue
import tempfile
import threading
import zipfile

import cv2
import gradio as gr
import numpy as np

import meme
import pipeline

STUDIO_CN = pipeline.STUDIO_CN

DESC = """# 🎬 EmotionLens 视频表情分析仪

上传一段**几分钟以内、有清晰人脸**的视频（电影片段、vlog、会议录像、自拍都可以），
工具会逐帧检测人脸、识别 7 类基本情绪（愤怒/厌恶/恐惧/高兴/中性/悲伤/惊讶）、
按人脸自动区分角色，最后生成每个角色的**情绪时间线**和**情绪画像**。

> ⚠️ 边界说明：模型读取的是**面部表情**而非内心感受；侧脸、遮挡、过小的脸会降低检出率。
> 它不能测谎，也不能读心——请把它当作一面"表情放大镜"。
"""

def _video_path(v):
    if v is None:
        return None
    if isinstance(v, str):
        return v
    return getattr(v, "name", None) or getattr(v, "path", None)


def _fig_to_png(fig, tmpdir, name):
    p = os.path.join(tmpdir, name)
    fig.savefig(p, dpi=140)
    return p


def _render(records, groups, names, tmpdir, title):
    """All result artefacts for the current groups+names."""
    fig_t = pipeline.timeline_figure(records, groups, names, title=title)
    fig_p = pipeline.profile_figure(records, groups, names)
    t_png = _fig_to_png(fig_t, tmpdir, "timeline.png")
    p_png = _fig_to_png(fig_p, tmpdir, "profile.png")
    albums, caps = [], []
    for (rank, idxs), cname in zip(groups, names):
        albums.append((pipeline.character_album(records, idxs), f"{cname} 相册 (n={len(idxs)})"))
        albums.append((pipeline.emotion_peaks(records, idxs), f"{cname} 七类情绪峰值帧"))
    stats = pipeline.character_stats(records, groups, names)
    headers = list(stats[0].keys()) if stats else []
    table = [[row[h] for h in headers] for row in stats]
    table = {"headers": headers, "data": table}
    choices = [f"{i}: {n}" for i, n in enumerate(names)]
    return t_png, p_png, albums, table, gr.update(choices=choices, value=[])


def run_analysis(video, sample_sec, min_face):
    SKIP = (gr.update(), gr.update(), gr.update())  # state / merge_cbs / names_box
    path = _video_path(video)
    if not path:
        yield ("请先上传视频", None, None, None, None, None) + SKIP
        return
    q = queue.Queue()
    tmpdir = tempfile.mkdtemp(prefix="emotionlens_")

    def worker():
        try:
            recs = pipeline.analyze_video(
                path, sample_sec=sample_sec, min_face=int(min_face),
                progress_cb=lambda f, m: q.put(("prog", f, m)),
                preview_cb=lambda img, t: q.put(("prev", img, t)))
            q.put(("done", recs))
        except Exception as e:  # noqa: BLE001 - surface any failure to the UI
            q.put(("err", f"{type(e).__name__}: {e}"))

    threading.Thread(target=worker, daemon=True).start()
    status, preview = "模型加载中…", None
    records = None
    while True:
        kind, *payload = q.get()
        if kind == "prog":
            status = payload[1]
            yield (status, preview, None, None, None, None) + SKIP
        elif kind == "prev":
            img, t = payload
            preview = img
            yield (f"{status}  |  当前 {t/60:.1f} min", preview, None, None, None, None) + SKIP
        elif kind == "err":
            yield (f"❌ 处理失败: {payload[0]}", preview, None, None, None, None) + SKIP
            return
        elif kind == "done":
            records = payload[0]
            break

    if not records:
        yield ("❌ 没有检测到任何人脸。试试调低最小人脸尺寸，或换一段人脸更清晰的视频。",
               preview, None, None, None, None) + SKIP
        return

    groups = pipeline.group_characters(records)
    if not groups:
        yield (f"⚠️ 共检出 {len(records)} 张脸，但没有任何角色出现超过 {pipeline.MIN_CLUSTER} 次，"
               "无法聚类。视频可能太短或人脸角度变化太大。",
               preview, None, None, None, None) + SKIP
        return

    names = [f"角色{rank+1}" for rank, _ in groups]
    t_png, p_png, albums, table, merge_upd = _render(records, groups, names, tmpdir,
                                                     os.path.basename(path))
    state = {"records": records, "groups": groups, "names": names,
             "tmpdir": tmpdir, "title": os.path.basename(path),
             "video": path, "memes": []}
    yield (f"✅ 完成：{len(records)} 张脸，{len(groups)} 位角色。可在下方改名或合并角色。",
           preview, t_png, p_png, albums, table) + \
          (state, merge_upd, gr.update(value=",".join(names)))


def apply_names(state, names_csv):
    if not state:
        return ("请先完成一次分析",) + (None, None, None, None) + (gr.update(),)
    names = [n.strip() for n in names_csv.split(",") if n.strip()]
    n = len(state["groups"])
    names = (names + state["names"][len(names):])[:n] or state["names"]
    state["names"] = names
    t_png, p_png, albums, table, merge_upd = _render(state["records"], state["groups"],
                                                     names, state["tmpdir"], state["title"])
    return (f"已应用命名: {' / '.join(names)}", t_png, p_png, albums, table, merge_upd)


def merge_selected(state, selected):
    noop = (gr.update(), gr.update())
    if not state or not selected:
        return ("请先分析并勾选要合并的角色",) + (None, None, None, None) + noop
    ranks = sorted(int(s.split(":")[0]) for s in selected)
    if len(ranks) < 2:
        return ("至少勾选两个角色才能合并",) + (None, None, None, None) + noop
    groups, names = state["groups"], state["names"]
    merged = [i for r in ranks for i in groups[r][1]]
    keep = [(idxs, names[r]) for r, (_, idxs) in enumerate(groups) if r not in ranks]
    new_groups = [(0, merged)] + [(k + 1, idxs) for k, (idxs, _) in enumerate(keep)]
    new_names = [names[ranks[0]]] + [nm for _, nm in keep]
    state["groups"], state["names"] = new_groups, new_names
    t_png, p_png, albums, table, merge_upd = _render(state["records"], new_groups,
                                                     new_names, state["tmpdir"], state["title"])
    return (f"已把 {len(ranks)} 个簇合并为「{new_names[0]}」",
            t_png, p_png, albums, table, merge_upd, gr.update(value=",".join(new_names)))


def make_memes(state, style, count):
    if not state:
        return "请先完成一次分析", gr.update()
    style_key = "frame" if "全帧" in style else "crop"
    try:
        memes = meme.generate_memes(state["records"], state["groups"], state["names"],
                                    state.get("video"), total=int(count), style=style_key)
    except Exception as e:  # noqa: BLE001
        return f"❌ 表情包生成失败: {type(e).__name__}: {e}", gr.update()
    if not memes:
        return "⚠️ 没挑出合适的帧（视频太短或情绪太平稳）", gr.update()
    state["memes"] = memes
    return f"✅ 生成 {len(memes)} 张表情包（可随报告一起导出）", \
           gr.update(value=[(img, cap) for img, cap in memes])


def export_report(state):
    if not state:
        return None
    out = os.path.join(state["tmpdir"], "emotionlens_report.zip")
    records, groups, names = state["records"], state["groups"], state["names"]
    fig_t = pipeline.timeline_figure(records, groups, names, title=state["title"])
    fig_p = pipeline.profile_figure(records, groups, names)
    fig_t.savefig(os.path.join(state["tmpdir"], "timeline.png"), dpi=150)
    fig_p.savefig(os.path.join(state["tmpdir"], "profile.png"), dpi=150)
    # per-sample CSV
    import csv
    with open(os.path.join(state["tmpdir"], "samples.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["character", "t_sec", "det_prob"] + pipeline.STUDIO)
        for (rank, idxs), cname in zip(groups, names):
            for i in idxs:
                r = records[i]
                w.writerow([cname, f"{r['t']:.1f}", f"{r['det_prob']:.2f}"]
                           + [f"{p:.3f}" for p in r["emo"]])
    meme_files = []
    for k, (img, cap) in enumerate(state.get("memes") or []):
        fn = f"meme_{k+1:02d}.png"
        img.save(os.path.join(state["tmpdir"], fn))
        meme_files.append(fn)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in ("timeline.png", "profile.png", "samples.csv", *meme_files):
            z.write(os.path.join(state["tmpdir"], fn), fn)
    return out


with gr.Blocks(title="EmotionLens 视频表情分析仪") as demo:
    gr.Markdown(DESC)
    with gr.Row():
        with gr.Column(scale=1):
            video_in = gr.Video(label="上传视频（建议 ≤ 5 分钟）", sources=["upload"])
            with gr.Accordion("高级设置", open=False):
                sample_sec = gr.Slider(0.25, 2.0, value=0.5, step=0.25,
                                       label="抽帧间隔（秒）——越小越精细越慢")
                min_face = gr.Slider(16, 96, value=32, step=8,
                                     label="最小人脸尺寸（像素）——侧脸多/脸小可下调")
            run_btn = gr.Button("🔍 开始分析", variant="primary")
        with gr.Column(scale=2):
            status_md = gr.Markdown("等待上传…")
            preview_img = gr.Image(label="分析过程直播（人脸框 + 当前情绪）", type="numpy")

    gr.Markdown("---\n## 📊 分析结果")
    timeline_img = gr.Image(label="角色情绪时间线", type="filepath")
    profile_img = gr.Image(label="角色情绪画像（均值）", type="filepath")
    stats_df = gr.Dataframe(label="角色统计", interactive=False)
    gallery = gr.Gallery(label="角色相册与七类情绪峰值帧", columns=2, height="auto")

    gr.Markdown("---\n## 🏷️ 角色整理（可选）")
    with gr.Row():
        names_box = gr.Textbox(label="角色命名（逗号分隔，按角色顺序）",
                               placeholder="MrPink, MrWhite, Blonde")
        rename_btn = gr.Button("应用命名")
    with gr.Row():
        merge_cbs = gr.CheckboxGroup(label="勾选要合并的角色（同一人被拆成多簇时使用）", choices=[])
        merge_btn = gr.Button("合并所选角色")
    gr.Markdown("---\n## 😂 表情包生成器")
    gr.Markdown("自动找出**情绪波动最大**和**单情绪最极端**的帧，配上诙谐文案。"
                "可在 `meme_templates.txt` 里自定义文案模板。")
    with gr.Row():
        meme_style = gr.Radio(["全帧画面（构图完整）", "人脸特写（经典 reaction）"],
                              value="全帧画面（构图完整）", label="表情包样式")
        meme_count = gr.Slider(2, 12, value=6, step=1, label="生成数量")
        meme_btn = gr.Button("😂 生成表情包", variant="primary")
    meme_gallery = gr.Gallery(label="表情包（右键另存或随报告导出）", columns=3, height="auto")

    export_btn = gr.Button("⬇️ 导出报告（图表 + CSV + 表情包）")
    export_file = gr.File(label="报告下载", interactive=False)

    state = gr.State(None)

    run_btn.click(run_analysis, [video_in, sample_sec, min_face],
                  [status_md, preview_img, timeline_img, profile_img, gallery, stats_df,
                   state, merge_cbs, names_box])
    rename_btn.click(apply_names, [state, names_box],
                     [status_md, timeline_img, profile_img, gallery, stats_df, merge_cbs])
    merge_btn.click(merge_selected, [state, merge_cbs],
                    [status_md, timeline_img, profile_img, gallery, stats_df, merge_cbs, names_box])
    meme_btn.click(make_memes, [state, meme_style, meme_count], [status_md, meme_gallery])
    export_btn.click(export_report, [state], [export_file])

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=7860)
