# 🎬 EmotionLens 视频表情分析仪

上传一段几分钟的短视频，实时观看人脸被逐帧检测与情绪识别的过程，
自动区分不同角色，生成每个角色的 **7 类情绪时间线**、**情绪画像** 和 **名场面峰值帧**。

> Upload a short video, watch faces get detected and emotion-classified live,
> and get per-character emotion timelines, profiles and peak-moment galleries.

![角色情绪时间线](docs/demo_white_pink.png)

*示例：昆汀《落水狗》28 分钟冲突戏——粉先生（上）愤怒情绪全程主导；
白先生（下）前段悲伤（照料中弹的同伴）、结尾愤怒飙升（得知真相），曲线与剧情同步。*

## ✨ 功能

- **视频上传**：电影片段、vlog、会议录像、课堂录像、自拍——任何有清晰人脸的视频
- **过程直播**：分析时逐帧显示人脸框 + 当前情绪标签，进度实时可见
- **自动分角色**：人脸嵌入聚类，无需人工标注即可区分不同人物
- **情绪时间线**：每个角色 7 类基本情绪（愤怒/厌恶/恐惧/高兴/中性/悲伤/惊讶）随时间变化的曲线
- **情绪画像与统计**：各角色情绪均值、主导情绪、负面情绪占比
- **名场面挖掘**：每个角色每类情绪的"峰值帧"自动截图
- **角色整理**：网页上直接改名、把被拆散的同一角色合并
- **😂 表情包生成器**：自动找出情绪波动最大/最极端的帧，配上诙谐文案（模板可自定义）
- **报告导出**：一键下载图表 + 逐样本 CSV + 表情包

| 全帧样式 | 人脸特写样式 |
|---|---|
| ![全帧表情包](docs/meme_demo_frame.png) | ![特写表情包](docs/meme_demo_crop.png) |

*表情包示例：《落水狗》割耳戏，左图为峰值帧（愤怒 80%）。文案来自内置模板库，
可在 `meme_templates.txt` 中添加你自己的梗。*

![时间线与画像](docs/timeline.png)
![情绪画像](docs/profile.png)

*示例：《落水狗》割耳戏——施暴者（Blonde，合并两簇 n=39）情绪钝化（中性+高兴占比显著），
受害者（警察 n=17）悲伤常驻（负面占比 87%）。*

## 🚀 快速开始

```bash
# Python 3.10+，建议虚拟环境
pip install -r requirements.txt
python app.py
# 浏览器打开 http://127.0.0.1:7860
```

首次运行会自动下载 VGGFace2 人脸识别权重（约 100 MB，仅需一次）。
表情模型与人脸检测模型已随仓库提供（`models/`）。

**建议**：视频 ≤ 5 分钟；正脸、光照正常、人脸 ≥ 32px 效果最佳。
CPU 可跑（2 分钟视频约 1 分钟），有 GPU 更快。

## 🧠 工作原理

```
视频 ──抽帧(默认0.5s)──> BlazeFace 人脸检测 (MediaPipe)
                          │
                          ├─> DDAMFN 表情分类 (7类, 112×112)
                          ├─> InceptionResnetV1 人脸嵌入 (VGGFace2, 160×160)
                          │
                          └─> 贪心 leader 聚类 (余弦相似度) ──> 角色分组
                                                                │
                              matplotlib ──> 时间线 / 画像 / 峰值帧相册
```

| 模块 | 模型 | 来源 |
|---|---|---|
| 人脸检测 | BlazeFace (short range) | Google MediaPipe (Apache-2.0) |
| 表情分类 | DDAMFN++，在 FER2013 / RAF-DB / AffectNet 上微调 | 架构参考 [DDAMFN](https://github.com/simaidong/DDAMFN)，请遵循其原始许可 |
| 身份嵌入 | InceptionResnetV1 (VGGFace2) | [facenet-pytorch](https://github.com/timesler/facenet-pytorch) (MIT) |

## ⚠️ 边界与伦理（请务必阅读）

- 模型读取的是**面部表情**，不是内心感受。它**不能测谎、不能读心**。
- 情绪标签是 7 类离散概率，真实情绪是连续且混合的；小样本（n<50）的占比数字仅供参考。
- 侧脸、遮挡、浓妆、戏剧性打光、动画/CG 人脸都会降低准确率——训练数据以真人正脸为主。
- 同一个人可能因角度/光照被拆成多个簇（界面提供手动合并），不同人长相相似时也可能被并为一簇。
- 请仅分析**自己拍摄或有权使用**的视频；分析他人影像前请征得同意。电影片段演示仅供课堂/学术研究。

## 📁 项目结构

```
emotion-lens/
├── app.py               # Gradio 网页界面
├── pipeline.py          # 核心管线：检测→识别→聚类→图表
├── meme.py              # 表情包生成：波动/峰值帧检测 + 文案模板 + 渲染
├── meme_templates.txt   # 自定义表情包文案（可选，格式见文件内注释）
├── smoke_test.py        # 无界面冒烟测试: python smoke_test.py <video>
├── ddamfn/              # DDAMFN++ 网络定义
├── models/              # BlazeFace + 微调表情权重
├── docs/                # README 演示图
└── requirements.txt
```

## 🙏 致谢

上海科技大学 SI100B《信息科学技术导论》课程项目。
表情数据集：FER2013、RAF-DB、AffectNet（仅学术研究用途）。
AI 辅助声明：代码实现由 AI 助手（Kimi）协作完成，项目设计、验证与结果解读由作者完成。

---

## English Summary

**EmotionLens** is a local, open-source video emotion analyzer. Upload any short
video with visible faces; it detects faces (BlazeFace/MediaPipe), classifies 7
basic emotions (fine-tuned DDAMFN++), clusters faces into characters
(InceptionResnetV1 embeddings + greedy leader clustering), and renders
per-character emotion timelines, profiles, and peak-moment galleries — with a
live preview of the analysis process in a Gradio web UI.

**It reads facial expressions, not minds. It cannot detect lies.** Side faces,
occlusion, tiny faces and stylized lighting degrade accuracy. Only analyze
videos you have the right to use, with consent from the people recorded.

```bash
pip install -r requirements.txt && python app.py   # http://127.0.0.1:7860
```

Course project for SI100B @ ShanghaiTech University. MIT License (code only;
bundled models and datasets retain their original licenses).
