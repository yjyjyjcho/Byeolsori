#!/usr/bin/env python3
"""CLIP(ONNX) 텍스트/이미지 임베딩 유틸 — 별소리 비전 실험 공용 모듈."""
import json, pathlib
import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer

HERE = pathlib.Path(__file__).resolve().parent
MODELS = HERE / "models"

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def make_session(path, threads=2):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


class Clip:
    def __init__(self, vision="vision_model_quantized.onnx", text="text_model_quantized.onnx",
                 tokenizer="tokenizer.json", threads=2):
        self.vs = make_session(MODELS / vision, threads)
        self.ts = make_session(MODELS / text, threads)
        self.tok = Tokenizer.from_file(str(MODELS / tokenizer))

    # ---------- image ----------
    @staticmethod
    def preprocess(im: Image.Image, size=224):
        im = im.convert("RGB")
        w, h = im.size
        s = size / min(w, h)
        im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
        w, h = im.size
        left, top = (w - size) // 2, (h - size) // 2
        im = im.crop((left, top, left + size, top + size))
        a = np.asarray(im, dtype=np.float32) / 255.0
        a = (a - MEAN) / STD
        return a.transpose(2, 0, 1)[None].astype(np.float32)

    def image_embeds(self, imgs):
        x = np.concatenate([self.preprocess(i) for i in imgs], 0)
        out = self.vs.run(None, {"pixel_values": x})[0]
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    # ---------- text ----------
    def _ids(self, text):
        e = self.tok.encode(text)
        seq = ([e.ids[0]] + e.ids[1:-1][:75] + [e.ids[-1]])
        return np.array([seq], dtype=np.int64)

    def text_embeds(self, texts):
        rows = []
        for t in texts:
            out = self.ts.run(None, {"input_ids": self._ids(t)})[0]
            rows.append(out[0])
        a = np.stack(rows)
        return a / np.linalg.norm(a, axis=1, keepdims=True)

    def class_embeds(self, prompt_sets):
        """{class: [prompts]} -> (classes, normalized mean embedding per class)"""
        classes, embs = [], []
        for c, ps in prompt_sets.items():
            e = self.text_embeds(ps)
            e = e / np.linalg.norm(e, axis=1, keepdims=True)
            m = e.mean(0)
            classes.append(c)
            embs.append(m / np.linalg.norm(m))
        return classes, np.stack(embs)


PROMPTS = {
    "Nebula": [
        "a photo of a glowing nebula in deep space",
        "a telescope image of a colorful nebula cloud",
        "an emission nebula made of gas and dust",
        "a star forming region with pink and blue gas clouds",
    ],
    "Spiral Galaxy": [
        "a photo of a spiral galaxy with curving arms",
        "a telescope image of a spiral galaxy seen face on",
        "an edge-on spiral galaxy with a bright core",
        "a galaxy with a bright center and spiral arms full of stars",
    ],
    "Elliptical Galaxy": [
        "a photo of a smooth elliptical galaxy",
        "a fuzzy ellipsoid blob of stars, an elliptical galaxy",
        "a featureless glow of an elliptical galaxy",
    ],
    "Star Cluster": [
        "a photo of a dense star cluster",
        "a globular cluster made of thousands of stars",
        "an open star cluster with bright blue stars",
        "a huge ball of stars, a globular star cluster",
    ],
    "Night Sky & Horizon": [
        "a night sky photo with a mountain horizon and light pollution",
        "a dark empty star field with no object in it",
        "a night landscape photograph of the sky above the ground",
        "a plain black image with a few stars and noise",
    ],
}

SHORT = {"Nebula": "성운", "Spiral Galaxy": "나선은하", "Elliptical Galaxy": "타원은하",
         "Star Cluster": "성단", "Night Sky & Horizon": "밤하늘·광해"}

# 테스트 이미지에 등장하는 고유 천체 이름은 일절 쓰지 않는다(프롬프트 누설 방지).
PROMPTS_V2 = {
    "Nebula": [
        "a telescope photograph of glowing gas clouds in space",
        "a colorful cloud of interstellar gas and dust lit by nearby stars",
        "wispy filaments of a nebula, red and blue gas",
        "a star forming region with dense clouds of hydrogen gas",
    ],
    "Spiral Galaxy": [
        "a photograph of a galaxy with spiral arms around a bright nucleus",
        "a tilted disk galaxy with dust lanes and spiral structure",
        "a galaxy seen face on, arms of young blue stars",
    ],
    "Elliptical Galaxy": [
        "a photograph of a smooth oval galaxy with no spiral arms",
        "a fuzzy featureless ellipsoid glow of light in space, an elliptical galaxy",
        "a faint diffuse oval smudge, a dwarf elliptical galaxy",
    ],
    "Star Cluster": [
        "a photograph of thousands of stars packed tightly together",
        "a dense swarm of point-like stars, a globular star cluster",
        "an open cluster of bright blue stars in a telescope image",
    ],
    "Night Sky & Horizon": [
        "a night sky photograph taken with a phone, stars above a dark landscape",
        "a night landscape with a glow of city light pollution on the horizon",
        "an empty black sky with camera noise and scattered faint stars",
        "a plain dark star field with nothing in it",
    ],
}


def multi_views(im, n=5, scale=0.62):
    """중심 + 네 모서리에서 본 크롭(확장 천체의 배경 비중을 줄이는 다중 뷰)."""
    w, h = im.size
    cw, ch = int(w * scale), int(h * scale)
    offs = [((w - cw) // 2, (h - ch) // 2), (0, 0), (w - cw, 0), (0, h - ch), (w - cw, h - ch)]
    return [im.crop((x, y, x + cw, y + ch)) for x, y in offs[:n]]
