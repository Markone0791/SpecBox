# -*- coding: utf-8 -*-
"""
SpecBox —— 频谱图矩形框标注工具（YOLO bbox）

依赖：Python 3.8+ / tkinter（标准库自带）/ Pillow / numpy
可选：ultralytics（启用 SAM 点选，CPU 可用 SAM2.1-tiny）

用法：
    python specbox.py                 启动图形界面
    python specbox.py --selftest      无界面自检（开发用）
    python specbox.py --demo <dir>    生成一组演示频谱图

标注数据保存在 <图片目录>/_specbox/ 下：
    _specbox/classes.json     类别表（顺序即 YOLO 类别 id）
    _specbox/labels/<x>.json  每张图的框
导出 YOLO 时另写 labels/*.txt + classes.txt + data.yaml
"""

import os
import sys
import json
import math
import time
import queue
import re
import random
import shutil
import threading
import argparse
import traceback
import tempfile
from contextlib import contextmanager

try:
    import numpy as np
    from PIL import Image, ImageTk, ImageDraw
except ImportError as _e:
    sys.stderr.write("[SpecBox] missing dependency: %s\n" % _e)
    sys.stderr.write("[SpecBox] run install.bat first\n")
    sys.exit(1)

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox, colorchooser
except ImportError:
    sys.stderr.write("[SpecBox] tkinter is missing.\n")
    sys.stderr.write("[SpecBox] your Python was installed without tcl/tk.\n")
    sys.stderr.write("[SpecBox] re-run the installer and enable 'tcl/tk and IDLE'.\n")
    sys.exit(1)

APP = "SpecBox"
VERSION = "3.9.1"

# OpenCV 可选：装了就用它做洪水填充（快 100 倍），没装退回 PIL
try:
    import cv2
except Exception:
    cv2 = None

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
WORK_DIR = "_specbox"
DEFAULT_CLASSES = []          # 不预设任何类别，由用户自己建
PALETTE = [
    "#ff4d4f", "#1890ff", "#52c41a", "#faad14", "#722ed1",
    "#13c2c2", "#eb2f96", "#fa8c16", "#a0d911", "#2f54eb",
]


# --------------------------------------------------------------------------
# 纯逻辑部分（不依赖 GUI，可被 --selftest 直接测试）
# --------------------------------------------------------------------------

@contextmanager
def atomic_json(path):
    """同目录写入临时文件，写入完成后再替换旧文件。"""
    tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                      dir=os.path.dirname(os.path.abspath(path)))
    try:
        with tmp as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp.name, path)
    finally:
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)


def list_images(folder):
    """
    递归收集图片，按路径排序。

    会跳过任何名为 _specbox 的目录 —— 那里面放的是工作文件（标注 json、
    训练集副本 train_data），把它们的图片也算进来会导致同一张图出现两次，
    批量导出时表现为"重名"。
    """
    out = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs
                   if d.lower() != WORK_DIR.lower() and not d.startswith(".")]
        for f in files:
            if f.lower().endswith(IMG_EXTS):
                out.append(os.path.join(root, f))
    out.sort()
    return out


def work_paths(root, image_path):
    """给定根目录和一张图，返回该图 json 的路径（保留子目录结构，避免重名）。"""
    root = os.path.abspath(root)
    rel = os.path.relpath(os.path.abspath(image_path), root)
    stem = os.path.splitext(rel)[0]
    return os.path.join(root, WORK_DIR, "labels", stem + ".json")


def _flood_mask(gray, x, y, tol):
    """从 (x,y) 出发按灰度差做连通域填充，返回布尔掩码；失败返回 None。"""
    h, w = gray.shape[:2]
    if cv2 is not None:
        # OpenCV 走 C 实现：同一张 1M 像素的图，比纯 Python 的 floodfill 快两个数量级
        mask = np.zeros((h + 2, w + 2), np.uint8)
        flags = 4 | cv2.FLOODFILL_MASK_ONLY | (1 << 8) | cv2.FLOODFILL_FIXED_RANGE
        try:
            cv2.floodFill(gray, mask, (int(x), int(y)), 0, int(tol), int(tol), flags)
        except Exception:
            return None
        return mask[1:-1, 1:-1].astype(bool)

    img = Image.fromarray(gray)
    # 转成 32 位整型并整体偏移，这样哨兵值 -1 绝不会与真实像素撞车
    # （原来在 8 位图上找"没出现过的灰度值"，当图里 0~255 全有时会直接失败）
    try:
        img = Image.fromarray(np.asarray(img, dtype=np.int32) + 1000, mode="I")
    except Exception:
        return None
    try:
        ImageDraw.floodfill(img, (int(x), int(y)), -1, thresh=int(tol))
    except Exception:
        return None
    return np.asarray(img) == -1


def wand_bbox_multi(gray, pos, neg, tol=25, max_ratio=0.65):
    """
    多点的魔术棒：pos 里的点做并集（加选），neg 里的点从结果里抠掉（减选）。

    返回 (bbox, 实际用的容差, 连通域占比)。
    三档容差回退 + 面积兜底，逻辑和单点版一致。
    """
    h, w = gray.shape[:2]
    pos = [(int(p[0]), int(p[1])) for p in pos if 0 <= int(p[0]) < w and 0 <= int(p[1]) < h]
    neg = [(int(p[0]), int(p[1])) for p in neg if 0 <= int(p[0]) < w and 0 <= int(p[1]) < h]
    if not pos:
        return None, int(tol), 0.0

    total = float(w * h)
    seed = int(gray[pos[0][1], pos[0][0]])
    ratio = 0.0
    tried = []

    for t in (int(tol), int(tol) // 2, max(2, int(tol) // 4)):
        if t in tried:
            continue
        tried.append(t)
        # 预检：容差带覆盖全图 85% 以上，填充必然糊满，直接跳过
        if not neg:
            band = int(np.count_nonzero((gray >= seed - t) & (gray <= seed + t)))
            if band > 0.85 * total:
                ratio = band / total
                continue

        comp = np.zeros((h, w), dtype=bool)
        for (x, y) in pos:
            m = _flood_mask(gray, x, y, t)
            if m is not None:
                comp |= m
        for (x, y) in neg:
            m = _flood_mask(gray, x, y, t)
            if m is not None:
                comp &= ~m

        n = int(comp.sum())
        if n == 0:
            continue
        ratio = n / total
        if ratio <= max_ratio:
            ys, xs = np.nonzero(comp)
            return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), t, ratio

    return None, tried[-1] if tried else int(tol), ratio


def wand_bbox(img, xy, tol=25, max_ratio=0.65):
    """
    单点魔术棒（保持旧接口）：img 可以是 PIL 图像或 uint8 灰度数组。
    返回 (bbox, 实际用的容差, 连通域占比)。
    """
    if isinstance(img, Image.Image):
        gray = np.array(img.convert("L"))
    else:
        gray = np.asarray(img, dtype=np.uint8)
    return wand_bbox_multi(gray, [xy], [], tol, max_ratio)


def sam_bbox(model, img_rgb, points, labels):
    """SAM 点选 -> mask -> 外接框。model 为 ultralytics SAM 实例。"""
    arr = np.asarray(img_rgb)
    try:
        res = model(arr, points=[points], labels=labels, verbose=False)[0]
    except Exception:
        # 不同版本的 ultralytics 对 labels 形状要求略有差异
        res = model(arr, points=[points], labels=[labels], verbose=False)[0]
    if res.masks is None or len(res.masks.data) == 0:
        return None
    m = res.masks.data[0].cpu().numpy()
    m = (m > 0.5).astype(np.uint8)
    if m.shape != arr.shape[:2]:
        m = np.asarray(Image.fromarray(m * 255).resize(
            (arr.shape[1], arr.shape[0]), Image.Resampling.NEAREST)) > 127
    ys, xs = np.nonzero(m)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def clamp_box(box, w, h):
    x1, y1, x2, y2 = box
    x1 = max(0.0, min(float(w), float(x1)))
    x2 = max(0.0, min(float(w), float(x2)))
    y1 = max(0.0, min(float(h), float(y1)))
    y2 = max(0.0, min(float(h), float(y2)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return [x1, y1, x2, y2]


def parse_isat_json(path):
    """解析 ISAT 的 json：返回 (图片文件名, [(类别名, [x1,y1,x2,y2]), ...])。"""
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    info = d.get("info") or {}
    name = info.get("name") or ""
    out = []
    for o in d.get("objects") or []:
        cat = o.get("category") or o.get("label") or ""
        seg = o.get("segmentation") or []
        pts = []
        if seg and isinstance(seg[0], (int, float)):
            for i in range(0, len(seg) - 1, 2):
                pts.append((float(seg[i]), float(seg[i + 1])))
        else:
            for p in seg:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    pts.append((float(p[0]), float(p[1])))
        if not pts:
            bb = o.get("bbox")
            if bb and len(bb) >= 4:
                x, y, bw, bh = [float(v) for v in bb[:4]]
                out.append((cat, [x, y, x + bw, y + bh]))
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        out.append((cat, [min(xs), min(ys), max(xs), max(ys)]))
    return name, out


def import_isat_jsons(json_dir, image_root, images, classes, log=None):
    """
    把 ISAT 导出的 json 转成本工具的标注（取多边形外接框）。
    返回 (新类别表, 统计 dict)。
    """
    log = log or (lambda *_a, **_k: None)
    classes = [c for c in classes if c not in ("__background__", "_background_")]
    by_name = {}
    for p in images:
        by_name.setdefault(os.path.basename(p).lower(), []).append(p)

    stat = {"files": 0, "boxes": 0, "wrote": 0, "unmatched": 0, "bad": 0}
    for fn in sorted(os.listdir(json_dir)):
        if not fn.lower().endswith(".json"):
            continue
        try:
            name, objs = parse_isat_json(os.path.join(json_dir, fn))
        except Exception:
            stat["bad"] += 1
            continue
        stat["files"] += 1
        cands = by_name.get(name.lower()) or by_name.get(os.path.splitext(fn)[0].lower() + ".jpg")
        if not cands:
            stat["unmatched"] += 1
            continue
        img = cands[0]
        try:
            with Image.open(img) as im:
                W, H = im.size
        except Exception:
            stat["bad"] += 1
            continue

        boxes = []
        for cat, bb in objs:
            if cat not in classes:
                if not cat or cat == "__background__":
                    continue
                classes.append(cat)
            cls = classes.index(cat)
            cb = clamp_box(bb, W, H)
            if cb:
                boxes.append({"cls": cls, **dict(zip(("x1", "y1", "x2", "y2"), cb))})
        if not boxes:
            continue

        jp = work_paths(image_root, img)
        os.makedirs(os.path.dirname(jp), exist_ok=True)
        merged = []
        if os.path.isfile(jp):
            try:
                with open(jp, "r", encoding="utf-8") as f:
                    merged = json.load(f).get("boxes", [])
            except Exception:
                merged = []
        seen = {(b["cls"], round(b["x1"]), round(b["y1"]), round(b["x2"]), round(b["y2"]))
                for b in merged}
        for b in boxes:
            k = (b["cls"], round(b["x1"]), round(b["y1"]), round(b["x2"]), round(b["y2"]))
            if k not in seen:
                merged.append(b)
                seen.add(k)
        with atomic_json(jp) as f:
            json.dump({"image": os.path.basename(img), "width": W, "height": H,
                       "boxes": merged}, f, ensure_ascii=False)
        stat["wrote"] += 1
        stat["boxes"] += len(boxes)
        log(f"  {os.path.basename(img)}: +{len(boxes)}")

    return classes, stat


def import_yolo_txt(label_dir, image_root, images, classes, names_file=None, log=None):
    """
    导入 YOLO 格式的 txt 标签（cls cx cy w h，已归一化），写进 _specbox 的 json。

    - names_file: 可选，classes.txt，用于把类别 id 还原成名字再对齐到当前类别表
    - 5 列按 HBB 处理；多于 5 列（YOLO-seg 多边形）自动取外接框
    返回 (新类别表, 统计 dict)
    """
    log = log or (lambda *_a, **_k: None)
    classes = [c for c in classes if c not in ("__background__", "_background_")]

    names = []
    if names_file and os.path.isfile(names_file):
        try:
            with open(names_file, "r", encoding="utf-8") as f:
                names = [ln.strip() for ln in f if ln.strip()]
        except Exception:
            names = []

    # 文件名 -> 图片路径（同名不同目录时取第一个）
    by_stem = {}
    for p in images:
        by_stem.setdefault(os.path.splitext(os.path.basename(p))[0].lower(), []).append(p)

    stat = {"files": 0, "wrote": 0, "boxes": 0, "unmatched": 0, "bad": 0, "poly": 0}

    for fn in sorted(os.listdir(label_dir)):
        if not fn.lower().endswith(".txt") or fn.lower() == "classes.txt":
            continue
        stem = os.path.splitext(fn)[0].lower()
        cands = by_stem.get(stem)
        if not cands:
            stat["unmatched"] += 1
            continue
        img = cands[0]
        try:
            with Image.open(img) as im:
                W, H = im.size
        except Exception:
            stat["bad"] += 1
            continue
        stat["files"] += 1

        new_boxes = []
        with open(os.path.join(label_dir, fn), "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 5:
                    if parts:
                        stat["bad"] += 1
                    continue
                try:
                    cid = int(float(parts[0]))
                    nums = [float(v) for v in parts[1:]]
                except ValueError:
                    stat["bad"] += 1
                    continue

                if len(nums) == 4:                     # 标准 HBB
                    cx, cy, bw, bh = nums
                    x1, x2 = (cx - bw / 2.0) * W, (cx + bw / 2.0) * W
                    y1, y2 = (cy - bh / 2.0) * H, (cy + bh / 2.0) * H
                else:                                  # 多边形，取外接框
                    xs, ys = nums[0::2], nums[1::2]
                    if len(xs) < 3:
                        stat["bad"] += 1
                        continue
                    x1, x2 = min(xs) * W, max(xs) * W
                    y1, y2 = min(ys) * H, max(ys) * H
                    stat["poly"] += 1

                # 类别 id -> 名字 -> 当前类别表里的下标
                if names and 0 <= cid < len(names):
                    cname = names[cid]
                    if cname not in classes:
                        classes.append(cname)
                    cls = classes.index(cname)
                else:
                    cls = cid
                    while cls >= len(classes):
                        classes.append("类别%d" % len(classes))

                cb = clamp_box([x1, y1, x2, y2], W, H)
                if cb:
                    new_boxes.append({"cls": cls,
                                      **dict(zip(("x1", "y1", "x2", "y2"), cb))})
        if not new_boxes:
            continue

        jp = work_paths(image_root, img)
        os.makedirs(os.path.dirname(jp), exist_ok=True)
        merged = []
        if os.path.isfile(jp):
            try:
                with open(jp, "r", encoding="utf-8") as f:
                    merged = json.load(f).get("boxes", [])
            except Exception:
                merged = []
        seen = {(b["cls"], round(b["x1"]), round(b["y1"]), round(b["x2"]), round(b["y2"]))
                for b in merged}
        added = 0
        for b in new_boxes:
            k = (b["cls"], round(b["x1"]), round(b["y1"]), round(b["x2"]), round(b["y2"]))
            if k not in seen:
                merged.append(b)
                seen.add(k)
                added += 1
        with atomic_json(jp) as f:
            json.dump({"image": os.path.basename(img), "width": W, "height": H,
                       "boxes": merged}, f, ensure_ascii=False)
        stat["wrote"] += 1
        stat["boxes"] += added
        log("  %s: +%d" % (os.path.basename(img), added))

    return classes, stat


def _parent_label(path):
    """文件所在目录的名字（图片直接放在源根下时，就是源文件夹名）。"""
    return os.path.basename(os.path.dirname(os.path.abspath(path)))


def _load_root_classes(root):
    p = os.path.join(root, WORK_DIR, "classes.json")
    if os.path.isfile(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d, list) and d:
                return [str(x) for x in d]
        except Exception:
            pass
    return []


def _scan_merge_source(root):
    """扫描一个源文件夹（必须含 _specbox）。"""
    classes = _load_root_classes(root)
    items = []
    for p in list_images(root):
        boxes = []
        jp = work_paths(root, p)
        if os.path.isfile(jp):
            try:
                with open(jp, "r", encoding="utf-8") as f:
                    d = json.load(f)
                w = d.get("width") or 0
                h = d.get("height") or 0
                if not w or not h:
                    with Image.open(p) as im:
                        w, h = im.size
                for b in d.get("boxes", []):
                    cb = clamp_box([b["x1"], b["y1"], b["x2"], b["y2"]], w, h)
                    if cb:
                        boxes.append((int(b.get("cls", 0)), cb, w, h))
            except Exception as exc:
                raise ValueError(f"标注读取失败：{jp}") from exc
        items.append((p, boxes))
    return {"root": root, "classes": classes, "items": items,
            "n_img": len(items), "n_box": sum(len(b) for _, b in items)}


def plan_merge(sources, mode="keep"):
    """
    规划合并导出，不写任何文件。

    sources: [{"root": 路径, "prefix": ..., "suffix": ...}]
    mode:    keep（保持原名）| prefix（全部加前缀）| custom（自定义前后缀）
    返回 dict(items, conflicts, class_names, class_map, stats)
    """
    scanned = [_scan_merge_source(s["root"]) for s in sources]

    class_names, class_map = [], []
    off = 0
    for sc in scanned:
        class_map.append({"root": sc["root"], "start": off,
                          "count": len(sc["classes"]), "names": sc["classes"]})
        class_names.extend(sc["classes"])
        off += len(sc["classes"])

    items = []
    for si, sc in enumerate(scanned):
        src = sources[si]
        base_off = class_map[si]["start"]
        for p, boxes in sc["items"]:
            name = os.path.basename(p)
            stem, ext = os.path.splitext(name)
            if mode == "prefix":
                dst = "%s_%s" % (_parent_label(p), name)
            elif mode == "custom":
                dst = "%s%s%s%s" % (src.get("prefix") or "", stem,
                                    src.get("suffix") or "", ext)
            else:
                dst = name
            dst = re.sub(r'[\\/:*?"<>|]', "_", dst)
            items.append({"src": si, "path": p, "dst": dst,
                          "boxes": boxes, "offset": base_off})

    used, conflicts = {}, {}
    for it in items:
        k = it["dst"].lower()
        if k in used:
            if mode == "keep":
                conflicts.setdefault(k, [used[k]]).append(it)
                continue
            stem, ext = os.path.splitext(it["dst"])
            i = 2
            while True:
                cand = "%s_%d%s" % (stem, i, ext)
                if cand.lower() not in used:
                    break
                i += 1
            it["dst"] = cand
            k = cand.lower()
        used[k] = it

    return {"items": items, "conflicts": conflicts, "class_names": class_names,
            "class_map": class_map, "scanned": scanned}


def merge_export(sources, out_dir, mode="keep", link_mode="copy",
                 subdir=False, skip_empty_txt=False,
                 log=None, should_stop=None, on_progress=None):
    """
    把多个源文件夹合并导出成一个数据集。

    subdir=True 时按来源文件夹分子目录（images\\<来源>\\、labels\\<来源>\\），
    用于 FAT32 等单目录条目数有上限的磁盘（文件上万时一个目录会写不进去）。
    类别表仍然是全局一份，id 不受子目录影响。
    """
    log = log or (lambda *_a, **_k: None)
    stop = should_stop or (lambda: False)

    plan = plan_merge(sources, mode)
    if plan["conflicts"]:
        names = list(plan["conflicts"].keys())[:10]
        raise RuntimeError("有 %d 组重名（%s%s），请改用「全部加前缀」或「自定义」"
                           % (len(plan["conflicts"]), "、".join(names),
                              " 等" if len(plan["conflicts"]) > 10 else ""))

    def _sub(it):
        if not subdir:
            return ""
        root = sources[it["src"]]["root"]
        return re.sub(r'[\\/:*?"<>|]', "_",
                      os.path.basename(os.path.abspath(root))) or "src"

    img_dir = os.path.join(out_dir, "images")
    lab_dir = os.path.join(out_dir, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lab_dir, exist_ok=True)

    stat = {"images": 0, "boxes": 0, "empty": 0, "failed": 0, "linked": 0}
    total = len(plan["items"])
    for k, it in enumerate(plan["items"], 1):
        if stop():
            log("已停止")
            break
        if on_progress:
            on_progress(k, total)
        sub = _sub(it)
        if sub:
            os.makedirs(os.path.join(img_dir, sub), exist_ok=True)
            os.makedirs(os.path.join(lab_dir, sub), exist_ok=True)
        dst_img = os.path.join(img_dir, sub, it["dst"])
        stem = os.path.splitext(it["dst"])[0]
        dst_lab = os.path.join(lab_dir, sub, stem + ".txt")
        try:
            if link_mode == "link":
                try:
                    os.link(it["path"], dst_img)
                    stat["linked"] += 1
                except Exception:
                    shutil.copy2(it["path"], dst_img)
            else:
                shutil.copy2(it["path"], dst_img)
        except Exception as e:
            stat["failed"] += 1
            log("复制失败 %s：%s" % (it["dst"], e))
            continue

        if it["boxes"] or not skip_empty_txt:
            with open(dst_lab, "w", encoding="utf-8") as f:
                for cls, cb, w, h in it["boxes"]:
                    x1, y1, x2, y2 = cb
                    f.write("%d %.6f %.6f %.6f %.6f\n" % (
                        cls + it["offset"],
                        (x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h,
                        (x2 - x1) / w, (y2 - y1) / h))
                    stat["boxes"] += 1
        if not it["boxes"]:
            stat["empty"] += 1
        stat["images"] += 1

    with open(os.path.join(out_dir, "classes.txt"), "w", encoding="utf-8") as f:
        for c in plan["class_names"]:
            f.write(str(c) + "\n")
    with open(os.path.join(out_dir, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("# SpecBox 合并导出\n")
        f.write("path: %s\n" % out_dir.replace("\\", "/"))
        f.write("train: images\n")
        f.write("# 未划分验证集，请先拆分训练和验证数据，再配置 val 路径\n")
        f.write("nc: %d\n" % len(plan["class_names"]))
        f.write("names:\n")
        for i, c in enumerate(plan["class_names"]):
            f.write("  %d: %s\n" % (i, c))

    log("合并完成：%d 张图 / %d 个框 / %d 个类别（其中 %d 张空图）"
        % (stat["images"], stat["boxes"], len(plan["class_names"]), stat["empty"]))
    if link_mode == "link":
        log("硬链接 %d 张，其余因跨盘或失败改为复制" % stat["linked"])
    return stat, plan


def _label_candidates(root, img):
    """一张图可能对应的 YOLO txt 路径，按优先级排列。"""
    d = os.path.dirname(os.path.abspath(img))
    stem = os.path.splitext(os.path.basename(img))[0]
    parent = os.path.dirname(d)
    rel = os.path.relpath(os.path.abspath(img), os.path.abspath(root))
    parts = rel.split(os.sep)
    if parts and parts[0].lower() in ("images", "image"):
        parts = parts[1:]
    rel_noext = os.path.splitext(os.path.join(*parts))[0] if parts else stem
    return [
        os.path.join(parent, "labels", stem + ".txt"),          # .../images/x.jpg -> .../labels/x.txt
        os.path.join(root, "labels", rel_noext + ".txt"),       # 根目录 labels/ 按相对路径
        os.path.join(d, "labels", stem + ".txt"),               # 图片目录下的 labels/
        os.path.join(d, stem + ".txt"),                         # 同目录
    ]


def _find_label(root, img):
    for c in _label_candidates(root, img):
        if os.path.isfile(c):
            return c
    return None


def _read_yaml_names(path):
    """不依赖 pyyaml，只把 data.yaml 里的 names 抠出来。"""
    names = {}
    inline = None
    in_names = False
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.read().splitlines()
    except Exception:
        return []
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if s.lower().startswith("names:"):
            rest = s.split(":", 1)[1].strip()
            if rest.startswith("["):
                inline = rest
                break
            in_names = True
            continue
        if in_names:
            if ln[:1] not in (" ", "\t"):
                in_names = False
                continue
            m = re.match(r"\s*[\"']?([^:\"']+)[\"']?\s*:\s*(.+?)\s*$", ln)
            if m:
                try:
                    names[int(m.group(1).strip())] = m.group(2).strip().strip("\"'")
                except ValueError:
                    pass
    if inline:
        for i, v in enumerate(inline.strip().strip("[]").split(",")):
            v = v.strip().strip("\"'")
            if v:
                names[i] = v
    return [names[k] for k in sorted(names)] if names else []


def detect_yolo_names(root):
    """找类别名：data.yaml > classes.txt，都找不到返回空表。"""
    for fn in ("data.yaml", "data.yml", "dataset.yaml"):
        p = os.path.join(root, fn)
        if os.path.isfile(p):
            ns = _read_yaml_names(p)
            if ns:
                return ns
    for p in (os.path.join(root, "labels", "classes.txt"),
              os.path.join(root, "classes.txt")):
        if os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8", errors="ignore") as f:
                    ns = [ln.strip() for ln in f if ln.strip()]
                if ns:
                    return ns
            except Exception:
                pass
    return []


def scan_yolo_dataset(root, images):
    """判断这个目录像不像 YOLO 数据集，返回 {图片: txt} 映射（可能为空）。"""
    mapping = {}
    for p in images:
        lp = _find_label(root, p)
        if lp:
            mapping[p] = lp
    return mapping


def import_yolo_project(root, images, log=None, on_progress=None):
    """
    把目录里的 YOLO txt 转成 _specbox 工程（原始 txt 不动）。
    返回 (类别表, 统计 dict)。
    """
    log = log or (lambda *_a: None)
    mapping = scan_yolo_dataset(root, images)
    names = detect_yolo_names(root)
    classes = list(names)

    stat = {"images": 0, "boxes": 0, "bad": 0, "poly": 0, "empty": 0}
    total = len(images)
    for k, p in enumerate(images):
        if on_progress:
            on_progress(k + 1, total)
        lp = mapping.get(p)
        if not lp:
            continue
        try:
            with Image.open(p) as im:
                W, H = im.size
        except Exception:
            continue

        boxes = []
        try:
            with open(lp, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) < 5:
                        if parts:
                            stat["bad"] += 1
                        continue
                    try:
                        cid = int(float(parts[0]))
                        nums = [float(v) for v in parts[1:]]
                    except ValueError:
                        stat["bad"] += 1
                        continue
                    if len(nums) == 4:
                        cx, cy, bw, bh = nums
                        x1, x2 = (cx - bw / 2.0) * W, (cx + bw / 2.0) * W
                        y1, y2 = (cy - bh / 2.0) * H, (cy + bh / 2.0) * H
                    else:
                        xs, ys = nums[0::2], nums[1::2]
                        if len(xs) < 3:
                            stat["bad"] += 1
                            continue
                        x1, x2 = min(xs) * W, max(xs) * W
                        y1, y2 = min(ys) * H, max(ys) * H
                        stat["poly"] += 1
                    while cid >= len(classes):
                        classes.append("类别%d" % len(classes))
                    cb = clamp_box([x1, y1, x2, y2], W, H)
                    if cb:
                        boxes.append({"cls": cid,
                                      **dict(zip(("x1", "y1", "x2", "y2"), cb))})
        except Exception:
            stat["bad"] += 1
            continue

        if not boxes:
            stat["empty"] += 1
            continue
        jp = work_paths(root, p)
        os.makedirs(os.path.dirname(jp), exist_ok=True)
        with atomic_json(jp) as f:
            json.dump({"image": os.path.basename(p), "width": W, "height": H,
                       "boxes": boxes}, f, ensure_ascii=False)
        stat["images"] += 1
        stat["boxes"] += len(boxes)

    base = os.path.join(root, WORK_DIR)
    os.makedirs(base, exist_ok=True)
    with atomic_json(os.path.join(base, "classes.json")) as f:
        json.dump(classes, f, ensure_ascii=False)

    log("已导入 YOLO 标签：%d 张图 / %d 个框 / %d 个类别" %
        (stat["images"], stat["boxes"], len(classes)))
    return classes, stat


def boxes_to_yolo(boxes, w, h):
    """boxes: [{cls, x1,y1,x2,y2}] -> [(cls, cx, cy, bw, bh)] 归一化。"""
    out = []
    for b in boxes:
        cx = (b["x1"] + b["x2"]) / 2.0 / w
        cy = (b["y1"] + b["y2"]) / 2.0 / h
        bw = (b["x2"] - b["x1"]) / w
        bh = (b["y2"] - b["y1"]) / h
        cx = min(1.0, max(0.0, cx))
        cy = min(1.0, max(0.0, cy))
        bw = min(1.0, max(0.0, bw))
        bh = min(1.0, max(0.0, bh))
        if bw <= 0 or bh <= 0:
            continue
        out.append((int(b["cls"]), cx, cy, bw, bh))
    return out


def reclass_boxes(boxes, a, b):
    """把列表里类别 a 的框改成 b，返回改动个数。"""
    n = 0
    for bx in boxes:
        if bx.get("cls") == a:
            bx["cls"] = b
            n += 1
    return n


def reclass_all(folder, images, a, b):
    """在全部图片的标注文件里批量改类，返回 (改动图片数, 改动框数)。"""
    files = 0
    total = 0
    for p in images:
        jp = work_paths(folder, p)
        if not os.path.isfile(jp):
            continue
        try:
            with open(jp, "r", encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            continue
        n = reclass_boxes(d.get("boxes", []), a, b)
        if n:
            with atomic_json(jp) as f:
                json.dump(d, f, ensure_ascii=False)
            files += 1
            total += n
    return files, total


def export_yolo(image_files, classes, out_dir, box_loader, skip_empty_txt=False,
                copy_images=False, link_images=False):
    """
    导出 YOLO 检测格式。
    box_loader(path) -> (boxes, (w, h))
    copy_images=True 时复制图片，外部训练前需配置独立验证集。
    返回统计信息。
    """
    lab_dir = os.path.join(out_dir, "labels")
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(lab_dir, exist_ok=True)
    if copy_images:
        os.makedirs(img_dir, exist_ok=True)
    n_box = 0
    n_empty = 0
    n_img = 0

    # 子目录结构原样镜像到 labels/，避免不同子目录下的同名图片互相覆盖
    try:
        root = os.path.commonpath([os.path.dirname(os.path.abspath(p)) for p in image_files]) if image_files else out_dir
    except ValueError:
        root = out_dir

    with open(os.path.join(out_dir, "classes.txt"), "w", encoding="utf-8") as f:
        for c in classes:
            f.write(str(c) + "\n")

    for p in image_files:
        boxes, (w, h) = box_loader(p)
        ys = boxes_to_yolo(boxes, w, h)
        rel = os.path.relpath(os.path.abspath(p), root)
        rel_txt = os.path.splitext(rel)[0] + ".txt"
        txt = os.path.join(lab_dir, rel_txt)
        os.makedirs(os.path.dirname(txt), exist_ok=True)
        if not ys:
            n_empty += 1
            if skip_empty_txt:
                continue
        with open(txt, "w", encoding="utf-8") as f:
            for cls, cx, cy, bw, bh in ys:
                f.write(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        n_box += len(ys)

        if copy_images:
            dst = os.path.join(img_dir, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            try:
                if link_images:
                    try:
                        os.link(p, dst)
                    except Exception:
                        shutil.copy2(p, dst)
                else:
                    shutil.copy2(p, dst)
                n_img += 1
            except OSError as exc:
                raise RuntimeError(f"复制图片失败 {p} → {dst}") from exc

    with open(os.path.join(out_dir, "data.yaml"), "w", encoding="utf-8") as f:
        if copy_images:
            f.write("# SpecBox 导出（图片已复制，尚未划分验证集）\n")
            f.write("path: .\n")
            f.write("train: images\n")
            f.write("# 未划分验证集，请先拆分训练和验证数据，再配置 val 路径\n")
        else:
            f.write("# SpecBox 导出：只含标签，图片没有复制\n")
            f.write("# 训练前请把 train/val 指向图片所在目录，或改用“同时复制图片”\n")
            f.write("path: %s\n" % root.replace("\\", "/"))
            f.write("train: .\n")
            f.write("# 未划分验证集，请先拆分训练和验证数据，再配置 val 路径\n")
        f.write("nc: %d\n" % len(classes))
        f.write("names:\n")
        for i, c in enumerate(classes):
            f.write("  %d: %s\n" % (i, c))

    return {"images": len(image_files), "boxes": n_box, "empty": n_empty,
            "labels": lab_dir, "copied": n_img}


# --------------------------------------------------------------------------
# YOLO：数据集整理 / 训练 / 批量预标
# --------------------------------------------------------------------------

TRAIN_DIR = "_specbox/train_data"
RUNS_DIR = "_specbox/runs"
MODEL_DIR = "_specbox/models"


def _strip_conda_path():
    """
    把 Anaconda/Miniconda 的目录从本进程的 PATH 里摘掉。
    conda 自带的 mkl / libiomp5md / msvcp140 会抢在 torch 前面被加载，
    典型的症状就是 c10.dll 报 WinError 1114。只影响本进程，不改系统设置。
    """
    try:
        exe_dir = os.path.dirname(sys.executable).lower()
        parts = os.environ.get("PATH", "").split(os.pathsep)
        keep = []
        dropped = 0
        for p in parts:
            low = p.lower()
            if p and any(k in low for k in ("anaconda", "miniconda")) and exe_dir not in low:
                dropped += 1
                continue
            keep.append(p)
        if dropped:
            os.environ["PATH"] = os.pathsep.join(keep)
        return dropped
    except Exception:
        return 0


def yolo_device_info():
    """返回 (device 参数, 人类可读的描述)。"""
    try:
        import torch
        if torch.cuda.is_available():
            return "0", "GPU：%s（显存 %.1f GB）" % (
                torch.cuda.get_device_name(0),
                torch.cuda.get_device_properties(0).total_memory / 1024 ** 3)
    except Exception:
        pass
    return "cpu", "CPU（未检测到可用 GPU，训练会慢很多）"


def _group_key(stem):
    """把 xxx_1023 / xxx-1023 归成同一段录音，避免 train/val 泄漏。"""
    g = re.sub(r"[\s_\-]*\d+$", "", stem)
    return g or stem


def _app_dir():
    return os.path.dirname(os.path.abspath(__file__))


def local_models():
    """程序目录和当前目录里已有的 .pt，用于训练下拉框。"""
    out = []
    for d in (_app_dir(), os.getcwd()):
        try:
            for fn in os.listdir(d):
                if fn.lower().endswith(".pt") and fn not in out:
                    out.append(fn)
        except Exception:
            pass
    return sorted(out)


def _resolve_base(choice, folder):
    """把下拉框的选择解析成 YOLO 能吃的路径；'自动' 时优先找本地预训练权重。"""
    if choice.startswith("自动"):
        for name in ("yolo11n.pt", "yolov8n.pt"):
            for d in (folder, _app_dir(), os.getcwd()):
                p = os.path.join(d, name)
                if os.path.isfile(p):
                    return p
        return "yolo11n.yaml"
    name = choice.split("（")[0].strip()
    if name.lower().endswith(".pt") and not os.path.isabs(name):
        for d in (folder, _app_dir(), os.getcwd()):
            p = os.path.join(d, name)
            if os.path.isfile(p):
                return p
    return name


MODEL_BASE_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/"

# (分组, 文件名, 体积, 说明)
MODEL_CATALOG = [
    ("YOLO 检测", "yolo11n.pt", "5.6 MB", "nano：最快，CPU 也能训，默认就用它"),
    ("YOLO 检测", "yolo11s.pt", "19.3 MB", "small：精度略高，慢 2 倍"),
    ("YOLO 检测", "yolo11m.pt", "40.7 MB", "medium：需要 GPU 才训得动"),
    ("YOLO 检测", "yolo11l.pt", "51.4 MB", "large：更准，GPU 专用"),
    ("YOLO 检测", "yolo11x.pt", "114.6 MB", "xlarge：最准最慢"),
    ("YOLO 分割", "yolo11n-seg.pt", "6.2 MB", "nano 分割，本工具只取外接框"),
    ("YOLO 分割", "yolo11s-seg.pt", "20.7 MB", "small 分割"),
    ("SAM", "sam2.1_t.pt", "78.1 MB", "SAM2 tiny：CPU 约 1–3 秒/次，够用"),
    ("SAM", "sam2.1_s.pt", "92.3 MB", "SAM2 small：比 tiny 准一点"),
    ("SAM", "sam2.1_b.pt", "161.9 MB", "SAM2 base：准但更慢"),
    ("SAM", "sam2.1_l.pt", "449.2 MB", "SAM2 large：最准，建议配 GPU"),
    ("SAM", "sam_b.pt", "375.0 MB", "SAM v1 base：老版本，兼容性好"),
    ("SAM", "mobile_sam.pt", "40.7 MB", "MobileSAM：最快，精度一般"),
]


def download_model(name, dest_dir=None, on_progress=None, should_stop=None):
    """下载一个权重到程序目录。返回保存路径。"""
    import urllib.request

    dest_dir = dest_dir or _app_dir()
    dst = os.path.join(dest_dir, name)
    if os.path.isfile(dst) and os.path.getsize(dst) > 1024 * 1024:
        return dst

    url = MODEL_BASE_URL + name
    tmp = dst + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            if should_stop and should_stop():
                raise KeyboardInterrupt
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if on_progress and total:
                on_progress(int(done * 100 / total), done, total)
    os.replace(tmp, dst)
    return dst


def _split_items(items, folder, val_ratio, mode="stratified", log=None):
    """
    决定哪些样本进验证集，返回 (验证集下标集合, 方式说明)。

    mode:
      stratified —— 每个顶层文件夹内部按比例随机抽（推荐：每类都留训练样本）
      folder     —— 整个文件夹进验证集（跨类泛化测试用）
      prefix     —— 按文件名前缀（去掉末尾数字）
      random     —— 全库随机按图
    """
    log = log or (lambda *_a: None)
    n = len(items)
    if n < 2:
        return set(), "样本太少"
    ratio = max(0.05, min(0.5, float(val_ratio)))

    def folder_keys():
        out = []
        for p, _ in items:
            rel = os.path.relpath(os.path.abspath(p), os.path.abspath(folder))
            parts = rel.split(os.sep)
            out.append(parts[0] if len(parts) > 1 else "<根目录>")
        return out

    def random_split():
        target = max(1, min(n - 1, int(round(n * ratio))))
        idx = list(range(n))
        random.Random(1234).shuffle(idx)
        val = set(idx[:target])
        log("完全随机：验证集 %d 张（相邻帧可能同时落在两侧，指标会偏乐观）" % len(val))
        return val, "完全随机"

    if mode == "stratified":
        keys = folder_keys()
        groups = {}
        for i, k in enumerate(keys):
            groups.setdefault(k, []).append(i)
        if len(groups) < 2:
            log("没有子文件夹，退回完全随机")
            return random_split()
        rng = random.Random(1234)
        val = set()
        detail = []
        for k in sorted(groups):
            idxs = groups[k][:]
            rng.shuffle(idxs)
            nv = int(round(len(idxs) * ratio))
            if len(idxs) >= 2:
                nv = max(1, min(nv, len(idxs) - 1))   # 每组至少留 1 张给训练
            else:
                nv = 0
            val.update(idxs[:nv])
            detail.append("%s:%d/%d" % (k, nv, len(idxs)))
        if not val:
            return random_split()
        log("分层随机：%d 个文件夹，验证集 %d 张 —— %s（每组取 验证/总数）"
            % (len(groups), len(val), "  ".join(detail)))
        log("提示：同一段连续录像的相邻帧仍可能被分到两侧，指标的绝对值偏乐观，看趋势即可")
        return val, "分层随机"

    if mode == "folder":
        keys = folder_keys()
        groups = {}
        for i, k in enumerate(keys):
            groups.setdefault(k, []).append(i)
        names = sorted(groups)
        if len(names) < 2:
            log("没有可用的文件夹分组，退回完全随机")
            return random_split()
        target = max(1, min(n - 1, int(round(n * ratio))))
        random.Random(1234).shuffle(names)
        val, chosen = set(), []
        for k in names:
            if len(val) >= target:
                break
            val.update(groups[k])
            chosen.append(k)
        if len(chosen) >= len(names):
            k = chosen[-1]
            val.difference_update(groups[k])
            chosen.remove(k)
        log("按文件夹整体：共 %d 组，验证组 %s（%d 张）。整组进验证 = 该类在训练集里完全没有"
            % (len(names), ", ".join(sorted(chosen)), len(val)))
        return val, "按文件夹整体"

    if mode == "prefix":
        keys = [_group_key(os.path.splitext(os.path.basename(p))[0]) for p, _ in items]
        groups = {}
        for i, k in enumerate(keys):
            groups.setdefault(k, []).append(i)
        names = sorted(groups)
        if len(names) >= 2:
            target = max(1, min(n - 1, int(round(n * ratio))))
            random.Random(1234).shuffle(names)
            val, chosen = set(), []
            for k in names:
                if len(val) >= target:
                    break
                val.update(groups[k])
                chosen.append(k)
            if len(chosen) < len(names):
                if len(set(keys)) == n:
                    log("注意：每个文件前缀都不同，这等同于完全随机")
                log("按文件名前缀：验证组 %s（%d 张）"
                    % (", ".join(sorted(chosen)), len(val)))
                return val, "按文件名前缀"

    return random_split()


def _collect_items(folder, include_empty=False):
    """扫描目录，收集 (图片路径, 框列表)。"""
    items = []
    for p in list_images(folder):
        jp = work_paths(folder, p)
        boxes = []
        if os.path.isfile(jp):
            try:
                with open(jp, "r", encoding="utf-8") as f:
                    d = json.load(f)
                w = d.get("width") or 0
                h = d.get("height") or 0
                if not w or not h:
                    with Image.open(p) as im:
                        w, h = im.size
                for b in d.get("boxes", []):
                    cb = clamp_box([b["x1"], b["y1"], b["x2"], b["y2"]], w, h)
                    if cb:
                        boxes.append((int(b.get("cls", 0)), cb, w, h))
            except Exception as exc:
                raise ValueError(f"标注读取失败：{jp}") from exc
        if boxes or include_empty:
            items.append((p, boxes))
    return items


def preview_split(folder, val_ratio=0.2, include_empty=False, split_mode="stratified", log=None):
    """只算划分、不落盘，用于训练对话框里的预览。返回 (train列表, val列表, 方式)。"""
    items = _collect_items(folder, include_empty)
    if not items:
        return [], [], "没有样本"
    val_idx, how = _split_items(items, folder, val_ratio, split_mode, log or (lambda *_a: None))
    train, val = [], []
    for i, (p, _boxes) in enumerate(items):
        try:
            rel = os.path.relpath(os.path.abspath(p), os.path.abspath(folder))
        except Exception:
            rel = os.path.basename(p)
        (val if i in val_idx else train).append(rel)
    return train, val, how


def _training_name(name, used):
    """每个主名唯一，避免同名文件覆盖图片、标签或硬链接指向的原图。"""
    stem, ext = os.path.splitext(name)
    candidate = stem
    i = 1
    while candidate.casefold() in used:
        i += 1
        candidate = f"{stem}__{i}"
    used.add(candidate.casefold())
    return candidate + ext


def build_train_dataset(folder, classes, val_ratio=0.2, include_empty=False,
                        split_mode="stratified", log=None):
    """
    把 _specbox 里的标注整理成 YOLO 训练集。
    返回 dict(dir, yaml, train, val, boxes, groups)
    """
    log = log or (lambda *_a: None)
    root = os.path.abspath(os.path.join(folder, TRAIN_DIR))
    if os.path.isdir(root):
        shutil.rmtree(root)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)

    items = _collect_items(folder, include_empty)

    if not items:
        raise RuntimeError("没有可用样本：先用工具标几张图，或勾选“包含无目标图”")

    val_idx, how = _split_items(items, folder, val_ratio, split_mode, log)

    n_train = n_val = n_box = 0
    used = set()
    for i, (p, boxes) in enumerate(items):
        name = _training_name(os.path.basename(p), used)
        stem = os.path.splitext(name)[0]
        split = "val" if i in val_idx else "train"
        dst_img = os.path.join(root, "images", split, name)
        dst_lab = os.path.join(root, "labels", split, stem + ".txt")
        try:
            os.link(p, dst_img)          # 硬链接，不占额外空间
        except Exception:
            shutil.copy2(p, dst_img)
        with open(dst_lab, "w", encoding="utf-8") as f:
            for cls, (x1, y1, x2, y2), w, h in boxes:
                cx = (x1 + x2) / 2.0 / w
                cy = (y1 + y2) / 2.0 / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                f.write("%d %.6f %.6f %.6f %.6f\n" % (cls, cx, cy, bw, bh))
                n_box += 1
        if split == "train":
            n_train += 1
        else:
            n_val += 1

    yaml_path = os.path.join(root, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("path: %s\n" % root.replace("\\", "/"))
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("nc: %d\n" % len(classes))
        f.write("names:\n")
        for i, c in enumerate(classes):
            f.write("  %d: %s\n" % (i, c))

    log("训练集 %d 张 / 验证集 %d 张 / 共 %d 个框" % (n_train, n_val, n_box))
    return {"dir": root, "yaml": yaml_path, "train": n_train, "val": n_val, "boxes": n_box}


# --------------------------------------------------------------------------
# 多文件夹合并训练（按序号合并类别，文件名加文件夹前缀防冲突）
# --------------------------------------------------------------------------

def load_folder_classes(folder):
    """读某个图片目录下的 _specbox/classes.json。"""
    p = os.path.join(folder, WORK_DIR, "classes.json")
    if os.path.isfile(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list) and data:
                return [str(x) for x in data]
        except Exception:
            pass
    return list(DEFAULT_CLASSES)


def folder_prefixes(folders):
    """给每个文件夹生成不重复的文件名前缀。"""
    seen = {}
    out = []
    for f in folders:
        base = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "_",
                      os.path.basename(os.path.abspath(f)).rstrip("\\/")) or "folder"
        n = seen.get(base, 0) + 1
        seen[base] = n
        out.append(base if n == 1 else "%s%d" % (base, n))
    return out


def scan_merge_folders(folders, include_empty=False):
    """统计每个文件夹的张数/框数/类别数，供界面显示。"""
    rows = []
    max_nc = 0
    for f in folders:
        items = _collect_items(f, include_empty)
        classes = load_folder_classes(f)
        nb = sum(len(b) for _p, b in items)
        max_nc = max(max_nc, len(classes))
        rows.append({"folder": f, "images": len(items), "boxes": nb,
                     "classes": classes, "ncls": len(classes)})
    return rows, max_nc


def _collect_merged(folders, include_empty=False):
    """把多个文件夹的样本摊平，附上来源索引。"""
    entries = []
    for fi, f in enumerate(folders):
        for p, boxes in _collect_items(f, include_empty):
            entries.append({"path": p, "boxes": boxes, "src": fi})
    return entries


def _stratified_val(keys, ratio, seed=1234):
    """按 key 分层抽样，返回 (验证集下标集合, 明细列表)。"""
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    rng = random.Random(seed)
    val, detail = set(), []
    for k in groups:
        idxs = groups[k][:]
        rng.shuffle(idxs)
        nv = int(round(len(idxs) * ratio))
        if len(idxs) >= 2:
            nv = max(1, min(nv, len(idxs) - 1))
        else:
            nv = 0
        val.update(idxs[:nv])
        detail.append((k, nv, len(idxs)))
    return val, detail


def preview_merged_split(folders, val_ratio=0.2, include_empty=False):
    """只算合并后的划分，不落盘。返回 (train列表, val列表, 明细)。"""
    entries = _collect_merged(folders, include_empty)
    if not entries:
        return [], [], {}
    ratio = max(0.05, min(0.5, float(val_ratio)))
    val_idx, detail = _stratified_val([e["src"] for e in entries], ratio)
    pref = folder_prefixes(folders)
    train, val = [], []
    for i, e in enumerate(entries):
        name = "%s__%s" % (pref[e["src"]], os.path.basename(e["path"]))
        (val if i in val_idx else train).append(name)
    return train, val, {"detail": detail, "pref": pref, "n": len(entries)}


def build_train_dataset_multi(folders, out_base, class_names, val_ratio=0.2,
                              include_empty=False, log=None):
    """
    把多个文件夹的标注合并成一个 YOLO 训练集（方案 A：只用于训练，不改原文件）。

    类别按序号合并：各文件夹的 0 类 = 统一 0 类，1 类 = 统一 1 类……
    文件名加文件夹前缀，避免同名图片互相覆盖；标签与图片同名。
    返回与 build_train_dataset 相同的 dict。
    """
    log = log or (lambda *_a: None)
    if not folders:
        raise RuntimeError("没有选择任何文件夹")
    if not class_names:
        raise RuntimeError("统一类别名为空")

    entries = _collect_merged(folders, include_empty)
    if not entries:
        raise RuntimeError("这些文件夹里没有带标注的图片")

    root = os.path.abspath(os.path.join(out_base, TRAIN_DIR))
    if os.path.isdir(root):
        shutil.rmtree(root)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)

    ratio = max(0.05, min(0.5, float(val_ratio)))
    val_idx, detail = _stratified_val([e["src"] for e in entries], ratio)
    pref = folder_prefixes(folders)

    log("合并 %d 个文件夹，共 %d 张带标注的图，统一成 %d 个类别"
        % (len(folders), len(entries), len(class_names)))
    for k, nv, nt in detail:
        log("  %s：%d 张 → 验证 %d / 训练 %d" % (pref[k] if k < len(pref) else k, nt, nv, nt - nv))

    n_train = n_val = n_box = 0
    used = set()
    dropped = 0
    for i, e in enumerate(entries):
        split = "val" if i in val_idx else "train"
        name = "%s__%s" % (pref[e["src"]], os.path.basename(e["path"]))
        name = _training_name(name, used)
        stem = os.path.splitext(name)[0]
        dst_img = os.path.join(root, "images", split, name)
        dst_lab = os.path.join(root, "labels", split, stem + ".txt")
        try:
            os.link(e["path"], dst_img)
        except Exception:
            shutil.copy2(e["path"], dst_img)
        with open(dst_lab, "w", encoding="utf-8") as f:
            for cls, (x1, y1, x2, y2), w, h in e["boxes"]:
                if cls >= len(class_names):
                    dropped += 1
                    continue
                f.write("%d %.6f %.6f %.6f %.6f\n"
                        % (cls, (x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h,
                           (x2 - x1) / w, (y2 - y1) / h))
                n_box += 1
        if split == "train":
            n_train += 1
        else:
            n_val += 1

    if dropped:
        log("[!] 有 %d 个框的类别号超过统一类别数，已丢弃（检查各文件夹的类别顺序是否一致）" % dropped)

    yaml_path = os.path.join(root, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("path: %s\n" % root.replace("\\", "/"))
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("nc: %d\n" % len(class_names))
        f.write("names:\n")
        for i, c in enumerate(class_names):
            f.write("  %d: %s\n" % (i, c))

    log("合并结果：训练集 %d 张 / 验证集 %d 张 / 共 %d 个框" % (n_train, n_val, n_box))
    return {"dir": root, "yaml": yaml_path, "train": n_train, "val": n_val,
            "boxes": n_box, "classes": list(class_names)}


def train_yolo(base, data_yaml, epochs, imgsz, batch, device, workers,
               out_dir, name, log=None, on_epoch=None, on_batch=None,
               should_stop=None, patience=30):
    """
    同步训练（调用方负责放到线程里）。返回 best.pt 路径。

    on_epoch(epoch, total, text)  每个 epoch 结束回调，text 里带 loss / mAP
    on_batch(epoch, total, nbatch) 每个 batch 结束回调（用于进度条）
    patience                      连续多少个 epoch 没有提升就早停
    """
    from ultralytics import YOLO

    log = log or (lambda *_a: None)
    stop = should_stop or (lambda: False)
    cnt = {"n": 0}

    log("加载基础模型：%s" % base)
    model = YOLO(base)

    def _epoch_start(trainer):
        cnt["n"] = 0
        ep = int(getattr(trainer, "epoch", 0)) + 1
        total = int(getattr(trainer, "epochs", epochs))
        log("—— 第 %d/%d 轮开始 ——" % (ep, total))

    def _batch_end(trainer):
        if stop():
            raise KeyboardInterrupt
        cnt["n"] += 1
        if on_batch and cnt["n"] % 5 == 0:
            on_batch(int(getattr(trainer, "epoch", 0)) + 1,
                     int(getattr(trainer, "epochs", epochs)), cnt["n"])

    def _fit_end(trainer):
        ep = int(getattr(trainer, "epoch", 0)) + 1
        total = int(getattr(trainer, "epochs", epochs))
        parts = []
        try:
            items = trainer.label_loss_items(trainer.loss_items, prefix="train")
            for k, label in (("train/box_loss", "box"), ("train/cls_loss", "cls"),
                             ("train/dfl_loss", "dfl")):
                if k in items:
                    parts.append("%s=%.3f" % (label, float(items[k])))
        except Exception:
            pass
        try:
            m = trainer.metrics or {}
            for k, label in (("metrics/precision(B)", "P"), ("metrics/recall(B)", "R"),
                             ("metrics/mAP50(B)", "mAP50"), ("metrics/mAP50-95(B)", "mAP50-95")):
                if k in m:
                    parts.append("%s=%.3f" % (label, float(m[k])))
        except Exception:
            pass
        try:
            parts.append("lr=%.5f" % float(trainer.lr["lr/pg0"]))
        except Exception:
            pass
        try:
            if getattr(trainer.stopper, "stop", False):
                parts.append("[早停]")
        except Exception:
            pass
        line = " ".join(parts)
        if ep > total:
            # 训练结束后 ultralytics 会再跑一次最终验证，这里单独标注，别混进 epoch 计数
            log("最终验证：%s" % line)
            return
        log("第 %d/%d 轮  %s" % (ep, total, line))
        if on_epoch:
            on_epoch(ep, total, line)

    model.add_callback("on_train_epoch_start", _epoch_start)
    model.add_callback("on_train_batch_end", _batch_end)
    model.add_callback("on_fit_epoch_end", _fit_end)

    log("开始训练：epochs=%d imgsz=%d batch=%d patience=%d device=%s workers=%d"
        % (epochs, imgsz, batch, patience, device, workers))
    log("早停：连续 %d 轮没有提升就停（可在参数里改，设 0 表示关闭）" % patience)

    model.train(
        data=data_yaml,
        epochs=int(epochs),
        imgsz=int(imgsz),
        batch=int(batch),
        device=device,
        workers=int(workers),
        project=out_dir,
        name=name,
        exist_ok=True,
        pretrained=base.endswith(".pt"),
        patience=int(patience) if int(patience) > 0 else 100000,
        plots=False,
        val=True,
        # ---- 频谱图专用：关掉会破坏物理意义的增强 ----
        mosaic=0.0, close_mosaic=0,
        fliplr=0.0, flipud=0.0,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.1,
        degrees=0.0, scale=0.1, translate=0.1,
        mixup=0.0, copy_paste=0.0, erasing=0.0,
        verbose=True,
    )

    best = os.path.join(out_dir, name, "weights", "best.pt")
    if not os.path.isfile(best):
        last = os.path.join(out_dir, name, "weights", "last.pt")
        best = last if os.path.isfile(last) else None
    return best


def _iou_xyxy(a, b):
    """两个 [x1,y1,x2,y2] 的交并比。"""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def prelabel_folder(model_path, folder, images, classes, conf=0.25, iou=0.5,
                    imgsz=640, scope="empty", dedup_iou=0.5, log=None,
                    should_stop=None, on_progress=None):
    """
    用训练好的模型批量预标，直接写进 _specbox 的 json。

    scope:
      empty   —— 只补空图，有标注的整张跳过
      append  —— 在已有框上追加，与已有框 IoU >= dedup_iou 的预测直接丢掉
      replace —— 清掉该图已有框，全部用模型结果
    """
    from ultralytics import YOLO

    log = log or (lambda *_a: None)
    stop = should_stop or (lambda: False)

    model = YOLO(model_path)
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))

    # 模型里的类别名对齐到当前类别表，缺的补进去
    name_to_cls = {name: i for i, name in enumerate(classes)}
    generic = all(name == f"类别{i}" for i, name in names.items())

    stat = {"images": 0, "boxes": 0, "skipped": 0, "failed": 0,
            "overlap": 0, "replaced": 0}
    total = len(images)
    for k, p in enumerate(images):
        if stop():
            log("已停止")
            break
        if on_progress:
            on_progress(k + 1, total)
        jp = work_paths(folder, p)
        exist = []
        if os.path.isfile(jp):
            try:
                with open(jp, "r", encoding="utf-8") as f:
                    exist = json.load(f).get("boxes", [])
            except (ValueError, AttributeError, OSError) as exc:
                log(f"跳过无法读取的标注 {jp}：{exc}")
                stat["failed"] += 1
                continue
        if scope == "empty" and exist:
            stat["skipped"] += 1
            continue
        try:
            res = model.predict(source=p, conf=float(conf), iou=float(iou),
                                imgsz=int(imgsz), verbose=False)[0]
        except Exception as e:
            stat["failed"] += 1
            log("失败 %s：%s" % (os.path.basename(p), e))
            continue

        w, h = int(res.orig_shape[1]), int(res.orig_shape[0])
        if scope == "replace" and exist:
            stat["replaced"] += 1
            boxes = []
        else:
            boxes = list(exist)
        kept = [(b["x1"], b["y1"], b["x2"], b["y2"]) for b in boxes]
        for b in res.boxes:
            cid = int(b.cls[0])
            cname = names.get(cid, str(cid))
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            cb = clamp_box([x1, y1, x2, y2], w, h)
            if not cb:
                continue
            # 和已有框（或这一轮已经加进去的框）重叠太多就跳过，避免重复标注
            if any(_iou_xyxy(cb, kb) >= float(dedup_iou) for kb in kept):
                stat["overlap"] += 1
                continue
            kept.append(cb)
            if generic and 0 <= cid < len(classes):
                cls = cid
            elif cname in name_to_cls:
                cls = name_to_cls[cname]
            else:
                cls = len(classes)
                base = os.path.join(folder, WORK_DIR)
                os.makedirs(base, exist_ok=True)
                with atomic_json(os.path.join(base, "classes.json")) as f:
                    json.dump(classes + [cname], f, ensure_ascii=False, indent=2)
                classes.append(cname)
                name_to_cls[cname] = cls
                log(f"新增类别 {cls}：{cname}")
            boxes.append({"cls": cls, **dict(zip(("x1", "y1", "x2", "y2"), cb))})
            stat["boxes"] += 1

        os.makedirs(os.path.dirname(jp), exist_ok=True)
        with atomic_json(jp) as f:
            json.dump({"image": os.path.basename(p), "width": w, "height": h,
                       "boxes": boxes}, f, ensure_ascii=False)
        stat["images"] += 1

    msg = ("预标完成：处理 %d 张，新增 %d 个框，重叠跳过 %d 个"
           % (stat["images"], stat["boxes"], stat["overlap"]))
    if scope == "empty":
        msg += "，跳过（已有标注）%d 张" % stat["skipped"]
    if scope == "replace":
        msg += "，覆盖 %d 张的原有标注" % stat["replaced"]
    msg += "，失败 %d 张" % stat["failed"]
    log(msg)
    return stat


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------

class SpecBox(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"{APP} {VERSION} — 频谱图矩形框标注")
        self.geometry("1400x820")
        self.minsize(900, 600)

        self.folder = None
        self.images = []          # 全部图片
        self.view_images = []     # 过滤后的可见列表
        self.idx = -1
        self.img = None           # PIL RGB
        self.img_path = None
        self.W = self.H = 0

        self.classes = []
        self.cur_cls = -1
        self.cls_colors = {}      # 类别名 -> 自定义颜色
        self._class_prompted = False
        self.boxes = []           # [{"cls":int,"x1":..,"y1":..,"x2":..,"y2":..}]
        self.sel = -1
        self.history = []
        self.dirty = False

        self.zoom = 1.0
        self.vx = 0.0             # 视口左上角（图像坐标，整数）
        self.vy = 0.0

        self.mode = None          # new / move / resize / pan
        self.drag_from = None
        self.drag_box = None
        self.tmp_id = None

        self.sam = None
        self.sam_on = tk.BooleanVar(value=False)
        self.sam_path = tk.StringVar(value="sam2.1_t.pt")
        self.tol = tk.IntVar(value=25)
        self.only_unlabeled = tk.BooleanVar(value=False)
        self.sort_mode = tk.StringVar(value="名称 ↑")
        self.filter_mode = tk.StringVar(value="全部")
        self._cnt_cache = {}         # (json路径, mtime) -> 框数
        # 魔术棒模式默认关闭：默认就是拖框标注
        self.wand_on = tk.BooleanVar(value=False)
        self.pending = None          # 加选/减选会话：{"pos":[], "neg":[], "bbox":..}
        self.hover_idx = -1            # 鼠标当前悬停的框（-1 表示没有）
        self._click_deselect = False  # 单击空白只取消选中，不触发预测
        self.clip_box = None         # 复制下来的框（像素坐标，跨图保留）
        self.paste_armed = False     # 复制后等待"点击放置"
        self._suppress_select = False
        self.gray = None
        self._last_hover = 0.0

        self._build_ui()
        self._bind_keys()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(120, self._first_render)

    # ---------------- UI ----------------
    def _build_menu(self):
        m = tk.Menu(self)
        self.config(menu=m)

        f = tk.Menu(m, tearoff=0)
        f.add_command(label="打开文件夹…", command=self.open_folder)
        f.add_separator()
        f.add_command(label="导出（当前文件夹）…", command=self.export_dialog)
        f.add_command(label="合并导出（多个文件夹）…", command=self.open_merge_dialog)
        f.add_separator()
        f.add_command(label="保存当前图    Ctrl+S", command=self.save_current)
        f.add_command(label="退出", command=self.on_close)
        m.add_cascade(label="文件", menu=f)

        a = tk.Menu(m, tearoff=0)
        a.add_command(label="类别管理…", command=self.manage_classes)
        a.add_separator()
        a.add_command(label="清空本图标签", command=self.clear_image_boxes)
        a.add_command(label="批量清空选中图的标签…", command=self.batch_clear_labels)
        a.add_separator()
        a.add_command(label="导入 ISAT…", command=self.import_isat)
        a.add_command(label="导入 YOLO-HBB…", command=self.import_yolo)
        a.add_separator()
        a.add_command(label="训练…", command=self.open_train_dialog)
        a.add_command(label="预标…", command=self.open_prelabel_dialog)
        m.add_cascade(label="标注", menu=a)

        t = tk.Menu(m, tearoff=0)
        t.add_command(label="下载模型（YOLO / SAM）…", command=self.open_model_dialog)
        m.add_cascade(label="工具", menu=t)

        h = tk.Menu(m, tearoff=0)
        h.add_command(label="操作说明与快捷键", command=self.open_help)
        h.add_command(label="关于", command=self.show_about)
        m.add_cascade(label="帮助", menu=h)

    def show_about(self):
        messagebox.showinfo(
            "关于",
            "%s %s\n\n频谱图矩形框标注 / YOLO 训练 / 批量预标\n"
            "数据与模型全部在本机，不联网（下载模型时除外）。\n\n"
            "工作区：%s" % (APP, VERSION, self.folder or "（还没打开文件夹）"))

    def open_help(self):
        win = tk.Toplevel(self)
        win.title("操作说明与快捷键")
        win.geometry("760x700")
        win.transient(self)

        txt = tk.Text(win, wrap="word", padx=14, pady=12,
                      font=("Microsoft YaHei UI", 10))
        sb = ttk.Scrollbar(win, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        txt.pack(fill="both", expand=True)

        txt.tag_configure("h", font=("Microsoft YaHei UI", 11, "bold"),
                          foreground="#0a5", spacing1=10, spacing3=4)
        txt.tag_configure("k", font=("Consolas", 10), foreground="#b35900")
        txt.tag_configure("note", foreground="#666")

        def H(s):
            txt.insert("end", s + "\n", "h")

        def P(s, tag=None):
            txt.insert("end", s + "\n", tag)

        H("先建类别")
        P("第一次用还没有任何类别。点工具栏「类别」→ 输入名字 → 新增。")
        P("每个类别可以「改颜色」，框和标签就用这个颜色画。")
        P("没建类别时画框会被拦下，并自动弹出类别管理。")
        P("")

        H("三种画框方式")
        P("1. 拖框（默认）：按住左键拖出矩形，松手即成。")
        P("2. 魔术棒：勾「魔术棒」或按 W，单击信号块直接出框。")
        P("3. 按住 Shift：点框外加选、点框内减选，松开 Shift 落框。")
        P("")

        H("瞄准与对齐")
        P("移动鼠标时，会有两条虚线从光标延伸到图的边缘，方便和信号块对齐。")
        P("选中一个框后：框线加粗，四角和四边中点出现白点，拖白点就能拉伸/收缩；")
        P("拖边中点只动那一条边，拖角点是两边一起动。")
        P("")
        P("鼠标划到已有框上：那个框的线会加粗一点，状态栏显示是第几框。")
        P("光标也随位置变化：空白处=十字，框内=手型，白点上=箭头，中键/右键拖动=四向箭头。")
        P("")

        H("取消选中不会误建框")
        P("选中一个框后，按 Enter 或点一下空白处，都只取消选中，不会触发预测、不会新建框。")
        P("取消之后再去点信号块，才正常出框。空白处按住拖动仍然可以手画框。")
        P("")

        H("防误标：落框后不会自动选中")
        P("落框后这个框是「未选中」状态，此时按数字键切类别只影响下一个框，")
        P("不会改掉刚标好的。要修改某个框，先点中它（出现选中高亮），")
        P("再按数字键或拖动它。")
        P("")

        H("快捷键")
        for k, v in [
            ("A / D、← / →", "上一张 / 下一张"),
            ("W", "开关魔术棒"),
            ("按住 Shift + 左键", "加选（框外）/ 减选（框内），松开落框"),
            ("Enter", "确认预览框（Shift 事件丢了时备用）"),
            ("Esc", "取消加选/减选、取消待粘贴"),
            ("Ctrl+C", "复制选中的框（跨图保留）"),
            ("Ctrl+V", "粘贴到原坐标"),
            ("Ctrl+Z", "撤销"),
            ("Ctrl+S", "保存当前图"),
            ("Ctrl+E", "导出"),
            ("1 – 9", "切换类别（有选中框时改该框，否则只改下一次）"),
            ("Delete", "删除选中的框"),
            ("F", "适应窗口"),
            ("滚轮", "以光标为中心缩放"),
            ("右键/中键拖动", "平移画布"),
            ("拖框内部 / 四角", "移动 / 改大小"),
        ]:
            txt.insert("end", "  %-18s" % k, "k")
            txt.insert("end", "%s\n" % v)
        P("")

        H("左侧列表")
        P("搜索框：输入文件名片段实时过滤，Enter 跳第一个，Esc 清空，Ctrl+F 聚焦。")
        P("排序：名称升/降、标注数多→少、少→多（默认名称升序）。")
        P("显示：全部 / 已标注 / 未标注（默认全部），可以和搜索叠加。")
        P("")

        H("一键清空本图")
        P("右侧面板「清空本图标签」：点了直接清空，不再二次确认（Ctrl+Z 可撤销）。")
        P("左侧列表按住 Ctrl/Shift 多选图片，点「批量清空选中图的标签」可以一次清掉多张；")
        P("批量清空会直接写盘、不能撤销，所以会弹一次确认框。")
        P("")

        H("复制粘贴")
        P("点中一个框 → Ctrl+C → 再 Ctrl+V 贴回原位；或直接左键点一下，")
        P("框会以点击点为中心贴上去，大小不变。跨图、跨文件夹都有效。")
        P("")

        H("训练")
        P("工具栏「训练」：自动按类别分层划分训练/验证集，可预览具体是哪些文件。")
        P("穷的时候先跑 10 轮看 mAP 有没有涨，再挂长跑。有 GPU 会明显快很多。")
        P("")

        H("预标")
        P("工具栏「预标」：可选只标当前这张，或整个文件夹。")
        P("范围三种：只补空图 / 追加（重叠自动跳过）/ 替换（清掉旧框重写）。")
        P("")

        H("数据保存在哪")
        P("标注存在图片目录下的 _specbox\\labels\\*.json，是这个工程的唯一原件。")
        P("导出的 labels\\*.txt 是给训练框架用的派生文件，删了可以重新导。")
        P("", "note")

        txt.configure(state="disabled")
        ttk.Button(win, text="关闭", command=win.destroy).pack(pady=8)

    def open_model_dialog(self):
        win = tk.Toplevel(self)
        win.title("下载模型")
        win.geometry("820x560")
        win.transient(self)

        ttk.Label(win, text="权重会下载到程序目录：%s" % _app_dir(),
                  foreground="#666").pack(anchor="w", padx=12, pady=(10, 4))

        cols = ("grp", "name", "size", "desc", "st")
        heads = ("类别", "文件", "体积", "说明", "状态")
        widths = (90, 150, 80, 300, 90)
        tv = ttk.Treeview(win, columns=cols, show="headings", height=13)
        for c, h, w in zip(cols, heads, widths):
            tv.heading(c, text=h)
            tv.column(c, width=w, anchor="w")
        tv.pack(fill="both", expand=True, padx=12)

        def refresh():
            tv.delete(*tv.get_children())
            for grp, name, size, desc in MODEL_CATALOG:
                path = os.path.join(_app_dir(), name)
                ok = os.path.isfile(path) and os.path.getsize(path) > 1024 * 1024
                st = "已下载" if ok else "未下载"
                if ok:
                    size = "%.1f MB" % (os.path.getsize(path) / 1e6)
                tv.insert("", "end", values=(grp, name, size, desc, st))

        refresh()

        bar = ttk.Frame(win, padding=(12, 8))
        bar.pack(fill="x")
        pb = ttk.Progressbar(bar, mode="determinate", maximum=100)
        pb.pack(fill="x", pady=(0, 6))
        row = ttk.Frame(bar)
        row.pack(fill="x")
        lbl = ttk.Label(row, text="")
        lbl.pack(side="left")

        q = queue.Queue()
        state = {"run": False, "stop": False}

        def poll():
            try:
                while True:
                    kind, payload = q.get_nowait()
                    if kind == "prog":
                        pb["value"] = payload
                    elif kind == "text":
                        lbl.config(text=payload)
                    elif kind == "row":
                        refresh()
                    elif kind == "done":
                        state["run"] = False
                        b_go.config(state="normal")
                        b_all.config(state="normal")
                        pb["value"] = 100
                        lbl.config(text="下载完成" if not payload else payload)
            except queue.Empty:
                pass
            except tk.TclError:
                return
            try:
                if win.winfo_exists():
                    win.after(120, poll)
            except tk.TclError:
                pass

        def do_download(names):
            if state["run"] or not names:
                return
            state["run"] = True
            state["stop"] = False
            b_go.config(state="disabled")
            b_all.config(state="disabled")
            pb["value"] = 0

            def worker():
                try:
                    for i, nm in enumerate(names):
                        if state["stop"]:
                            break
                        q.put(("text", "正在下载 %s (%d/%d)…" % (nm, i + 1, len(names))))
                        download_model(
                            nm, _app_dir(),
                            on_progress=lambda p, d, t: q.put(("prog", p)),
                            should_stop=lambda: state["stop"])
                        q.put(("row", None))
                    q.put(("done", ""))
                except KeyboardInterrupt:
                    q.put(("done", "已取消"))
                except Exception as e:
                    q.put(("done", "失败：%s" % e))

            threading.Thread(target=worker, daemon=True).start()

        def sel_names():
            out = []
            for it in tv.selection():
                vals = tv.item(it, "values")
                if vals and vals[4] == "未下载":
                    out.append(vals[1])
            return out

        def all_missing():
            out = []
            for grp, name, size, desc in MODEL_CATALOG:
                p = os.path.join(_app_dir(), name)
                if not (os.path.isfile(p) and os.path.getsize(p) > 1024 * 1024):
                    out.append(name)
            return out

        b_go = ttk.Button(row, text="下载选中", command=lambda: do_download(sel_names()))
        b_go.pack(side="left")
        b_all = ttk.Button(row, text="下载全部缺失（体积大）",
                           command=lambda: ask_all())
        b_all.pack(side="left", padx=6)

        def ask_all():
            todo = all_missing()
            if not todo:
                messagebox.showinfo("都齐了", "所有模型都已经下载过了。")
                return
            if messagebox.askyesno("确认", "将下载 %d 个模型，合计可能几 GB，继续？" % len(todo)):
                do_download(todo)

        ttk.Button(row, text="刷新", command=refresh).pack(side="left", padx=6)
        ttk.Button(row, text="关闭", command=win.destroy).pack(side="right")

        win.after(120, poll)

    def _build_ui(self):
        self._build_menu()
        bar = ttk.Frame(self, padding=(6, 4))
        bar.pack(side="top", fill="x")

        ttk.Button(bar, text="打开", command=self.open_folder).pack(side="left")
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=6)
        ttk.Button(bar, text="◀ A", width=5, command=lambda: self.step(-1)).pack(side="left")
        ttk.Button(bar, text="D ▶", width=5, command=lambda: self.step(1)).pack(side="left")
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=6)

        ttk.Label(bar, text="类别").pack(side="left")
        self.cb_cls = ttk.Combobox(bar, state="readonly", width=12, values=self.classes)
        self.cb_cls.bind("<<ComboboxSelected>>", self._on_cls_combo)
        self.cb_cls.pack(side="left", padx=(2, 8))

        ttk.Label(bar, text="容差").pack(side="left")
        ttk.Scale(bar, from_=0, to=255, orient="horizontal", length=90,
                  variable=self.tol).pack(side="left", padx=(2, 0))
        self.tol_txt = tk.StringVar(value="25")
        self.tol.trace_add("write", lambda *_a: self.tol_txt.set(str(int(float(self.tol.get())))))
        ttk.Label(bar, textvariable=self.tol_txt, width=3, anchor="e").pack(side="left", padx=(0, 8))

        ttk.Checkbutton(bar, text="SAM", variable=self.sam_on,
                        command=self._toggle_sam).pack(side="left")
        ttk.Entry(bar, textvariable=self.sam_path, width=10).pack(side="left", padx=(2, 8))

        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=4)
        ttk.Checkbutton(bar, text="魔术棒", variable=self.wand_on,
                        command=self._toggle_wand).pack(side="left")
        ttk.Label(bar, text="  Shift=加/减选", foreground="#666").pack(side="left", padx=(2, 8))

        ttk.Button(bar, text="训练", command=self.open_train_dialog).pack(side="right")
        ttk.Button(bar, text="预标", command=self.open_prelabel_dialog).pack(side="right", padx=4)
        ttk.Button(bar, text="导出", command=self.export_menu).pack(side="right")
        ttk.Button(bar, text="导入", command=self.import_menu).pack(side="right", padx=4)
        ttk.Button(bar, text="类别", command=self.manage_classes).pack(side="right")

        body = ttk.Frame(self)
        body.pack(side="top", fill="both", expand=True)

        # 左：文件列表
        left = ttk.Frame(body, width=260)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        self.lbl_files = ttk.Label(left, text="图片")
        self.lbl_files.pack(anchor="w", padx=6, pady=(4, 2))

        search_row = ttk.Frame(left)
        search_row.pack(fill="x", padx=4, pady=(0, 2))
        ttk.Label(search_row, text="🔍").pack(side="left")
        self.search_var = tk.StringVar()
        self.e_search = ttk.Entry(search_row, textvariable=self.search_var, width=20)
        self.e_search.pack(side="left", fill="x", expand=True, padx=(2, 2))
        self.e_search.bind("<Return>", lambda e: self._search_jump())
        self.e_search.bind("<Escape>", lambda e: self.clear_search())
        self.e_search.bind("<Down>", lambda e: (self._search_jump(1), "break")[1])
        self.e_search.bind("<Up>", lambda e: (self._search_jump(-1), "break")[1])
        ttk.Button(search_row, text="×", width=2,
                   command=self.clear_search).pack(side="left")
        self.search_var.trace_add("write", lambda *a: self.refresh_list())

        lb_wrap = ttk.Frame(left)
        lb_wrap.pack(fill="both", expand=True, padx=4, pady=4)
        self.lb_files = tk.Listbox(lb_wrap, activestyle="none", exportselection=False,
                                   selectmode="extended")
        self.sb_files = ttk.Scrollbar(lb_wrap, orient="vertical", command=self.lb_files.yview)
        self.lb_files.configure(yscrollcommand=self.sb_files.set)
        self.sb_files.pack(side="right", fill="y")
        self.lb_files.pack(side="left", fill="both", expand=True)
        self.lb_files.bind("<<ListboxSelect>>", self._on_file_select)
        self.lb_files.bind("<MouseWheel>", lambda e: self._wheel_list(self.lb_files, e))
        self.lb_files.bind("<Button-4>", lambda e: self.lb_files.yview_scroll(-3, "units"))
        self.lb_files.bind("<Button-5>", lambda e: self.lb_files.yview_scroll(3, "units"))
        ttk.Button(left, text="批量清空选中图的标签",
                   command=self.batch_clear_labels).pack(fill="x", padx=4, pady=(0, 4))
        self.sb_files.bind("<MouseWheel>", lambda e: self._wheel_list(self.lb_files, e))

        self.lb_files.bind("<Control-f>", lambda e: (self.e_search.focus_set(), "break")[1])
        self.bind("<Control-f>", lambda e: self.e_search.focus_set())

        opt_row = ttk.Frame(left)
        opt_row.pack(fill="x", padx=4, pady=(0, 2))
        ttk.Label(opt_row, text="排序").pack(side="left")
        cb_sort = ttk.Combobox(opt_row, textvariable=self.sort_mode, state="readonly",
                               width=9, values=["名称 ↑", "名称 ↓", "标注数 ↓", "标注数 ↑"])
        cb_sort.pack(side="left", padx=(2, 6))
        cb_sort.bind("<<ComboboxSelected>>", lambda e: self.refresh_list())
        ttk.Label(opt_row, text="显示").pack(side="left")
        cb_filter = ttk.Combobox(opt_row, textvariable=self.filter_mode, state="readonly",
                                 width=7, values=["全部", "已标注", "未标注"])
        cb_filter.pack(side="left", padx=2)
        cb_filter.bind("<<ComboboxSelected>>", lambda e: self.refresh_list())

        # 中：画布
        mid = ttk.Frame(body)
        mid.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(mid, bg="#1b1b1b", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.img_item = self.canvas.create_image(0, 0, anchor="nw")

        # 右：框列表
        right = ttk.Frame(body, width=250)
        right.pack(side="left", fill="y")
        right.pack_propagate(False)
        ttk.Label(right, text="当前图片的框").pack(anchor="w", padx=6, pady=(4, 2))
        box_wrap = ttk.Frame(right)
        box_wrap.pack(fill="both", expand=True, padx=4, pady=4)
        self.lb_boxes = tk.Listbox(box_wrap, activestyle="none", exportselection=False)
        self.sb_boxes = ttk.Scrollbar(box_wrap, orient="vertical", command=self.lb_boxes.yview)
        self.lb_boxes.configure(yscrollcommand=self.sb_boxes.set)
        self.sb_boxes.pack(side="right", fill="y")
        self.lb_boxes.pack(side="left", fill="both", expand=True)
        self.lb_boxes.bind("<<ListboxSelect>>", self._on_box_select)
        self.lb_boxes.bind("<MouseWheel>", lambda e: self._wheel_list(self.lb_boxes, e))
        ttk.Button(right, text="删除选中 (Del)", command=self.delete_selected).pack(fill="x", padx=4, pady=(0, 4))
        ttk.Button(right, text="清空本图标签", command=self.clear_image_boxes).pack(fill="x", padx=4, pady=(0, 4))
        ttk.Button(right, text="撤销 (Ctrl+Z)", command=self.undo).pack(fill="x", padx=4, pady=(0, 6))

        self.status = tk.StringVar(value="打开一个图片文件夹开始")
        ttk.Label(self, textvariable=self.status, anchor="w", relief="sunken",
                  padding=(6, 3)).pack(side="bottom", fill="x")
        self._sync_class_ui()

        self.canvas.bind("<Configure>", lambda e: self.render())
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_motion)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<ButtonPress-2>", self._pan_start)
        self.canvas.bind("<B2-Motion>", self._pan_move)
        self.canvas.bind("<ButtonRelease-2>", self._pan_end)
        self.canvas.bind("<ButtonPress-3>", self._pan_start)
        self.canvas.bind("<B3-Motion>", self._pan_move)
        self.canvas.bind("<ButtonRelease-3>", self._pan_end)
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<Motion>", self.on_hover)
        self.canvas.bind("<Leave>", lambda e: self._clear_guides())

    def _bind_keys(self):
        self.bind("<Key-a>", lambda e: None if self._typing() else self.step(-1))
        self.bind("<Key-d>", lambda e: None if self._typing() else self.step(1))
        self.bind("<Key-A>", lambda e: None if self._typing() else self.step(-1))
        self.bind("<Key-D>", lambda e: None if self._typing() else self.step(1))
        self.bind("<Left>", lambda e: None if self._typing() else self.step(-1))
        self.bind("<Right>", lambda e: None if self._typing() else self.step(1))
        self.bind("<Delete>", lambda e: None if self._typing() else self.delete_selected())
        self.bind("<Control-z>", lambda e: None if self._typing() else self.undo())
        self.bind("<Control-s>", lambda e: self.save_current())
        self.bind("<Control-e>", lambda e: self.export_dialog())
        self.bind("<Control-c>", lambda e: None if self._typing() else self.copy_selected())
        self.bind("<Control-C>", lambda e: None if self._typing() else self.copy_selected())
        self.bind("<Control-v>", lambda e: None if self._typing() else self.paste_original())
        self.bind("<Control-V>", lambda e: None if self._typing() else self.paste_original())
        self.bind("<Key-f>", lambda e: None if self._typing() else self.fit())
        self.bind("<Key-F>", lambda e: None if self._typing() else self.fit())
        self.bind("<Key-w>", lambda e: None if self._typing() else self.toggle_wand())
        self.bind("<Key-W>", lambda e: None if self._typing() else self.toggle_wand())
        self.bind("<KeyRelease-Shift_L>", self.on_shift_up)
        self.bind("<KeyRelease-Shift_R>", self.on_shift_up)
        self.bind("<Return>", lambda e: None if self._typing() else self.commit_pending())
        self.bind("<KP_Enter>", lambda e: None if self._typing() else self.commit_pending())
        self.bind("<Escape>", lambda e: None if self._typing() else self.on_escape())
        for i in range(9):
            self.bind(str(i + 1), lambda e, k=i: None if self._typing() else self.set_class(k))

    def on_escape(self):
        self.paste_armed = False
        if self.pending:
            self.cancel_pending()
        else:
            self.status.set("已取消")

    def _typing(self):
        """焦点在输入框里时，不要抢单键快捷键。"""
        try:
            w = self.focus_get()
            return w is not None and w.winfo_class() in ("Entry", "TEntry", "TCombobox", "Text")
        except Exception:
            return False

    def _first_render(self):
        self.canvas.focus_set()

    # ---------------- 数据 ----------------
    def open_folder(self):
        d = filedialog.askdirectory(title="选择频谱图文件夹")
        if d:
            self.open_path(d)

    def open_path(self, d):
        self.folder = d
        self.images = list_images(d)
        if not self.images:
            messagebox.showwarning("没有图片", "这个目录里没有找到图片文件。")
            return
        self._auto_import_yolo(d)
        self._load_classes()
        self.refresh_list()
        self.select_idx(0)

    def _has_native_labels(self):
        base = self._work_base()
        if not base:
            return False
        lab = os.path.join(base, "labels")
        if not os.path.isdir(lab):
            return False
        for _r, _d, fs in os.walk(lab):
            if any(f.endswith(".json") for f in fs):
                return True
        return False

    def _auto_import_yolo(self, d):
        """打开目录时：如果发现标准 YOLO 标签、又没有自己的工程，就转成可编辑工程。"""
        if self._has_native_labels():
            return
        mapping = scan_yolo_dataset(d, self.images)
        if len(mapping) < 2:
            return

        names = detect_yolo_names(d)
        n_lab = len(mapping)
        tip = ("这个目录里有 YOLO 格式的标签文件。\n\n"
               "图片 %d 张，其中 %d 张能找到配套的 .txt%s\n\n"
               "要把它们导入成标注工程吗？\n"
               "· 会在此目录创建 _specbox\\labels（存转换后的标注）\n"
               "· 原有的 labels\\*.txt 一个字节都不会动\n"
               "· 导入后可以正常拖框、改类、预标、重新导出\n\n"
               "选「否」就只打开图片，不显示框。"
               % (len(self.images), n_lab,
                  ("（%d 个类别）" % len(names)) if names else "（没找到 classes.txt / data.yaml）"))
        if not messagebox.askyesno("检测到 YOLO 标签", tip):
            return

        self.config(cursor="watch")
        self.status.set("正在把 YOLO 标签转换成标注工程…")
        self.update_idletasks()
        try:
            classes, stat = import_yolo_project(
                d, self.images,
                log=lambda m: self.status.set(m),
                on_progress=lambda k, t: self.status.set("转换中 %d/%d…" % (k, t)))
        except Exception as e:
            self.config(cursor="")
            messagebox.showerror("导入失败", "%s\n\n%s" % (e, traceback.format_exc()))
            return
        self.config(cursor="")
        self.classes = classes
        self._sync_class_ui()
        msg = "已导入 %d 张图、%d 个框、%d 个类别" % (
            stat["images"], stat["boxes"], len(classes))
        if stat["empty"]:
            msg += "\n（%d 张 txt 里没有框，按空图处理）" % stat["empty"]
        if stat["poly"]:
            msg += "\n（%d 个多边形已取外接框）" % stat["poly"]
        if stat["bad"]:
            msg += "\n（%d 行格式异常，已跳过）" % stat["bad"]
        messagebox.showinfo("导入完成", msg + "\n\n原 labels\\*.txt 没有被修改。")

    def _work_base(self):
        if not self.folder:
            return None
        return os.path.join(self.folder, WORK_DIR)

    def _load_classes(self):
        base = self._work_base()
        p = os.path.join(base, "classes.json") if base else None
        if p and os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list) and data:
                    self.classes = [str(x) for x in data]
            except Exception:
                pass
        self.cur_cls = min(self.cur_cls, len(self.classes) - 1)
        self._sync_class_ui()
        self._load_colors()

    def _save_classes(self):
        base = self._work_base()
        if not base:
            return
        os.makedirs(base, exist_ok=True)
        with atomic_json(os.path.join(base, "classes.json")) as f:
            json.dump(self.classes, f, ensure_ascii=False, indent=2)

    # ---- 类别颜色 ----
    def _load_colors(self):
        self.cls_colors = {}
        base = self._work_base()
        p = os.path.join(base, "colors.json") if base else None
        if p and os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    d = json.load(f)
                if isinstance(d, dict):
                    self.cls_colors = {str(k): str(v) for k, v in d.items()}
            except Exception:
                pass

    def _save_colors(self):
        base = self._work_base()
        if not base:
            return
        os.makedirs(base, exist_ok=True)
        with atomic_json(os.path.join(base, "colors.json")) as f:
            json.dump(self.cls_colors, f, ensure_ascii=False, indent=2)

    def cls_color(self, k):
        """某个类别该用什么颜色：自定义优先，否则用调色板。"""
        if 0 <= k < len(self.classes):
            c = self.cls_colors.get(self.classes[k])
            if c:
                return c
        return PALETTE[k % len(PALETTE)]

    def _sync_class_ui(self):
        """类别列表变化时同步下拉框；没有类别时显示占位文字。"""
        self.cb_cls["values"] = self.classes
        if not self.classes:
            self.cur_cls = -1
            try:
                self.cb_cls.set("（未建类别）")
            except Exception:
                pass
            return
        if self.cur_cls < 0 or self.cur_cls >= len(self.classes):
            self.cur_cls = 0
        self.cb_cls.current(self.cur_cls)

    def _on_cls_combo(self, _e=None):
        k = self.cb_cls.current()
        if k < 0:
            return
        self.cur_cls = k
        if self.sel >= 0 and self.sel < len(self.boxes):
            self.push_history()
            self.boxes[self.sel]["cls"] = self.cur_cls
            self.dirty = True
            self.refresh_boxes()

    def ensure_class(self):
        """画框前确认已经有类别；没有就提示并打开类别管理。"""
        if self.classes:
            return True
        self.status.set("还没有类别：先点工具栏「类别」新建一个，再画框")
        if not self._class_prompted:
            self._class_prompted = True
            self.manage_classes()
        return False

    def set_class(self, k):
        if k < len(self.classes):
            self.cur_cls = k
            self._sync_class_ui()
            if self.sel >= 0 and self.sel < len(self.boxes):
                self.push_history()
                self.boxes[self.sel]["cls"] = k
                self.dirty = True
                self.refresh_boxes()

    def _box_count(self, p):
        """某张图有几个框（带 mtime 缓存，避免列表刷新时反复读 json）。"""
        if p == self.img_path and self.dirty:
            return len(self.boxes)
        jp = work_paths(self.folder, p)
        try:
            mt = os.path.getmtime(jp)
        except OSError:
            return 0
        key = (jp, mt)
        c = self._cnt_cache.get(key)
        if c is None:
            try:
                with open(jp, "r", encoding="utf-8") as f:
                    c = len(json.load(f).get("boxes", []))
            except Exception:
                c = 0
            if len(self._cnt_cache) > 50000:
                self._cnt_cache.clear()
            self._cnt_cache[key] = c
        return c

    def refresh_list(self):
        prev = self.img_path
        needle = ""
        try:
            needle = self.search_var.get().strip().lower()
        except Exception:
            needle = ""
        mode = self.filter_mode.get()
        order = self.sort_mode.get()

        items = []                                  # (path, 框数)
        for p in self.images:
            if needle and needle not in os.path.basename(p).lower():
                continue
            n = self._box_count(p)
            if mode == "已标注" and n <= 0:
                continue
            if mode == "未标注" and n > 0:
                continue
            items.append((p, n))

        base = lambda it: os.path.basename(it[0]).lower()
        if order == "名称 ↓":
            items.sort(key=base, reverse=True)
        elif order == "标注数 ↓":
            items.sort(key=lambda it: (-it[1], base(it)))
        elif order == "标注数 ↑":
            items.sort(key=lambda it: (it[1], base(it)))
        else:
            items.sort(key=base)

        self.view_images = [p for p, _ in items]
        counts = {p: n for p, n in items}

        self._suppress_select = True
        try:
            self.lb_files.delete(0, "end")
            for p in self.view_images:
                c = counts.get(p, 0)
                n = f"  [{c}]" if c else ""
                self.lb_files.insert("end", "  " + os.path.basename(p) + n)
        finally:
            self._suppress_select = False
        try:
            txt = "图片  共 %d" % len(self.images)
            if needle or mode != "全部":
                txt = "图片  匹配 %d / 共 %d" % (len(self.view_images), len(self.images))
            self.lbl_files.config(text=txt)
        except Exception:
            pass
        if prev in self.view_images:
            i = self.view_images.index(prev)
            if self.img_path == prev and self.img is not None:
                # 当前图还在筛选结果里：只同步列表选中，不重新解码图片
                self.idx = i
                self._suppress_select = True
                try:
                    self.lb_files.selection_clear(0, "end")
                    self.lb_files.selection_set(i)
                    self.lb_files.see(i)
                finally:
                    self._suppress_select = False
            else:
                self.select_idx(i)
        elif self.view_images:
            self.select_idx(0)
        else:
            self.idx = -1
            self.status.set("当前过滤条件下没有图片")

    def _on_file_select(self, _e=None):
        if self._suppress_select:
            return
        s = self.lb_files.curselection()
        if not s:
            return
        if len(s) > 1:
            # 多选状态（Ctrl/Shift）：只切换显示哪张，不重置已选范围
            self.select_idx(s[0], keep_selection=True)
            self.status.set("已选中 %d 张图（Ctrl/Shift 多选）｜ 可批量清空标签" % len(s))
        else:
            self.select_idx(s[0])

    def _wheel_list(self, lb, e):
        """列表用滚轮上下翻。"""
        try:
            delta = int(getattr(e, "delta", 0) or 0)
        except Exception:
            delta = 0
        lb.yview_scroll(-3 if delta > 0 else 3, "units")
        return "break"

    def clear_search(self):
        try:
            self.search_var.set("")
        except Exception:
            pass
        self.canvas.focus_set()

    def _search_jump(self, d=0):
        """Enter 跳到第一个匹配；↑↓ 在匹配项之间移动。"""
        if not self.view_images:
            self.status.set("没有匹配的图片")
            return
        if d:
            self.step(d)
        else:
            self.select_idx(0)
        self.canvas.focus_set()

    def select_idx(self, i, keep_selection=False):
        if not (0 <= i < len(self.view_images)):
            return
        if self.dirty:
            self.save_current()
        self.idx = i
        self._suppress_select = True
        try:
            if not keep_selection:
                self.lb_files.selection_clear(0, "end")
                self.lb_files.selection_set(i)
                self.lb_files.see(i)
        finally:
            self._suppress_select = False
        self.load_image(self.view_images[i])

    def step(self, d):
        if not self.view_images:
            return
        self.select_idx(max(0, min(len(self.view_images) - 1, self.idx + d)))

    def load_image(self, path):
        self.img_path = path
        try:
            im = Image.open(path)
            im = im.convert("RGB")
        except Exception as e:
            messagebox.showerror("打开失败", f"{path}\n{e}")
            return
        self.pending = None          # 换图时丢弃未确认的加选/减选会话
        self.hover_idx = -1
        self.canvas.delete("guide")
        self.canvas.delete("guide")
        self.img = im
        self.W, self.H = im.size
        # 灰度数组缓存一次，魔术棒每次点击直接复用，省掉重复 convert/histogram
        self.gray = np.array(im.convert("L"))
        # 背景灰度基准（抽样求中位数，很快）：用来一眼识别"点在背景上"
        self.bg_level = int(np.median(self.gray[::4, ::4]))
        self.boxes = []
        self.sel = -1
        self.dirty = False
        self.history = []
        jp = work_paths(self.folder, path)
        if os.path.isfile(jp):
            try:
                with open(jp, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for b in data.get("boxes", []):
                    cb = clamp_box([b["x1"], b["y1"], b["x2"], b["y2"]], self.W, self.H)
                    if cb:
                        self.boxes.append({"cls": int(b.get("cls", 0)), **dict(zip(("x1", "y1", "x2", "y2"), cb))})
            except Exception as exc:
                self.boxes = []
                self.img_path = None
                messagebox.showerror("标注读取失败", f"{jp} 无法读取，已禁止保存此图。{exc}")
        self.fit()
        self.refresh_boxes()
        self.refresh_list_marks()
        self.status.set(f"{os.path.basename(path)}   {self.W}×{self.H}   框 {len(self.boxes)}")

    def refresh_list_marks(self):
        i = self.idx
        if 0 <= i < self.lb_files.size():
            base = os.path.basename(self.img_path)
            self._suppress_select = True
            try:
                self.lb_files.delete(i)
                self.lb_files.insert(i, f"  {base}  [{len(self.boxes)}]" if self.boxes else f"  {base}")
                self.lb_files.selection_set(i)
            finally:
                self._suppress_select = False

    # ---------------- 存取 ----------------
    def push_history(self):
        self.history.append(json.loads(json.dumps(self.boxes)))
        if len(self.history) > 60:
            self.history.pop(0)

    def undo(self):
        if not self.history:
            return
        self.boxes = self.history.pop()
        self.sel = -1
        self.dirty = True
        self.refresh_boxes()

    def clear_image_boxes(self):
        """一键清空当前图的全部标签（可撤销，不再二次确认）。"""
        if not self.img:
            self.status.set("还没有打开图片")
            return
        if not self.boxes:
            self.status.set("当前图本来就没有框")
            return
        n = len(self.boxes)
        self.push_history()
        self.boxes = []
        self.sel = -1
        self.dirty = True
        self.refresh_boxes()
        self.refresh_list_marks()
        self.status.set("已清空本图 %d 个框 —— Ctrl+Z 可撤销" % n)

    def batch_clear_labels(self):
        """批量清空左侧选中图片的全部标签（直接写盘）。"""
        if not self.folder:
            self.status.set("还没有打开文件夹")
            return
        sel = self.lb_files.curselection()
        if not sel:
            messagebox.showinfo("先选图片",
                                "在左侧列表里按住 Ctrl 或 Shift 多选图片，再点这个按钮。")
            return
        paths = [self.view_images[i] for i in sel
                 if 0 <= i < len(self.view_images)]
        if not paths:
            return

        total = 0
        for p in paths:
            total += len(self.boxes) if (p == self.img_path and self.dirty) else self._box_count(p)
        if total == 0:
            self.status.set("选中的 %d 张图都没有标签" % len(paths))
            return
        if not messagebox.askyesno(
                "批量清空",
                "清空选中的 %d 张图的全部标签（共 %d 个框）？\n\n"
                "会立刻写入磁盘，不能 Ctrl+Z 撤销。" % (len(paths), total)):
            return

        if self.dirty:
            self.save_current()
        n_img = n_box = 0
        for p in paths:
            jp = work_paths(self.folder, p)
            if not os.path.isfile(jp):
                continue
            try:
                with open(jp, "r", encoding="utf-8") as f:
                    d = json.load(f)
            except Exception:
                continue
            boxes = d.get("boxes") or []
            if not boxes:
                continue
            n_box += len(boxes)
            n_img += 1
            d["boxes"] = []
            try:
                with atomic_json(jp) as f:
                    json.dump(d, f, ensure_ascii=False)
            except Exception:
                pass
            if p == self.img_path:
                self.boxes = []
                self.sel = -1
                self.history = []
        self.dirty = False
        self._cnt_cache.clear()
        self.refresh_boxes()
        self.refresh_list()
        self.status.set("已批量清空 %d 张图 / %d 个框（已写盘）" % (n_img, n_box))

    def save_current(self):
        if not self.img_path:
            return
        jp = work_paths(self.folder, self.img_path)
        os.makedirs(os.path.dirname(jp), exist_ok=True)
        data = {
            "image": os.path.basename(self.img_path),
            "width": self.W,
            "height": self.H,
            "boxes": self.boxes,
        }
        with atomic_json(jp) as f:
            json.dump(data, f, ensure_ascii=False)
        self.dirty = False

    def on_close(self):
        try:
            if self.dirty:
                self.save_current()
        except Exception as exc:
            messagebox.showerror("未关闭窗口", f"保存失败，请重试。{exc}")
            return
        self.destroy()

    # ---------------- 视图 ----------------
    def fit(self, _tries=0):
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if not self.img:
            return
        if cw < 50 or ch < 50:
            # 窗口还没布局好，稍后重试（最多 10 次，避免最小化时死循环）
            if _tries < 10:
                self.after(120, lambda: self.fit(_tries + 1))
            return
        self.zoom = min(cw / self.W, ch / self.H) * 0.98
        if self.zoom <= 0:
            self.zoom = 1.0
        self.vx = (self.W - cw / self.zoom) / 2.0
        self.vy = (self.H - ch / self.zoom) / 2.0
        self.render()

    def to_img(self, cx, cy):
        return cx / self.zoom + self.vx, cy / self.zoom + self.vy

    def to_canvas(self, ix, iy):
        return (ix - self.vx) * self.zoom, (iy - self.vy) * self.zoom

    def on_wheel(self, e):
        if not self.img:
            return
        cx, cy = self.canvas.canvasx(e.x), self.canvas.canvasy(e.y)
        ix, iy = self.to_img(cx, cy)
        f = 1.15 if e.delta > 0 else 1 / 1.15
        z = max(0.05, min(24.0, self.zoom * f))
        self.zoom = z
        self.vx = ix - cx / z
        self.vy = iy - cy / z
        self.render()

    def _pan_start(self, e):
        self.mode = "pan"
        self.drag_from = (e.x, e.y, self.vx, self.vy)
        self._set_cursor("fleur")

    def _pan_move(self, e):
        if self.mode != "pan" or not self.drag_from:
            return
        x0, y0, vx0, vy0 = self.drag_from
        self.vx = vx0 - (e.x - x0) / self.zoom
        self.vy = vy0 - (e.y - y0) / self.zoom
        self.render()

    def _pan_end(self, e):
        self.mode = None
        self.drag_from = None
        self.hover_idx = -1
        self._set_cursor(self._cursor_for(e.x, e.y))
        self.draw_boxes()

    def _set_cursor(self, name):
        try:
            if self.canvas.cget("cursor") != name:
                self.canvas.config(cursor=name)
        except Exception:
            pass

    def _cursor_for(self, cx, cy):
        """白点上是箭头，框内是手型，其余是十字。"""
        ix, iy = self.to_img(cx, cy)
        if self._handle(ix, iy):
            return "arrow"
        if self._hit(ix, iy) >= 0:
            return "hand2"
        return "crosshair"

    def render(self):
        if not self.img:
            return
        cw = max(2, self.canvas.winfo_width())
        ch = max(2, self.canvas.winfo_height())
        z = self.zoom
        x0 = int(math.floor(self.vx))
        y0 = int(math.floor(self.vy))
        bw = int(math.ceil(cw / z)) + 1
        bh = int(math.ceil(ch / z)) + 1
        x1 = min(self.W, x0 + bw)
        y1 = min(self.H, y0 + bh)
        x0 = max(0, min(x0, self.W - 1))
        y0 = max(0, min(y0, self.H - 1))
        if x1 <= x0 or y1 <= y0:
            return
        crop = self.img.crop((x0, y0, x1, y1))
        tw = max(1, int(round(crop.width * z)))
        th = max(1, int(round(crop.height * z)))
        resample = Image.Resampling.NEAREST if z >= 2 else Image.Resampling.BILINEAR
        disp = crop.resize((tw, th), resample)
        self.photo = ImageTk.PhotoImage(disp)
        dx, dy = (x0 - self.vx) * z, (y0 - self.vy) * z
        self.canvas.itemconfig(self.img_item, image=self.photo)
        self.canvas.coords(self.img_item, dx, dy)
        self.draw_boxes()

    def draw_boxes(self):
        self.canvas.delete("box")
        sel_rect_id = None
        for i, b in enumerate(self.boxes):
            color = self.cls_color(b["cls"])
            x1, y1 = self.to_canvas(b["x1"], b["y1"])
            x2, y2 = self.to_canvas(b["x2"], b["y2"])
            selected = (i == self.sel)
            hovered = (i == self.hover_idx)
            w = 3 if (hovered or selected) else 2
            rid = self.canvas.create_rectangle(x1, y1, x2, y2, outline=color,
                                               width=w, tags="box")
            if selected:
                sel_rect_id = (rid, x1, y1, x2, y2, color)
            name = self.classes[b["cls"]] if 0 <= b["cls"] < len(self.classes) else str(b["cls"])
            self.canvas.create_text(x1 + 2, y1 - 2, text=f"{i + 1} {name}", anchor="sw",
                                    fill=color, tags="box",
                                    font=("Microsoft YaHei UI", 9))
        # 选中框：8 个白色拖拽点（四角 + 四边中点）
        if sel_rect_id:
            rid, x1, y1, x2, y2, color = sel_rect_id
            self.canvas.itemconfig(rid, width=3)
            mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            for hx, hy in ((x1, y1), (x2, y1), (x1, y2), (x2, y2),
                           (mx, y1), (mx, y2), (x1, my), (x2, my)):
                self.canvas.create_oval(hx - 3.5, hy - 3.5, hx + 3.5, hy + 3.5,
                                        fill="#ffffff", outline=color, width=1,
                                        tags="box")
        self._draw_pending()

    def refresh_boxes(self):
        self.lb_boxes.delete(0, "end")
        for i, b in enumerate(self.boxes):
            name = self.classes[b["cls"]] if 0 <= b["cls"] < len(self.classes) else str(b["cls"])
            self.lb_boxes.insert("end", f"{i + 1:3d}  {name:10s} ({int(b['x1'])},{int(b['y1'])})-({int(b['x2'])},{int(b['y2'])})")
        if 0 <= self.sel < len(self.boxes):
            self.lb_boxes.selection_set(self.sel)
        self.draw_boxes()
        if self.img_path and self.pending is None:
            self.status.set(f"{os.path.basename(self.img_path)}   {self.W}×{self.H}   框 {len(self.boxes)}   缩放 {self.zoom:.2f}×")

    # ---------------- 交互 ----------------
    def _hit(self, ix, iy):
        for i in range(len(self.boxes) - 1, -1, -1):
            b = self.boxes[i]
            if b["x1"] <= ix <= b["x2"] and b["y1"] <= iy <= b["y2"]:
                return i
        return -1

    def _handle(self, ix, iy):
        """选中框上的 8 个拖拽点：四角 + 四边中点。"""
        if self.sel < 0:
            return None
        b = self.boxes[self.sel]
        r = 8 / self.zoom
        mx, my = (b["x1"] + b["x2"]) / 2.0, (b["y1"] + b["y2"]) / 2.0
        pts = [("nw", b["x1"], b["y1"]), ("ne", b["x2"], b["y1"]),
               ("sw", b["x1"], b["y2"]), ("se", b["x2"], b["y2"]),
               ("n", mx, b["y1"]), ("s", mx, b["y2"]),
               ("w", b["x1"], my), ("e", b["x2"], my)]
        for k, px, py in pts:
            if abs(ix - px) <= r and abs(iy - py) <= r:
                return k
        return None

    def on_press(self, e):
        if not self.img:
            return
        self.canvas.focus_set()
        ix, iy = self.to_img(e.x, e.y)

        # 复制后处于"点击放置"状态：点哪里就把框贴哪里（尺寸不变）
        if self.paste_armed and self.clip_box:
            self.paste_at(ix, iy)
            return

        shift = bool(e.state & 0x0001)

        # 已经松开 Shift 却还留着预览框（比如在窗口外松手），先落框
        if self.pending and not shift:
            self.commit_pending()

        # 按住 Shift：加选/减选。点框外加选，点框内减选，松开 Shift 落框
        if shift:
            if self.pending is None:
                self.start_refine(ix, iy)
            else:
                bb = self.pending.get("bbox")
                inside = bool(bb) and bb[0] <= ix <= bb[2] and bb[1] <= iy <= bb[3]
                self.wand_click(ix, iy, negative=inside)
            return

        h = self._handle(ix, iy)
        if h:
            self.push_history()
            self.mode = "resize"
            self._set_cursor("arrow")
            self.drag_from = (ix, iy, dict(self.boxes[self.sel]), h)
            return
        hit = self._hit(ix, iy)
        if hit >= 0:
            self.sel = hit
            self.refresh_boxes()
            self.push_history()
            self.mode = "move"
            self._set_cursor("fleur")
            self.drag_from = (ix, iy, dict(self.boxes[hit]), None)
            return
        self.mode = "new"
        self.drag_from = (ix, iy)
        # 有框被选中时点空白：只取消选中。单击不建框（拖动仍可手画）
        self._click_deselect = self.sel >= 0
        self.sel = -1
        self.draw_boxes()
        self._set_cursor(self._cursor_for(e.x, e.y))

    def on_motion(self, e):
        if not self.img or not self.mode:
            return
        ix, iy = self.to_img(e.x, e.y)
        if self.mode == "new" and self.drag_from:
            x0, y0 = self.drag_from
            if self.tmp_id:
                self.canvas.delete(self.tmp_id)
            c1 = self.to_canvas(x0, y0)
            c2 = self.to_canvas(ix, iy)
            self.tmp_id = self.canvas.create_rectangle(c1[0], c1[1], c2[0], c2[1],
                                                       outline="#ffffff", dash=(4, 2), tags="tmp")
        elif self.mode == "move" and self.drag_from:
            x0, y0, b0, _ = self.drag_from
            dx, dy = ix - x0, iy - y0
            nb = clamp_box([b0["x1"] + dx, b0["y1"] + dy, b0["x2"] + dx, b0["y2"] + dy], self.W, self.H)
            if nb:
                self.boxes[self.sel].update(dict(zip(("x1", "y1", "x2", "y2"), nb)))
                self.draw_boxes()
        elif self.mode == "resize" and self.drag_from:
            x0, y0, b0, h = self.drag_from
            nb = [b0["x1"], b0["y1"], b0["x2"], b0["y2"]]
            if "w" in h:
                nb[0] = ix
            if "e" in h:
                nb[2] = ix
            if "n" in h:
                nb[1] = iy
            if "s" in h:
                nb[3] = iy
            nb = [min(nb[0], nb[2]), min(nb[1], nb[3]), max(nb[0], nb[2]), max(nb[1], nb[3])]
            cb = clamp_box(nb, self.W, self.H)
            if cb:
                self.boxes[self.sel].update(dict(zip(("x1", "y1", "x2", "y2"), cb)))
                self.draw_boxes()

    def on_release(self, e):
        if not self.img:
            self.mode = None
            return
        self._after_stat = None
        ix, iy = self.to_img(e.x, e.y)
        if self.mode == "new" and self.drag_from:
            x0, y0 = self.drag_from
            if abs(ix - x0) < 4 / self.zoom and abs(iy - y0) < 4 / self.zoom:
                # 单击
                if getattr(self, "_click_deselect", False):
                    # 原本有选中框，点空白只是取消选中，不触发预测
                    self._click_deselect = False
                    self._after_stat = ("已取消选中（点空白只取消选中，不会新建框；"
                                        "再点信号块才出框）")
                elif self.wand_on.get():
                    self.auto_box(x0, y0)
                # 魔术棒关闭时，单击不做任何事（只有拖拽才画框）
            else:
                # 拖动 = 手工画框
                self._click_deselect = False
                if self.pending:
                    self.cancel_pending()
                cb = clamp_box([min(x0, ix), min(y0, iy), max(x0, ix), max(y0, iy)], self.W, self.H)
                if cb and self.ensure_class():
                    self.push_history()
                    self.boxes.append({"cls": self.cur_cls, **dict(zip(("x1", "y1", "x2", "y2"), cb))})
                    self.sel = -1          # 同上：不自动选中，避免切类别误改
                    self.dirty = True
                    self.status.set("已落框（类：%s）—— 未选中，切类别不会改它" %
                                    (self.classes[self.cur_cls] if 0 <= self.cur_cls < len(self.classes) else "?"))
        elif self.mode in ("move", "resize"):
            self.dirty = True
        if self.tmp_id:
            self.canvas.delete(self.tmp_id)
            self.tmp_id = None
        self.mode = None
        self.drag_from = None
        self._set_cursor(self._cursor_for(e.x, e.y))
        self.refresh_boxes()
        self.refresh_list_marks()
        if getattr(self, "_after_stat", None):
            self.status.set(self._after_stat)
            self._after_stat = None

    def auto_box(self, ix, iy):
        if not self.ensure_class():
            return
        if self.sam_on.get():
            box = self._sam_click(ix, iy)
            if box is None:
                self.status.set("SAM 没找到目标，已回退魔术棒")
                box = self._wand_box(ix, iy)
        else:
            box = self._wand_box(ix, iy)
        if box is None:
            return
        cb = clamp_box(box, self.W, self.H)
        if not cb:
            self.status.set("区域太小，已忽略")
            return
        self.push_history()
        self.boxes.append({"cls": self.cur_cls, **dict(zip(("x1", "y1", "x2", "y2"), cb))})
        # 落框后不自动选中：这样切类别不会把刚标的框一起改掉（防误标）
        self.sel = -1
        self.dirty = True
        self.refresh_boxes()
        self.refresh_list_marks()
        self.status.set("已落框（类：%s）—— 未选中，切类别不会改它；要改先点中它"
                        % (self.classes[self.cur_cls] if 0 <= self.cur_cls < len(self.classes) else "?"))

    def _wand_box(self, ix, iy):
        seed = int(self.gray[int(iy), int(ix)])
        bbox, used, ratio = wand_bbox(self.gray, (ix, iy), self.tol.get())
        if bbox is None:
            if abs(seed - self.bg_level) <= 2:
                self.status.set(f"这一点灰度 {seed} ≈ 背景 {self.bg_level}，大概是点在背景上了；"
                                f"请点在信号块内部")
            elif ratio > 0.5:
                self.status.set(
                    f"选中区域占了全图 {ratio * 100:.0f}%，容差太大漏到背景了："
                    f"把容差降到 {max(3, int(self.tol.get()) // 3)} 以下试试")
            else:
                self.status.set("这一下没找到区域，试试调容差或直接拖框")
            return None
        if ratio > 0.35:
            self.status.set(f"注意：区域占全图 {ratio * 100:.0f}%，可能框大了（容差 {used}）")
        elif used != int(self.tol.get()):
            self.status.set(f"容差 {self.tol.get()} 会漏到背景，已自动降到 {used}，区域占 {ratio * 100:.1f}%")
        return bbox

    def _sam_click(self, ix, iy):
        try:
            if self.sam is None:
                from ultralytics import SAM
                self.status.set("正在加载 SAM（首次较慢）…")
                self.update_idletasks()
                self.sam = SAM(self.sam_path.get())
            self.status.set("SAM 推理中…")
            self.update_idletasks()
            return sam_bbox(self.sam, self.img, [int(ix), int(iy)], [1])
        except Exception as e:
            self.status.set(f"SAM 不可用，已回退魔术棒：{e}")
            return None

    def _toggle_sam(self):
        if self.sam_on.get():
            self.status.set("SAM 已开启，首次点击时加载模型（CPU 约 1–3 秒/次）")

    # ---------------- 魔术棒模式 / 加选减选 ----------------
    def toggle_wand(self):
        self.wand_on.set(not self.wand_on.get())
        self._toggle_wand()

    def _toggle_wand(self):
        if not self.wand_on.get():
            self.cancel_pending()
            self.status.set("魔术棒已关闭：现在是拖框模式（按住左键拖出矩形）")
        else:
            self.status.set("魔术棒已开启：单击信号块直接出框；按住 Shift 可多点微调")

    def on_shift_up(self, _e=None):
        """松开 Shift：把当前的加选/减选预览落成框。"""
        if self.pending:
            self.commit_pending()
            self.status.set("已落框（Shift 松开自动确认）")

    def start_refine(self, ix, iy):
        """按住 Shift 点第一下：开一个新的加选会话。"""
        if not self.wand_on.get():
            self.wand_on.set(True)
            self._toggle_wand()
        self.wand_click(ix, iy, negative=False)

    def wand_click(self, ix, iy, negative=False):
        """加选/减选会话：每点一次都重算，松开 Shift 才真正落框。"""
        if self.pending is None:
            self.pending = {"pos": [], "neg": [], "bbox": None, "tol": None, "ratio": 0.0}
        pt = (int(ix), int(iy))
        self.pending["neg" if negative else "pos"].append(pt)

        bbox, used, ratio = wand_bbox_multi(
            self.gray, self.pending["pos"], self.pending["neg"], self.tol.get())
        self.pending.update(bbox=bbox, tol=used, ratio=ratio)
        self.draw_boxes()

        np_ = len(self.pending["pos"])
        nn = len(self.pending["neg"])
        if bbox is None:
            self.status.set(f"没框出区域（加选 {np_} / 减选 {nn}）：可能点在背景上；继续点或 Esc 取消")
        else:
            self.status.set(
                f"加选 {np_} 点 / 减选 {nn} 点 │ 容差 {used} │ 占比 {ratio * 100:.1f}% │ "
                f"点框外加选、框内减选，松开 Shift 落框")

    def commit_pending(self):
        """Enter：有预览框就落框；没有预览框就取消选中。"""
        if self.pending and self.pending.get("bbox"):
            cb = clamp_box(self.pending["bbox"], self.W, self.H)
            if cb:
                self.push_history()
                self.boxes.append({"cls": self.cur_cls,
                                   **dict(zip(("x1", "y1", "x2", "y2"), cb))})
                self.sel = len(self.boxes) - 1
                self.dirty = True
            self.pending = None
            self.refresh_boxes()
            self.refresh_list_marks()
            return
        if self.pending:
            self.cancel_pending()
        if self.sel >= 0:
            self.sel = -1
            self.refresh_boxes()
            self.status.set("已取消选中（Enter 只确认，不会新建框）")
        else:
            self.status.set("没有待确认的框")

    def cancel_pending(self):
        if self.pending:
            self.pending = None
            self.draw_boxes()
            self.status.set("已取消本次加选/减选")

    def _draw_pending(self):
        self.canvas.delete("pending")
        if not self.pending or not self.pending.get("bbox"):
            return
        x1, y1, x2, y2 = self.pending["bbox"]
        c1 = self.to_canvas(x1, y1)
        c2 = self.to_canvas(x2, y2)
        self.canvas.create_rectangle(c1[0], c1[1], c2[0], c2[1],
                                     outline="#00ffd0", width=2, dash=(6, 4), tags="pending")
        for (px, py) in self.pending["pos"]:
            cx, cy = self.to_canvas(px, py)
            self.canvas.create_oval(cx - 4, cy - 4, cx + 4, cy + 4,
                                    outline="#00ff88", width=2, tags="pending")
        for (px, py) in self.pending["neg"]:
            cx, cy = self.to_canvas(px, py)
            self.canvas.create_oval(cx - 4, cy - 4, cx + 4, cy + 4,
                                    outline="#ff5555", width=2, tags="pending")

    def on_hover(self, e):
        if not self.img:
            return
        # 十字辅助线：每次都画，不受状态栏限流影响
        self._draw_guides(e.x, e.y)
        ix, iy = self.to_img(e.x, e.y)

        # 划到已有框上：光标变手型，那个框加粗
        if self.mode:
            hit = -1
        else:
            hit = self._hit(ix, iy)
            self._set_cursor(self._cursor_for(e.x, e.y))
        if hit != self.hover_idx:
            self.hover_idx = hit
            try:
                self.canvas.config(cursor="hand2" if hit >= 0 else "crosshair")
            except Exception:
                pass
            self.draw_boxes()

        now = time.time()
        if now - self._last_hover < 0.05:      # 限流：鼠标快速移动时不反复刷状态栏
            return
        self._last_hover = now
        if 0 <= ix < self.W and 0 <= iy < self.H:
            px = self.img.getpixel((int(ix), int(iy)))
            g = int(self.gray[int(iy), int(ix)]) if self.gray is not None else 0
            tip = ""
            if 0 <= hit < len(self.boxes):
                nm = self.classes[self.boxes[hit]["cls"]] if 0 <= self.boxes[hit]["cls"] < len(self.classes) else "?"
                tip = "   悬停：框 %d「%s」 点一下选中" % (hit + 1, nm)
            self.status.set(f"{os.path.basename(self.img_path or '')}   "
                            f"x={int(ix)} y={int(iy)}  rgb={px}  L={g}   缩放 {self.zoom:.2f}×   "
                            f"框 {len(self.boxes)}{tip}")

    def _draw_guides(self, cx, cy):
        """从光标向外延伸的虚线，方便对齐。"""
        self.canvas.delete("guide")
        if not self.img:
            return
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()
        self.canvas.create_line(0, cy, w, cy, fill="#7a7a7a", dash=(5, 4),
                                tags="guide")
        self.canvas.create_line(cx, 0, cx, h, fill="#7a7a7a", dash=(5, 4),
                                tags="guide")

    def _clear_guides(self):
        self.canvas.delete("guide")
        self.hover_idx = -1
        try:
            self.canvas.config(cursor="crosshair")
        except Exception:
            pass
        if self.boxes:
            self.draw_boxes()

    def _on_box_select(self, _e=None):
        s = self.lb_boxes.curselection()
        if s:
            self.sel = s[0]
            self.draw_boxes()

    def delete_selected(self):
        if 0 <= self.sel < len(self.boxes):
            self.push_history()
            self.boxes.pop(self.sel)
            self.sel = -1
            self.dirty = True
            self.refresh_boxes()
            self.refresh_list_marks()
        else:
            self.status.set("先在右侧列表或画布上选中一个框，再按 Delete")

    # ---------------- 复制 / 粘贴 ----------------
    def copy_selected(self):
        if not (0 <= self.sel < len(self.boxes)):
            self.status.set("先选中一个框，再按 Ctrl+C")
            return
        b = self.boxes[self.sel]
        self.clip_box = dict(b)
        self.paste_armed = True
        self.status.set(
            "已复制 1 个框（%.0f×%.0f px）：Ctrl+V 原位粘贴，或直接左键点击放置，Esc 取消"
            % (b["x2"] - b["x1"], b["y2"] - b["y1"]))

    def _fit_into(self, w, h, x1, y1):
        """把 w×h 的框平移到图内，尺寸不变。"""
        W, H = self.W, self.H
        w = min(w, W)
        h = min(h, H)
        x1 = max(0.0, min(float(x1), W - w))
        y1 = max(0.0, min(float(y1), H - h))
        return [x1, y1, x1 + w, y1 + h]

    def _place_clip(self, box):
        self.push_history()
        self.boxes.append({"cls": self.clip_box["cls"],
                           **dict(zip(("x1", "y1", "x2", "y2"), box))})
        self.sel = len(self.boxes) - 1
        self.dirty = True
        self.refresh_boxes()
        self.refresh_list_marks()

    def paste_original(self):
        """Ctrl+V：粘在原来的坐标上。"""
        if not self.clip_box:
            self.status.set("剪贴板是空的，先选中一个框按 Ctrl+C")
            return
        b = self.clip_box
        box = self._fit_into(b["x2"] - b["x1"], b["y2"] - b["y1"], b["x1"], b["y1"])
        self._place_clip(box)
        self.status.set("已原位粘贴到 (%d,%d)，Ctrl+Z 可撤销" % (box[0], box[1]))

    def paste_at(self, ix, iy):
        """点击放置：框中心落在点击处，尺寸不变，越界时整体平移回图内。"""
        b = self.clip_box
        w, h = b["x2"] - b["x1"], b["y2"] - b["y1"]
        box = self._fit_into(w, h, ix - w / 2.0, iy - h / 2.0)
        self.paste_armed = False
        self._place_clip(box)
        self.status.set("已粘贴到 (%d,%d)，Ctrl+Z 可撤销" % (box[0], box[1]))

    # ---------------- 类别管理 ----------------
    def manage_classes(self):
        win = tk.Toplevel(self)
        win.title("类别管理")
        win.geometry("400x620")
        win.transient(self)
        win.grab_set()

        lb = tk.Listbox(win, activestyle="none")
        lb.pack(fill="both", expand=True, padx=8, pady=8)

        def fill():
            lb.delete(0, "end")
            for i, c in enumerate(self.classes):
                lb.insert("end", f"{i}: {c}")
                lb.itemconfig(i, foreground=self.cls_color(i))
            try:
                refresh_reclass()          # 构造阶段还没定义，忽略
            except NameError:
                pass

        fill()

        row = ttk.Frame(win)
        row.pack(fill="x", padx=8)
        ent = ttk.Entry(row)
        ent.pack(side="left", fill="x", expand=True)

        def add():
            name = ent.get().strip()
            if not name:
                return
            self.classes.append(name)
            ent.delete(0, "end")
            fill()
            self._sync_class_ui()
            self._save_classes()
            self.refresh_boxes()

        def rename():
            s = lb.curselection()
            if not s:
                return
            name = ent.get().strip()
            if not name:
                return
            self.classes[s[0]] = name
            fill()
            self._sync_class_ui()
            self._save_classes()
            self.refresh_boxes()

        def delete():
            s = lb.curselection()
            if not s:
                messagebox.showinfo("先选中", "先在列表里选中一个类别。", parent=win)
                return
            k = s[0]
            if not messagebox.askyesno("确认", f"删除类别「{self.classes[k]}」？\n"
                                                "已经标成该类的框会保留，但类别号会越界，请自行检查。",
                                       parent=win):
                return
            self.classes.pop(k)
            for b in self.boxes:
                if b["cls"] > k:
                    b["cls"] -= 1
            fill()
            self._sync_class_ui()
            self._save_classes()
            self.refresh_boxes()

        def up():
            s = lb.curselection()
            if not s or s[0] == 0:
                return
            k = s[0]
            self.classes[k - 1], self.classes[k] = self.classes[k], self.classes[k - 1]
            for b in self.boxes:
                if b["cls"] == k:
                    b["cls"] = k - 1
                elif b["cls"] == k - 1:
                    b["cls"] = k
            fill()
            lb.selection_set(k - 1)
            self._sync_class_ui()
            self._save_classes()
            self.refresh_boxes()

        ttk.Button(row, text="新增", command=add).pack(side="left", padx=2)
        ttk.Button(row, text="改名", command=rename).pack(side="left", padx=2)

        def pick_color():
            s = lb.curselection()
            if not s:
                messagebox.showinfo("先选中", "先在列表里选中一个类别。", parent=win)
                return
            k = s[0]
            rgb, hexv = colorchooser.askcolor(color=self.cls_color(k),
                                              title="给「%s」选颜色" % self.classes[k],
                                              parent=win)
            if not hexv:
                return
            self.cls_colors[self.classes[k]] = hexv
            self._save_colors()
            fill()
            lb.selection_set(k)
            self.refresh_boxes()

        row2 = ttk.Frame(win)
        row2.pack(fill="x", padx=8, pady=(4, 8))
        ttk.Button(row2, text="上移", command=up).pack(side="left")
        ttk.Button(row2, text="删除", command=delete).pack(side="left", padx=4)
        ttk.Button(row2, text="改颜色", command=pick_color).pack(side="left")
        ttk.Button(row2, text="关闭", command=win.destroy).pack(side="right")

        ttk.Separator(win, orient="horizontal").pack(fill="x", padx=8, pady=6)
        ttk.Label(win, text="批量改类（把已经标好的框换个类）").pack(anchor="w", padx=8)

        r3 = ttk.Frame(win)
        r3.pack(fill="x", padx=8, pady=(4, 2))
        cb_a = ttk.Combobox(r3, values=self.classes, state="readonly", width=12)
        cb_a.pack(side="left")
        if self.classes:
            cb_a.current(0)
        ttk.Label(r3, text=" → ").pack(side="left")
        cb_b = ttk.Combobox(r3, values=self.classes, state="readonly", width=12)
        cb_b.pack(side="left")
        if self.classes:
            cb_b.current(min(1, len(self.classes) - 1))

        def refresh_reclass():
            cb_a["values"] = self.classes
            cb_b["values"] = self.classes
            if self.classes:
                cb_a.current(0)
                cb_b.current(min(1, len(self.classes) - 1))

        r4 = ttk.Frame(win)
        r4.pack(fill="x", padx=8, pady=(2, 8))
        self._reclass_scope = tk.StringVar(value="当前图")
        ttk.Combobox(r4, textvariable=self._reclass_scope, values=["当前图", "全部图"],
                     state="readonly", width=8).pack(side="left")

        def do_batch():
            try:
                a = self.classes.index(cb_a.get())
                b = self.classes.index(cb_b.get())
            except ValueError:
                return
            if a == b:
                messagebox.showinfo("没变化", "两边是同一个类别。", parent=win)
                return
            if self._reclass_scope.get() == "全部图":
                if self.dirty:
                    self.save_current()
                files, total = reclass_all(self.folder, self.images, a, b)
                if self.img_path:
                    self.load_image(self.img_path)
                self.refresh_list()
                messagebox.showinfo("完成", f"改了 {files} 张图，共 {total} 个框。", parent=win)
            else:
                n = reclass_boxes(self.boxes, a, b)
                if n:
                    self.push_history()
                    self.dirty = True
                    self.refresh_boxes()
                    self.refresh_list_marks()
                messagebox.showinfo("完成", f"改了 {n} 个框。", parent=win)

        ttk.Button(r4, text="执行", command=do_batch).pack(side="left", padx=6)

    # ---------------- 训练 / 批量预标 ----------------
    def _need_ultralytics(self):
        # 先摘掉 conda 的 PATH，避免它的 DLL 抢在 torch 前面加载
        _strip_conda_path()
        try:
            import ultralytics  # noqa: F401
            import torch  # noqa: F401
            return True
        except ModuleNotFoundError as e:
            name = getattr(e, "name", "") or ""
            if name.startswith("torch"):
                head = "ultralytics 装了，但 torch 没装。"
            elif name.startswith("ultralytics"):
                head = "这台机器上没有装 ultralytics。"
            else:
                head = "缺少模块：%s" % name
            messagebox.showerror(
                "训练依赖不可用",
                head + "\n\n先运行离线包里的 install.bat 装齐依赖（约 3–5 分钟）。")
            return False
        except Exception as e:
            messagebox.showerror(
                "torch 加载失败",
                "ultralytics / torch 已经装了，但导入时报错：\n\n%s: %s\n\n"
                "这几乎都是环境冲突，不是缺文件。按顺序排查：\n\n"
                "1) PATH 里有 Anaconda / conda 时，它的 DLL 会抢在 torch 前面加载。\n"
                "   临时验证：cmd 里先执行  set \"PATH=C:\\Windows\\System32;C:\\Windows\"\n"
                "   然后同一个窗口里启动本工具\n\n"
                "2) 缺 VC++ 运行库：双击离线包里的 vc_redist.x64.exe\n\n"
                "3) 杀毒软件拦截了 torch\\lib 下的 DLL，把 Python 安装目录加白名单\n\n"
                "4) 老 CPU 不支持 AVX2（2013 年以前的机器），torch 2.x 跑不了\n\n"
                "详细自检：cmd 里运行  py -3.13 check_torch.py" % (type(e).__name__, e))
            return False

    def open_train_dialog(self):
        if not self.folder:
            messagebox.showinfo("没有数据", "先打开一个图片文件夹（要有 _specbox 标注）。")
            return
        if not self.classes:
            messagebox.showinfo("还没有类别", "先点工具栏「类别」建几个类别，再训练。")
            return
        if not self._need_ultralytics():
            return
        if self.dirty:
            self.save_current()

        win = tk.Toplevel(self)
        win.title("训练 YOLO 模型")
        win.geometry("720x900")
        win.transient(self)

        dev, dev_desc = yolo_device_info()

        frm = ttk.Frame(win, padding=10)
        frm.pack(fill="x")
        ttk.Label(frm, text="设备：").grid(row=0, column=0, sticky="w")
        ttk.Label(frm, text=dev_desc, foreground="#b35900").grid(row=0, column=1, columnspan=3, sticky="w")

        ttk.Label(frm, text="基础模型").grid(row=1, column=0, sticky="w", pady=4)
        base_cb = ttk.Combobox(frm, width=34, state="readonly",
                               values=["自动（有本地 .pt 就微调，否则从零）"] + local_models() +
                                      ["yolo11n.yaml（从零训练）",
                                       "yolov8n.yaml（从零训练）",
                                       "yolo11s.yaml（更大更慢）"])
        base_cb.current(0)
        base_cb.grid(row=1, column=1, columnspan=3, sticky="w", pady=4)

        ttk.Label(frm, text="epochs").grid(row=2, column=0, sticky="w", pady=2)
        e_ep = ttk.Entry(frm, width=8)
        e_ep.insert(0, "120")
        e_ep.grid(row=2, column=1, sticky="w")
        ttk.Label(frm, text="imgsz").grid(row=2, column=2, sticky="e", padx=(12, 4))
        e_sz = ttk.Entry(frm, width=8)
        e_sz.insert(0, "640")
        e_sz.grid(row=2, column=3, sticky="w")

        ttk.Label(frm, text="batch").grid(row=3, column=0, sticky="w", pady=2)
        e_bs = ttk.Entry(frm, width=8)
        e_bs.insert(0, "4" if dev == "cpu" else "16")
        e_bs.grid(row=3, column=1, sticky="w")
        ttk.Label(frm, text="早停 patience").grid(row=3, column=2, sticky="e", padx=(12, 4))
        e_pat = ttk.Entry(frm, width=8)
        e_pat.insert(0, "30")
        e_pat.grid(row=3, column=3, sticky="w")

        ttk.Label(frm, text="验证集比例").grid(row=4, column=0, sticky="w", pady=2)
        e_vr = ttk.Entry(frm, width=8)
        e_vr.insert(0, "0.2")
        e_vr.grid(row=4, column=1, sticky="w")

        ttk.Label(frm, text="划分方式").grid(row=5, column=0, sticky="w", pady=2)
        SPLIT_CHOICES = ["分层随机（推荐：每类都留训练样本）",
                         "按文件夹整体（整组进验证，测跨类泛化）",
                         "完全随机",
                         "按文件名前缀"]
        split_cb = ttk.Combobox(frm, width=34, state="readonly", values=SPLIT_CHOICES)
        split_cb.current(0)
        split_cb.grid(row=5, column=1, columnspan=3, sticky="w", pady=2)

        v_empty = tk.BooleanVar(value=False)
        ttk.Checkbutton(frm, text="把“无目标”的图也放进训练集当负样本",
                        variable=v_empty).grid(row=6, column=0, columnspan=4, sticky="w", pady=(6, 0))

        v_merge = tk.BooleanVar(value=False)
        ttk.Checkbutton(frm, text="多文件夹合并训练（按序号合并类别）",
                        variable=v_merge,
                        command=lambda: toggle_merge()).grid(
            row=7, column=0, columnspan=4, sticky="w", pady=(4, 0))

        # ---- 多文件夹合并面板（默认隐藏）----
        merge_box = ttk.LabelFrame(win, text="合并的文件夹（每个文件夹的 0 类 = 统一 0 类，1 类 = 统一 1 类…）")
        lb_folders = tk.Listbox(merge_box, height=4, activestyle="none", exportselection=False)
        lb_folders.pack(fill="x", padx=8, pady=(6, 2))
        mb_btns = ttk.Frame(merge_box)
        mb_btns.pack(fill="x", padx=8)
        lbl_merge = ttk.Label(mb_btns, text="还没添加文件夹", foreground="#b35900")
        lbl_merge.pack(side="left")
        ttk.Button(mb_btns, text="移除选中", command=lambda: remove_merge_folder()).pack(side="right", padx=4)
        ttk.Button(mb_btns, text="添加文件夹…", command=lambda: add_merge_folder()).pack(side="right")

        nm_row = ttk.Frame(merge_box)
        nm_row.pack(fill="x", padx=8, pady=(6, 8))
        ttk.Label(nm_row, text="统一类名").pack(side="left")
        v_names = tk.StringVar(value="类别0,类别1")
        e_names = ttk.Entry(nm_row, textvariable=v_names, width=46)
        e_names.pack(side="left", padx=6)
        ttk.Label(nm_row, text="（逗号分隔，可改）", foreground="#666").pack(side="left")

        merge_state = {"folders": []}

        def _merged_names_default(n):
            return ",".join("类别%d" % i for i in range(max(1, n)))

        def refresh_merge():
            lb_folders.delete(0, "end")
            if not merge_state["folders"]:
                lbl_merge.config(text="还没添加文件夹")
                return
            try:
                rows, maxnc = scan_merge_folders(merge_state["folders"])
            except Exception as e:
                lbl_merge.config(text="扫描失败：%s" % e)
                return
            tot_i = tot_b = 0
            for r in rows:
                lb_folders.insert("end", "  %s   %d 张 / %d 框 / %d 类"
                                  % (os.path.basename(os.path.normpath(r["folder"])),
                                     r["images"], r["boxes"], r["ncls"]))
                tot_i += r["images"]
                tot_b += r["boxes"]
            lbl_merge.config(text="合计 %d 张 / %d 框，按序号合并成 %d 类"
                                  % (tot_i, tot_b, maxnc))
            cur = v_names.get().strip()
            if not cur or re.match(r"^(类别\d+,?)+$", cur):
                v_names.set(_merged_names_default(maxnc))

        def add_merge_folder():
            d = filedialog.askdirectory(title="选择另一个已标注的图片文件夹")
            if not d:
                return
            d = os.path.abspath(d)
            if d in merge_state["folders"]:
                return
            merge_state["folders"].append(d)
            refresh_merge()

        def remove_merge_folder():
            s = lb_folders.curselection()
            if not s:
                return
            merge_state["folders"].pop(s[0])
            refresh_merge()

        def toggle_merge():
            if v_merge.get():
                # 默认把当前打开的文件夹加进去，省得用户还要再选一次
                if not merge_state["folders"] and self.folder:
                    merge_state["folders"].append(os.path.abspath(self.folder))
                merge_box.pack(fill="x", padx=10, pady=(6, 0), before=t)
                refresh_merge()
            else:
                merge_box.pack_forget()

        def merged_class_names():
            raw = v_names.get().replace("，", ",")
            names = [x.strip() for x in raw.split(",") if x.strip()]
            return names or ["类别0"]

        t = ttk.Label(win, text="早停：连续 patience 轮 mAP 没提升就自动结束（填 0 关闭）。"
                            "\nCPU 参考：300 张、imgsz=640、120 epochs 约 6–12 小时；有 GPU 约 20–40 分钟。",
                  wraplength=620, foreground="#666")
        t.pack(fill="x", padx=12, pady=(6, 0))

        pv_bar = ttk.Frame(win, padding=(10, 6))
        pv_bar.pack(fill="x")
        b_preview = ttk.Button(pv_bar, text="预览划分")
        b_preview.pack(side="left")
        lbl_split = ttk.Label(pv_bar, text="（还没预览）", foreground="#0a6")
        lbl_split.pack(side="left", padx=8)

        preview = tk.Text(win, height=9, wrap="none", font=("Consolas", 9))
        preview.pack(fill="both", expand=True, padx=10, pady=(0, 6))
        preview.insert("1.0", "点“预览划分”看训练集/验证集具体是哪些文件")

        bar = ttk.Frame(win, padding=(10, 6))
        bar.pack(fill="x")
        pb = ttk.Progressbar(bar, mode="determinate", maximum=100)
        pb.pack(fill="x", pady=(0, 6))
        btns = ttk.Frame(bar)
        btns.pack(fill="x")
        b_start = ttk.Button(btns, text="开始训练")
        b_start.pack(side="left")
        b_stop = ttk.Button(btns, text="停止", state="disabled")
        b_stop.pack(side="left", padx=6)
        ttk.Button(btns, text="关闭", command=win.destroy).pack(side="right")

        log = tk.Text(win, height=12, wrap="none")
        log.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        q = queue.Queue()
        state = {"run": False, "stop": False, "best": None}

        def push(msg):
            q.put(("log", msg))

        def poll():
            try:
                while True:
                    kind, payload = q.get_nowait()
                    if kind == "log":
                        log.insert("end", str(payload) + "\n")
                        log.see("end")
                    elif kind == "prog":
                        pb["value"] = payload
                    elif kind == "done":
                        state["run"] = False
                        b_start.config(state="normal")
                        b_stop.config(state="disabled")
                        if payload:
                            state["best"] = payload
                            log.insert("end", f"\nbest.pt：{payload}\n")
                            log.see("end")
                    elif kind == "fail":
                        state["run"] = False
                        b_start.config(state="normal")
                        b_stop.config(state="disabled")
                        log.insert("end", f"\n失败：{payload}\n")
                        log.see("end")
            except queue.Empty:
                pass
            except tk.TclError:
                return                      # 窗口已关闭
            try:
                if win.winfo_exists():
                    win.after(120, poll)
            except tk.TclError:
                pass

        def worker(cfg):
            try:
                if cfg["merge"]:
                    ds = build_train_dataset_multi(
                        cfg["folders"], self.folder, cfg["merged_names"],
                        val_ratio=cfg["val_ratio"],
                        include_empty=cfg["include_empty"],
                        log=push)
                else:
                    ds = build_train_dataset(
                        self.folder, self.classes,
                        val_ratio=cfg["val_ratio"],
                        include_empty=cfg["include_empty"],
                        split_mode=cfg["split_mode"],
                        log=push)
                if ds["train"] == 0 or ds["val"] == 0:
                    q.put(("fail", "训练集或验证集为空，先多标几张"))
                    return
                name = time.strftime("train_%m%d_%H%M")
                out = os.path.join(self.folder, RUNS_DIR)
                nb_per_epoch = max(1, int(math.ceil(ds["train"] / max(1, cfg["batch"]))))

                def _prog(ep, total, nb):
                    done = (ep - 1) + min(1.0, nb / nb_per_epoch)
                    q.put(("prog", 100.0 * done / max(1, total)))

                best = train_yolo(
                    cfg["base"], ds["yaml"],
                    epochs=cfg["epochs"],
                    imgsz=cfg["imgsz"],
                    batch=cfg["batch"],
                    device=dev, workers=0,
                    out_dir=out, name=name,
                    log=push,
                    patience=cfg["patience"],
                    on_epoch=lambda e, t, line: q.put(("prog", 100.0 * e / max(1, t))),
                    on_batch=_prog,
                    should_stop=lambda: state["stop"])
                if best:
                    md = os.path.join(self.folder, MODEL_DIR)
                    os.makedirs(md, exist_ok=True)
                    dst = os.path.join(md, "best.pt")
                    shutil.copy2(best, dst)
                    best = dst
                q.put(("done", best))
            except KeyboardInterrupt:
                q.put(("fail", "已手动停止（最后一轮的权重会保留在 runs 目录）"))
            except Exception as e:
                q.put(("fail", f"{e}\n{traceback.format_exc()}"))

        def read_params():
            """所有控件只能在主线程读，参数统一在这里取。"""
            return {
                "base": _resolve_base(base_cb.get(), self.folder),
                "epochs": int(e_ep.get() or 120),
                "imgsz": int(e_sz.get() or 640),
                "batch": int(e_bs.get() or 4),
                "patience": int(e_pat.get() or 30),
                "val_ratio": float(e_vr.get() or 0.2),
                "split_mode": {"分层随机（推荐：每类都留训练样本）": "stratified",
                               "按文件夹整体（整组进验证，测跨类泛化）": "folder",
                               "完全随机": "random",
                               "按文件名前缀": "prefix"}.get(split_cb.get(), "stratified"),
                "include_empty": bool(v_empty.get()),
                "merge": bool(v_merge.get()),
                "folders": list(merge_state["folders"]),
                "merged_names": merged_class_names(),
            }

        def do_preview():
            """只算划分、不落盘，把 train / val 的文件名列出来。"""
            try:
                cfg = read_params()
            except ValueError as e:
                preview.delete("1.0", "end")
                preview.insert("1.0", "参数不对：%s" % e)
                return
            if cfg["merge"] and not cfg["folders"]:
                preview.delete("1.0", "end")
                preview.insert("1.0", "勾选了合并训练，但还没添加文件夹")
                return
            b_preview.config(state="disabled")
            lbl_split.config(text="计算中…")
            win.update_idletasks()
            lines = []
            try:
                if cfg["merge"]:
                    tr, va, info = preview_merged_split(
                        cfg["folders"], cfg["val_ratio"], cfg["include_empty"])
                    how = "多文件夹合并（按序号合并成 %d 类）" % len(cfg["merged_names"])
                    for k, nv, nt in info["detail"]:
                        lines.append("  %s：%d 张 → 验证 %d / 训练 %d"
                                     % (info["pref"][k], nt, nv, nt - nv))
                else:
                    tr, va, how = preview_split(
                        self.folder, cfg["val_ratio"], cfg["include_empty"],
                        cfg["split_mode"], log=lines.append)
            except Exception as e:
                preview.delete("1.0", "end")
                preview.insert("1.0", "预览失败：%s" % e)
                b_preview.config(state="normal")
                lbl_split.config(text="")
                return
            b_preview.config(state="normal")
            lbl_split.config(text="划分方式：%s —— train %d / val %d" % (how, len(tr), len(va)))

            out = list(lines)
            out.append("")
            out.append("合计 %d 张：train %d，val %d" % (len(tr) + len(va), len(tr), len(va)))
            for title, files in (("train", tr), ("val", va)):
                out.append("")
                out.append("── %s（%d）──" % (title, len(files)))
                for f in files[:300]:
                    out.append("  " + f)
                if len(files) > 300:
                    out.append("  …… 还有 %d 个未显示" % (len(files) - 300))
            preview.delete("1.0", "end")
            preview.insert("1.0", "\n".join(out))

        def start():
            if state["run"]:
                return
            try:
                cfg = read_params()
            except ValueError as e:
                log.insert("end", f"参数不对：{e}\n")
                return
            state["run"] = True
            state["stop"] = False
            b_start.config(state="disabled")
            b_stop.config(state="normal")
            log.insert("end", "=" * 50 + "\n")
            threading.Thread(target=worker, args=(cfg,), daemon=True).start()

        def stop():
            state["stop"] = True
            log.insert("end", "正在停止（当前 epoch 结束后退出）…\n")

        b_start.config(command=start)
        b_stop.config(command=stop)
        b_preview.config(command=do_preview)
        win.after(300, do_preview)      # 打开就把当前划分算出来
        win.after(120, poll)
        win.protocol("WM_DELETE_WINDOW", lambda: (state.__setitem__("stop", True), win.destroy()))

    def open_prelabel_dialog(self):
        if not self.folder:
            messagebox.showinfo("没有数据", "先打开一个图片文件夹。")
            return
        if not self._need_ultralytics():
            return
        if self.dirty:
            self.save_current()

        default_model = os.path.join(self.folder, MODEL_DIR, "best.pt")
        if not os.path.isfile(default_model):
            default_model = ""

        win = tk.Toplevel(self)
        win.title("YOLO 预标")
        win.geometry("660x600")
        win.transient(self)

        frm = ttk.Frame(win, padding=10)
        frm.pack(fill="x")

        ttk.Label(frm, text="模型 .pt").grid(row=0, column=0, sticky="w")
        v_model = tk.StringVar(value=default_model)
        ttk.Entry(frm, textvariable=v_model, width=52).grid(row=0, column=1, columnspan=3, sticky="w", padx=4)
        ttk.Button(frm, text="浏览", width=6,
                   command=lambda: v_model.set(filedialog.askopenfilename(
                       title="选择 best.pt", filetypes=[("PyTorch 权重", "*.pt")]) or v_model.get())
                   ).grid(row=0, column=4)

        ttk.Label(frm, text="置信度").grid(row=1, column=0, sticky="w", pady=4)
        e_conf = ttk.Entry(frm, width=8)
        e_conf.insert(0, "0.25")
        e_conf.grid(row=1, column=1, sticky="w")
        ttk.Label(frm, text="IoU").grid(row=1, column=2, sticky="e", padx=(12, 4))
        e_iou = ttk.Entry(frm, width=8)
        e_iou.insert(0, "0.5")
        e_iou.grid(row=1, column=3, sticky="w")
        ttk.Label(frm, text="imgsz").grid(row=2, column=0, sticky="w")
        e_sz = ttk.Entry(frm, width=8)
        e_sz.insert(0, "640")
        e_sz.grid(row=2, column=1, sticky="w")

        ttk.Label(frm, text="处理范围", foreground="#666").grid(row=7, column=0, sticky="w", pady=(6, 0))
        v_range = tk.StringVar(value="all")
        ttk.Radiobutton(frm, text="全部 %d 张" % len(self.images), variable=v_range,
                        value="all").grid(row=7, column=1, columnspan=2, sticky="w", pady=(6, 0))
        cur_name = os.path.basename(self.img_path) if self.img_path else "（无）"
        ttk.Radiobutton(frm, text="只标当前这张：%s" % cur_name, variable=v_range,
                        value="one").grid(row=8, column=0, columnspan=5, sticky="w")

        v_scope = tk.StringVar(value="empty")
        ttk.Radiobutton(frm, text="只补空图（不动已有标注）", variable=v_scope,
                        value="empty").grid(row=9, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Radiobutton(frm, text="追加（和已有框重叠的自动跳过）", variable=v_scope,
                        value="append").grid(row=10, column=0, columnspan=3, sticky="w")
        ttk.Radiobutton(frm, text="替换（清掉已有框，全部用模型结果）", variable=v_scope,
                        value="replace").grid(row=11, column=0, columnspan=3, sticky="w")
        ttk.Label(frm, text="重叠判定阈值", foreground="#666").grid(row=12, column=0, sticky="w", pady=(4, 0))
        e_ov = ttk.Entry(frm, width=8)
        e_ov.insert(0, "0.5")
        e_ov.grid(row=12, column=1, sticky="w", pady=(4, 0))
        ttk.Label(frm, text="IoU ≥ 该值视为同一个目标", foreground="#666").grid(
            row=12, column=2, columnspan=3, sticky="w", pady=(4, 0))

        bar = ttk.Frame(win, padding=(10, 6))
        bar.pack(fill="x")
        pb = ttk.Progressbar(bar, mode="determinate", maximum=100)
        pb.pack(fill="x", pady=(0, 6))
        btns = ttk.Frame(bar)
        btns.pack(fill="x")
        b_start = ttk.Button(btns, text="开始预标")
        b_start.pack(side="left")
        b_stop = ttk.Button(btns, text="停止", state="disabled")
        b_stop.pack(side="left", padx=6)
        def close_prelabel():
            if state["run"]:
                state["stop"] = True
            else:
                win.destroy()

        win.grab_set()
        ttk.Button(btns, text="关闭", command=close_prelabel).pack(side="right")

        log = tk.Text(win, height=9, wrap="none")
        log.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        q = queue.Queue()
        state = {"run": False, "stop": False}

        def poll():
            try:
                while True:
                    kind, payload = q.get_nowait()
                    if kind == "log":
                        log.insert("end", str(payload) + "\n")
                        log.see("end")
                    elif kind == "prog":
                        pb["value"] = payload
                    elif kind == "done":
                        state["run"] = False
                        b_start.config(state="normal")
                        self._sync_class_ui()
                        b_stop.config(state="disabled")
                        if self.img_path:
                            self.load_image(self.img_path)
                        self.refresh_list()
                        log.insert("end", "\n预标完成，已写回 _specbox/labels\n")
                        log.see("end")
                    elif kind == "fail":
                        state["run"] = False
                        b_start.config(state="normal")
                        b_stop.config(state="disabled")
                        log.insert("end", f"\n失败：{payload}\n")
                        log.see("end")
            except queue.Empty:
                pass
            except tk.TclError:
                return
            try:
                if win.winfo_exists():
                    win.after(120, poll)
            except tk.TclError:
                pass

        def worker(cfg):
            try:
                mp = cfg["model"]
                if not os.path.isfile(mp):
                    q.put(("fail", "模型文件不存在：%s" % mp))
                    return
                log_q = lambda m: q.put(("log", m))
                prelabel_folder(
                    mp, self.folder, cfg["images"], self.classes,
                    conf=cfg["conf"],
                    iou=cfg["iou"],
                    imgsz=cfg["imgsz"],
                    scope=cfg["scope"],
                    dedup_iou=cfg["dedup"],
                    log=log_q,
                    should_stop=lambda: state["stop"],
                    on_progress=lambda k, t: q.put(("prog", 100.0 * k / max(1, t))))
                q.put(("done", None))
            except Exception as e:
                q.put(("fail", f"{e}\n{traceback.format_exc()}"))

        def start():
            if state["run"]:
                return
            try:
                if v_range.get() == "one":
                    if not self.img_path:
                        log.insert("end", "当前没有打开的图片\n")
                        return
                    targets = [self.img_path]
                else:
                    targets = list(self.images)
                cfg = {
                    "model": v_model.get().strip(),
                    "conf": float(e_conf.get() or 0.25),
                    "iou": float(e_iou.get() or 0.5),
                    "imgsz": int(e_sz.get() or 640),
                    "scope": v_scope.get(),
                    "dedup": float(e_ov.get() or 0.5),
                    "images": targets,
                }
            except ValueError as e:
                log.insert("end", f"参数不对：{e}\n")
                return
            state["run"] = True
            state["stop"] = False
            b_start.config(state="disabled")
            b_stop.config(state="normal")
            log.insert("end", "开始预标 %d 张…\n" % len(targets))
            threading.Thread(target=worker, args=(cfg,), daemon=True).start()

        b_start.config(command=start)
        b_stop.config(command=lambda: state.__setitem__("stop", True))
        win.after(120, poll)
        win.protocol("WM_DELETE_WINDOW", close_prelabel)

    # ---------------- 导出 ----------------
    def import_menu(self):
        m = tk.Menu(self, tearoff=0)
        m.add_command(label="ISAT（json → 矩形框）", command=self.import_isat)
        m.add_command(label="YOLO-HBB（txt 标签）", command=self.import_yolo)
        try:
            m.tk_popup(self.winfo_pointerx(), self.winfo_pointery())
        finally:
            m.grab_release()

    def import_yolo(self):
        if not self.folder:
            messagebox.showinfo("还没有数据", "先打开一个图片文件夹，再导入 YOLO 的 txt。")
            return
        d = filedialog.askdirectory(title="选择 YOLO 标签目录（里面有 *.txt）")
        if not d:
            return
        if self.dirty:
            self.save_current()

        # classes.txt 一般在标签目录里，或在它上一级
        names_file = None
        for c in (os.path.join(d, "classes.txt"),
                  os.path.join(os.path.dirname(d), "classes.txt")):
            if os.path.isfile(c):
                names_file = c
                break

        try:
            classes, stat = import_yolo_txt(d, self.folder, self.images, self.classes,
                                            names_file=names_file)
        except Exception as e:
            messagebox.showerror("导入失败", f"{e}\n\n{traceback.format_exc()}")
            return
        self.classes = classes
        self._save_classes()
        self._sync_class_ui()
        self.refresh_list()
        messagebox.showinfo(
            "导入完成",
            f"txt {stat['files']} 个，写入 {stat['wrote']} 张图，共 {stat['boxes']} 个框\n"
            f"对不上图片 {stat['unmatched']} 个，行格式错误 {stat['bad']} 行"
            + (f"\n其中 {stat['poly']} 个是多边形，已取外接框" if stat["poly"] else "")
            + f"\n\n类别表：{', '.join(self.classes)}"
            + (f"\n（类别名取自 {os.path.basename(names_file)}）" if names_file else
               "\n（没找到 classes.txt，类别按 txt 里的数字直接对应）"))

    def import_isat(self):
        if not self.folder:
            messagebox.showinfo("还没有数据", "先打开一个图片文件夹，再导入 ISAT 的 json。")
            return
        d = filedialog.askdirectory(title="选择 ISAT 导出的 json 目录")
        if not d:
            return
        if self.dirty:
            self.save_current()
        try:
            classes, stat = import_isat_jsons(d, self.folder, self.images, self.classes)
        except Exception as e:
            messagebox.showerror("导入失败", f"{e}\n\n{traceback.format_exc()}")
            return
        self.classes = classes
        self._save_classes()
        self._sync_class_ui()
        self.refresh_list()
        messagebox.showinfo(
            "导入完成",
            f"json {stat['files']} 个\n生成/合并标注 {stat['wrote']} 张，共 {stat['boxes']} 个框\n"
            f"对不上图片 {stat['unmatched']} 个，解析失败 {stat['bad']} 个\n\n"
            f"类别：{', '.join(self.classes)}")

    def export_menu(self):
        m = tk.Menu(self, tearoff=0)
        m.add_command(label="导出（当前文件夹）", command=self.export_dialog)
        m.add_command(label="合并导出（多个文件夹）", command=self.open_merge_dialog)
        try:
            m.tk_popup(self.winfo_pointerx(), self.winfo_pointery())
        finally:
            m.grab_release()

    def open_merge_dialog(self):
        win = tk.Toplevel(self)
        win.title("合并导出（多个标注文件夹）")
        win.geometry("900x760")
        win.transient(self)

        sources = []      # [{root, prefix, suffix, n_img, n_box, n_cls}]

        top = ttk.Frame(win, padding=(10, 8, 10, 0))
        top.pack(fill="both", expand=True)

        ttk.Label(top, text="源文件夹（每个都要有自己的 _specbox）").pack(anchor="w")

        cols = ("path", "img", "box", "cls", "pre", "suf")
        heads = ("文件夹", "图片", "框", "类别", "前缀", "后缀")
        widths = (330, 60, 60, 60, 90, 90)
        tv = ttk.Treeview(top, columns=cols, show="headings", height=6)
        for c, h, w in zip(cols, heads, widths):
            tv.heading(c, text=h)
            tv.column(c, width=w, anchor="w")
        tv.pack(fill="x", pady=(4, 4))

        def refresh_rows():
            tv.delete(*tv.get_children())
            for s in sources:
                tv.insert("", "end", values=(
                    s["root"], s["n_img"], s["n_box"], s["n_cls"],
                    s.get("prefix", ""), s.get("suffix", "")))

        def add_src():
            d = filedialog.askdirectory(title="选择标注过的文件夹（含 _specbox）")
            if not d:
                return
            d = os.path.abspath(d)
            if any(s["root"] == d for s in sources):
                return
            if not os.path.isdir(os.path.join(d, WORK_DIR)):
                if not messagebox.askyesno("没有标注", f"{d}\n里没有 _specbox 目录，仍然加入吗？"):
                    return
            win.config(cursor="watch")
            win.update_idletasks()
            try:
                sc = _scan_merge_source(d)
            except ValueError as exc:
                win.config(cursor="")
                messagebox.showerror("无法添加文件夹", str(exc))
                return
            win.config(cursor="")
            sources.append({"root": d, "prefix": "", "suffix": "",
                            "n_img": sc["n_img"], "n_box": sc["n_box"],
                            "n_cls": len(sc["classes"])})
            refresh_rows()

        def del_src():
            sel = tv.selection()
            if not sel:
                return
            idx = tv.index(sel[0])
            sources.pop(idx)
            refresh_rows()

        def edit_affix():
            sel = tv.selection()
            if not sel:
                messagebox.showinfo("提示", "先在列表里选中一行")
                return
            idx = tv.index(sel[0])
            s = sources[idx]
            dlg = tk.Toplevel(win)
            dlg.title("自定义前缀 / 后缀")
            dlg.geometry("420x180")
            dlg.transient(win)
            dlg.grab_set()
            ttk.Label(dlg, text=os.path.basename(s["root"]), wraplength=380).pack(anchor="w", padx=12, pady=(10, 4))
            f = ttk.Frame(dlg, padding=(12, 4))
            f.pack(fill="x")
            ttk.Label(f, text="前缀").grid(row=0, column=0, sticky="w")
            e_pre = ttk.Entry(f, width=24)
            e_pre.insert(0, s.get("prefix", ""))
            e_pre.grid(row=0, column=1, sticky="w", padx=4)
            ttk.Label(f, text="后缀").grid(row=1, column=0, sticky="w", pady=4)
            e_suf = ttk.Entry(f, width=24)
            e_suf.insert(0, s.get("suffix", ""))
            e_suf.grid(row=1, column=1, sticky="w", padx=4)

            def ok():
                s["prefix"] = e_pre.get().strip()
                s["suffix"] = e_suf.get().strip()
                refresh_rows()
                dlg.destroy()
            ttk.Button(dlg, text="确定", command=ok).pack(pady=8)

        brow = ttk.Frame(top)
        brow.pack(fill="x")
        ttk.Button(brow, text="添加文件夹", command=add_src).pack(side="left")
        ttk.Button(brow, text="移除选中", command=del_src).pack(side="left", padx=6)
        ttk.Button(brow, text="自定义前缀/后缀", command=edit_affix).pack(side="left")

        # 重名策略
        mid = ttk.LabelFrame(win, text="重名处理", padding=8)
        mid.pack(fill="x", padx=10, pady=(8, 0))
        v_mode = tk.StringVar(value="keep")
        ttk.Radiobutton(mid, text="保持原名（有重名就拦下，不导出）",
                        variable=v_mode, value="keep").grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(mid, text="全部加前缀（前缀 = 图片所在文件夹名）",
                        variable=v_mode, value="prefix").grid(row=1, column=0, sticky="w")
        ttk.Radiobutton(mid, text="自定义前缀/后缀（在上面每行设置，留空表示不加）",
                        variable=v_mode, value="custom").grid(row=2, column=0, sticky="w")

        # 预览
        pv = ttk.Frame(win, padding=(10, 6))
        pv.pack(fill="both", expand=True)
        row = ttk.Frame(pv)
        row.pack(fill="x")
        ttk.Button(row, text="扫描预览", command=lambda: do_preview()).pack(side="left")
        lbl = ttk.Label(row, text="", foreground="#0a6")
        lbl.pack(side="left", padx=8)

        out_text = tk.Text(pv, height=12, wrap="none", font=("Consolas", 9))
        out_text.pack(fill="both", expand=True, pady=(6, 0))

        # 输出
        outf = ttk.Frame(win, padding=(10, 0))
        outf.pack(fill="x")
        ttk.Label(outf, text="输出到").pack(side="left")
        v_out = tk.StringVar()
        ttk.Entry(outf, textvariable=v_out, width=52).pack(side="left", padx=6)
        ttk.Button(outf, text="浏览",
                   command=lambda: v_out.set(filedialog.askdirectory() or v_out.get())
                   ).pack(side="left")

        v_link = tk.StringVar(value="copy")
        lk = ttk.Frame(win, padding=(10, 6))
        lk.pack(fill="x")
        ttk.Radiobutton(lk, text="复制图片（默认，占空间但完全独立）",
                        variable=v_link, value="copy").pack(side="left")
        ttk.Radiobutton(lk, text="硬链接（仅同盘有效，省空间）",
                        variable=v_link, value="link").pack(side="left", padx=12)

        v_sub = tk.BooleanVar(value=False)
        sf = ttk.Frame(win, padding=(10, 0, 10, 0))
        sf.pack(fill="x")
        ttk.Checkbutton(sf, text="按来源文件夹分子目录（导出到 FAT32、或图片上万张时勾选）",
                        variable=v_sub).pack(side="left")

        v_skip_empty = tk.BooleanVar(value=False)
        ef = ttk.Frame(win, padding=(10, 0, 10, 0))
        ef.pack(fill="x")
        ttk.Checkbutton(ef, text="无标注的图不写空 txt（图片照样复制）",
                        variable=v_skip_empty).pack(side="left")

        bar = ttk.Frame(win, padding=(10, 4, 10, 10))
        bar.pack(fill="x")
        pb = ttk.Progressbar(bar, mode="determinate", maximum=100)
        pb.pack(fill="x", pady=(0, 6))
        btns = ttk.Frame(bar)
        btns.pack(fill="x")
        b_go = ttk.Button(btns, text="开始导出", state="disabled")
        b_go.pack(side="left")
        ttk.Button(btns, text="关闭", command=win.destroy).pack(side="right")

        q = queue.Queue()
        state = {"run": False}

        def plan_now():
            return plan_merge([{"root": s["root"], "prefix": s.get("prefix", ""),
                                "suffix": s.get("suffix", "")} for s in sources],
                              v_mode.get())

        def do_preview():
            if not sources:
                out_text.delete("1.0", "end")
                out_text.insert("1.0", "先添加至少一个源文件夹")
                b_go.config(state="disabled")
                return
            win.config(cursor="watch")
            win.update_idletasks()
            try:
                plan = plan_now()
            except Exception as e:
                win.config(cursor="")
                out_text.delete("1.0", "end")
                out_text.insert("1.0", "扫描失败：%s" % e)
                return
            win.config(cursor="")

            lines = ["源文件夹 %d 个，共 %d 张图 / %d 个框"
                     % (len(sources), len(plan["items"]),
                        sum(len(i["boxes"]) for i in plan["items"])), ""]
            lines.append("类别拼接顺序：")
            for m in plan["class_map"]:
                lines.append("  %-40s id %d..%d  %s"
                             % (os.path.basename(m["root"]), m["start"],
                                m["start"] + m["count"] - 1,
                                ", ".join(m["names"]) if m["names"] else "（无类别）"))
            lines.append("  合计 %d 个类别" % len(plan["class_names"]))

            dup_cls = [c for c in set(plan["class_names"]) if plan["class_names"].count(c) > 1]
            if dup_cls:
                lines.append("  注意：这些类别名在多个文件夹里重复 → %s" % ", ".join(dup_cls))
            lines.append("")

            conf = plan["conflicts"]
            if conf:
                lines.append("重名 %d 组：" % len(conf))
                for k, group in list(conf.items())[:20]:
                    lines.append("  %s" % group[0]["dst"])
                    for it in group[:6]:
                        lines.append("      ← %s" % it["path"])
                    if len(group) > 6:
                        lines.append("      ← …… 还有 %d 个" % (len(group) - 6))
                if len(conf) > 20:
                    lines.append("  …… 还有 %d 组" % (len(conf) - 20))
                lines.append("")
                lines.append("→ 当前策略是「保持原名」，必须先改成加前缀或自定义，否则不能导出")
                b_go.config(state="disabled")
            else:
                lines.append("没有重名。")
                if v_mode.get() != "keep":
                    renamed = [i["dst"] for i in plan["items"]
                               if i["dst"] != os.path.basename(i["path"])]
                    lines.append("将重命名 %d 个文件，示例：" % len(renamed))
                    for d in renamed[:8]:
                        lines.append("  " + d)
                b_go.config(state="normal")
            out_text.delete("1.0", "end")
            out_text.insert("1.0", "\n".join(lines))
            lbl.config(text="%d 张 / %d 框 / %d 类"
                       % (len(plan["items"]),
                          sum(len(i["boxes"]) for i in plan["items"]),
                          len(plan["class_names"])))

        def poll():
            try:
                while True:
                    kind, payload = q.get_nowait()
                    if kind == "log":
                        out_text.insert("end", str(payload) + "\n")
                        out_text.see("end")
                    elif kind == "prog":
                        pb["value"] = payload
                    elif kind == "done":
                        state["run"] = False
                        b_go.config(state="normal")
                        pb["value"] = 100
                        messagebox.showinfo("导出完成", payload)
                    elif kind == "fail":
                        state["run"] = False
                        b_go.config(state="normal")
                        out_text.insert("end", "\n失败：%s\n" % payload)
                        out_text.see("end")
            except queue.Empty:
                pass
            except tk.TclError:
                return
            try:
                if win.winfo_exists():
                    win.after(150, poll)
            except tk.TclError:
                pass

        def do_export():
            if state["run"]:
                return
            out = v_out.get().strip()
            if not out:
                messagebox.showinfo("还差一步", "先选输出目录")
                return
            srcs = [{"root": s["root"], "prefix": s.get("prefix", ""),
                     "suffix": s.get("suffix", "")} for s in sources]
            mode = v_mode.get()
            link = v_link.get()
            subdir = bool(v_sub.get())
            skip_empty = bool(v_skip_empty.get())
            state["run"] = True
            b_go.config(state="disabled")
            pb["value"] = 0
            out_text.insert("end", "\n" + "=" * 50 + "\n开始导出…\n")

            def worker():
                try:
                    stat, plan = merge_export(
                        srcs, out, mode=mode, link_mode=link, subdir=subdir,
                        skip_empty_txt=skip_empty,
                        log=lambda m: q.put(("log", m)),
                        on_progress=lambda k, t: q.put(("prog", 100.0 * k / max(1, t))))
                    q.put(("done", "图片 %d 张\n框 %d 个\n类别 %d 个\n空图 %d 张\n\n%s"
                           % (stat["images"], stat["boxes"],
                              len(plan["class_names"]), stat["empty"], out)))
                except Exception as e:
                    q.put(("fail", str(e)))

            threading.Thread(target=worker, daemon=True).start()

        b_go.config(command=do_export)
        win.after(150, poll)

        # 默认把当前打开的文件夹放进列表
        if self.folder and os.path.isdir(os.path.join(self.folder, WORK_DIR)):
            sources.append({"root": os.path.abspath(self.folder), "prefix": "", "suffix": "",
                            "n_img": len(self.images), "n_box": 0, "n_cls": len(self.classes)})
            refresh_rows()

    def export_dialog(self):
        if not self.images:
            messagebox.showinfo("还没有数据", "先打开一个图片文件夹。")
            return
        if not self.classes:
            messagebox.showinfo("还没有类别",
                                "导出前先建类别：点工具栏「类别」新增，"
                                "否则 labels 里的类别号没有名字可对应。")
            return
        if self.dirty:
            self.save_current()

        opt = self._ask_export_options()
        if opt is None:
            return

        out = filedialog.askdirectory(title="选择 YOLO 导出目录")
        if not out:
            return
        self.config(cursor="watch")
        self.status.set("正在导出…")
        self.update_idletasks()
        try:
            stat = export_yolo(self.images, self.classes, out, self._load_for_export,
                               copy_images=opt["copy"], link_images=opt["link"])
        except Exception as e:
            self.config(cursor="")
            messagebox.showerror("导出失败", f"{e}\n\n{traceback.format_exc()}")
            return
        self.config(cursor="")

        msg = (f"图片 {stat['images']} 张\n框 {stat['boxes']} 个\n"
               f"空标注 {stat['empty']} 张（已写空 txt）\n")
        if opt["copy"]:
            msg += f"\n已复制图片 {stat['copied']} 张到 images\\\n外部训练前请划分独立验证集并配置 data.yaml。\n"
        else:
            msg += "\n未复制图片，只导出了标签。\n"
        msg += f"\n目录：{out}"
        messagebox.showinfo("导出完成", msg)

    def _ask_export_options(self):
        """导出前的两个勾选项。返回 dict，取消返回 None。"""
        win = tk.Toplevel(self)
        win.title("导出选项")
        win.geometry("420x210")
        win.transient(self)
        win.grab_set()

        v_copy = tk.BooleanVar(value=True)
        v_link = tk.BooleanVar(value=False)

        ttk.Label(win, text="导出为 YOLO 数据集", font=("Microsoft YaHei UI", 10, "bold")
                  ).pack(anchor="w", padx=14, pady=(12, 6))
        ttk.Checkbutton(win, text="同时把图片复制到 images\\（外部训练前需另划验证集）",
                        variable=v_copy).pack(anchor="w", padx=14)
        ttk.Checkbutton(win, text="用硬链接代替复制（仅同一块盘有效，省空间）",
                        variable=v_link).pack(anchor="w", padx=14, pady=(4, 0))
        ttk.Label(win, text="不复制图片时只会生成 labels\\ 和 classes.txt，\n"
                            "data.yaml 里的路径会指向当前图片目录。",
                  foreground="#666", justify="left").pack(anchor="w", padx=14, pady=(8, 0))

        res = {}

        def ok():
            res.update(copy=bool(v_copy.get()), link=bool(v_link.get()))
            win.destroy()

        bar = ttk.Frame(win)
        bar.pack(side="bottom", fill="x", padx=14, pady=10)
        ttk.Button(bar, text="开始导出", command=ok).pack(side="left")
        ttk.Button(bar, text="取消", command=win.destroy).pack(side="right")

        win.wait_window()
        return res if res else None

    def _load_for_export(self, path):
        """导出时读 json；若正是当前图且有未保存改动，用内存数据。"""
        if path == self.img_path:
            return [dict(b) for b in self.boxes], (self.W, self.H)
        jp = work_paths(self.folder, path)
        w = h = 0
        try:
            with Image.open(path) as im:
                w, h = im.size
        except Exception:
            return [], (1, 1)
        boxes = []
        if os.path.isfile(jp):
            try:
                with open(jp, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for b in data.get("boxes", []):
                    cb = clamp_box([b["x1"], b["y1"], b["x2"], b["y2"]], w, h)
                    if cb:
                        boxes.append({"cls": int(b.get("cls", 0)),
                                      **dict(zip(("x1", "y1", "x2", "y2"), cb))})
            except Exception as exc:
                raise ValueError(f"标注读取失败：{jp}") from exc
        return boxes, (w, h)


# --------------------------------------------------------------------------
# 自检 / 演示
# --------------------------------------------------------------------------

def make_demo(folder):
    os.makedirs(folder, exist_ok=True)
    from PIL import ImageFilter
    rng = np.random.default_rng(7)
    for k in range(6):
        w, h = 900, 480
        img = np.full((h, w), 24.0, dtype=np.float32)
        img += rng.normal(0, 3.0, size=(h, w)).astype(np.float32)
        for _ in range(rng.integers(3, 7)):
            bw = int(rng.integers(40, 160))
            bh = int(rng.integers(20, 70))
            x0 = int(rng.integers(10, w - bw - 10))
            y0 = int(rng.integers(10, h - bh - 10))
            img[y0:y0 + bh, x0:x0 + bw] += float(rng.integers(90, 190))
        # 常亮窄带 + 中心直流尖峰，模拟真实频谱图的干扰
        img[:, 60:63] += 70
        img[:, w // 2:w // 2 + 2] += 120
        img = np.clip(img, 0, 255).astype(np.uint8)
        pic = Image.fromarray(img).filter(ImageFilter.GaussianBlur(1.2))
        pic.convert("RGB").save(os.path.join(folder, f"demo_{k:02d}.png"))
    print("demo written to", folder)


def selftest():
    import shutil
    ok = True

    # 1. 造一张可控图
    w, h = 400, 200
    arr = np.full((h, w, 3), 20, dtype=np.uint8)
    arr[50:90, 100:180] = (220, 220, 220)      # 目标块
    im = Image.fromarray(arr)

    bb, used, ratio = wand_bbox(im, (120, 60), tol=40)
    print("wand bbox:", bb, "tol", used, "ratio %.3f" % ratio)
    if bb is None or abs(bb[0] - 100) > 2 or abs(bb[1] - 50) > 2 or abs(bb[2] - 180) > 2 or abs(bb[3] - 90) > 2:
        print("FAIL: wand bbox 不准")
        ok = False

    # 2. 点在背景上（应被判为漏到背景，而不是返回整张图）
    bb2, _, r2 = wand_bbox(im, (5, 5), tol=40)
    print("background click:", bb2, "ratio %.3f" % r2)
    if bb2 is not None:
        print("FAIL: 点背景不该出框")
        ok = False

    # 3. 大图性能：2000x1000，容差故意给大，触发自动降容差
    rng = np.random.default_rng(1)
    big = (np.full((1000, 2000), 30, dtype=np.int16)
           + rng.normal(0, 3, (1000, 2000))).clip(0, 255).astype(np.uint8)
    big[300:380, 900:1200] = 200
    t0 = time.time()
    bb3, used3, r3 = wand_bbox(big, (1000, 340), tol=60)
    dt = time.time() - t0
    print("big image: bbox", bb3, "tol", used3, "ratio %.3f" % r3, "%.1f ms" % (dt * 1000))
    if dt > 0.5:
        print("FAIL: 魔术棒太慢")
        ok = False

    # 4. 归一化
    y = boxes_to_yolo([{"cls": 0, "x1": 100, "y1": 50, "x2": 180, "y2": 90}], w, h)
    print("yolo:", y)

    # 4. 导出（临时目录放在脚本旁边，避免沙箱临时区不可写）
    td = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_selftest_tmp")
    shutil.rmtree(td, ignore_errors=True)
    try:
        imgdir = os.path.join(td, "imgs")
        os.makedirs(imgdir)
        Image.fromarray(arr).save(os.path.join(imgdir, "a.png"))
        Image.fromarray(arr).save(os.path.join(imgdir, "b.png"))
        files = list_images(imgdir)
        stat = export_yolo(files, ["sig", "noise"], os.path.join(td, "out"),
                           lambda p: ([{"cls": 0, "x1": 100, "y1": 50, "x2": 180, "y2": 90}]
                                      if p.endswith("a.png") else [], (w, h)))
        print("export:", stat)
        txt = open(os.path.join(td, "out", "labels", "a.txt"), encoding="utf-8").read().strip()
        print("a.txt:", txt)
        parts = txt.split()
        if len(parts) != 5 or parts[0] != "0":
            print("FAIL: yolo txt 格式不对")
            ok = False
        if not os.path.isfile(os.path.join(td, "out", "labels", "b.txt")):
            print("FAIL: 空图没有写空 txt")
            ok = False
        if not os.path.isfile(os.path.join(td, "out", "data.yaml")):
            print("FAIL: 没有 data.yaml")
            ok = False
    finally:
        shutil.rmtree(td, ignore_errors=True)

    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=None, help="启动时直接打开的图片目录")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--demo", metavar="DIR")
    ap.add_argument("--import-isat", nargs=2, metavar=("JSON_DIR", "IMAGE_DIR"),
                    help="把 ISAT 的 json 批量转成本工具标注")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    if args.demo:
        make_demo(args.demo)
        return
    if args.import_isat:
        jd, imd = args.import_isat
        imgs = list_images(imd)
        cp = os.path.join(imd, WORK_DIR, "classes.json")
        cls = []
        if os.path.isfile(cp):
            try:
                with open(cp, "r", encoding="utf-8") as f:
                    cls = json.load(f)
            except Exception:
                pass
        cls, stat = import_isat_jsons(jd, imd, imgs, cls, log=print)
        os.makedirs(os.path.join(imd, WORK_DIR), exist_ok=True)
        with atomic_json(cp) as f:
            json.dump(cls, f, ensure_ascii=False, indent=2)
        print("import:", stat)
        print("classes:", cls)
        return
    app = SpecBox()
    if args.folder and os.path.isdir(args.folder):
        app.after(200, lambda: app.open_path(args.folder))
    app.mainloop()


if __name__ == "__main__":
    main()
