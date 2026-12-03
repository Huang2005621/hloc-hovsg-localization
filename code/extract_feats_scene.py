"""按场景抽取 SuperPoint 特征，输出 HLoc h5 格式。"""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

HLOC = "/mnt/d/Hierarchical-Localization-master"
import sys
sys.path.insert(0, HLOC)
from hloc.extractors.superpoint import SuperPoint  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-keypoints", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ref-stats", default="/mnt/d/dataset/office0/outputs/"
                                           "feats-superpoint-n4096-rmax1600.h5")
    args = ap.parse_args()

    root = Path(args.scene_root)
    res = root / "results"
    imgs = sorted([p for p in res.iterdir() if p.name.startswith("frame")],
                  key=lambda p: p.name)
    if args.limit:
        imgs = imgs[:args.limit]
    print(f"场景 {root.name} | RGB 帧 {len(imgs)}")
    n_dep = len([p for p in res.iterdir() if p.name.startswith("depth")])
    print(f"深度帧 {n_dep} | 轨迹 {len((root/'traj.txt').read_text().splitlines())} 行")

    model = SuperPoint({"max_keypoints": args.max_keypoints,
                        "keypoint_threshold": 0.005,
                        "nms_radius": 4, "remove_borders": 4,
                        "fix_sampling": False}).eval().to("cuda")

    def infer(path):
        """复刻 HLoc 的预处理：灰度 -> [0,1] float -> 补边到 8 的倍数。"""
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f"读不到 {path}")
        h0, w0 = img.shape
        img = img.astype(np.float32) / 255.0
        ph, pw = (-h0) % 8, (-w0) % 8
        if ph or pw:
            img = np.pad(img, ((0, ph), (0, pw)), mode="constant")
        t = torch.from_numpy(img)[None, None].to("cuda")
        pred = model({"image": t})
        kp = pred["keypoints"][0].cpu().numpy().astype(np.float32)
        sc = pred["scores"][0].cpu().numpy().astype(np.float32)
        de = pred["descriptors"][0].cpu().numpy().astype(np.float32)
        return kp, sc, de, (w0, h0)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = []
    t0 = time.perf_counter()
    with h5py.File(out, "w") as f, torch.no_grad():
        for i, p in enumerate(imgs):
            kp, sc, de, (w, h) = infer(p)
            g = f.create_group(p.name)
            g.create_dataset("keypoints", data=kp)
            g.create_dataset("scores", data=sc)
            g.create_dataset("descriptors", data=de)
            g.create_dataset("image_size", data=np.array([w, h], np.int32))
            counts.append(len(kp))
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(imgs)}  中位 {np.median(counts[-500:]):.0f} kp  "
                      f"{(time.perf_counter()-t0):.1f}s", flush=True)

    counts = np.array(counts)
    dt = time.perf_counter() - t0
    print(f"\n完成 {len(imgs)} 帧，用时 {dt:.1f}s（{dt/len(imgs)*1000:.1f} ms/帧）")
    print(f"关键点 中位 {np.median(counts):.0f} | 最小 {counts.min()} | 最大 {counts.max()}")

    # 自检
    print("\n判据")
    fails = 0

    def check(cond, msg):
        nonlocal fails
        print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")
        fails += 0 if cond else 1

    with h5py.File(out, "r") as f:
        check(len(f.keys()) == len(imgs), f"帧数一致 {len(f.keys())}/{len(imgs)}")
        bad = 0
        kp_ok = True
        nrm = []
        for k in list(f.keys())[:50]:
            g = f[k]
            kp = g["keypoints"][:]
            w, h = g["image_size"][:]
            if len(kp) and (kp[:, 0].max() >= w or kp[:, 1].max() >= h
                            or kp.min() < 0):
                kp_ok = False
            if g["descriptors"].shape[0] != 256:
                bad += 1
            d = g["descriptors"][:].T[:5]
            nrm.append(np.linalg.norm(d, axis=1).mean())
        check(kp_ok, "关键点落在图像范围内")
        check(bad == 0, f"描述子维度 256（异常 {bad} 个）")
        check(abs(np.mean(nrm) - 1) < 0.02, f"描述子已归一化 |d|={np.mean(nrm):.4f}")
        check(300 <= np.median(counts) <= 3000,
              f"关键点中位在 300~3000（{np.median(counts):.0f}）")

    ref = Path(args.ref_stats)
    if ref.exists():
        with h5py.File(ref, "r") as f:
            ks = [k for k in f.keys() if k.startswith("frame")][:300]
            rc = np.array([f[k]["descriptors"].shape[1] for k in ks])
        print(f"\n与 office0 对比：office0 中位 {np.median(rc):.0f} kp / "
              f"本场景 {np.median(counts):.0f} kp")

    json.dump({"scene": root.name, "n_frames": len(imgs),
               "kp_median": float(np.median(counts)),
               "kp_min": int(counts.min()), "kp_max": int(counts.max()),
               "ms_per_frame": dt / len(imgs) * 1000},
              open(str(out) + ".json", "w"), indent=1)
    print(f"\n已存 {out}")
    print("结果：" + ("全部通过" if fails == 0 else f"{fails} 项未通过"))
    return fails


if __name__ == "__main__":
    sys.exit(main())
