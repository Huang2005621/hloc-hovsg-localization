"""在线延迟与精度测量（含 JPEG 解码、SuperPoint 前向）。"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from localize import (  # noqa: E402
    CAM, DESC_MAP_FILES, DEVICE, OUT_DIR, SCENE,
    load_camera, load_desc_map, load_images, load_poses,
    match_desc_gpu, pose_c2w, pose_error, solve_pnp,
)

sys.path.insert(0, "/mnt/d/Hierarchical-Localization-master")


def build_superpoint():
    from hloc.extractors.superpoint import SuperPoint
    model = SuperPoint({"nms_radius": 4, "keypoint_threshold": 0.005,
                        "max_keypoints": -1, "remove_borders": 4,
                        "fix_sampling": False}).to(DEVICE).eval()
    return model


def read_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def infer(model, gray, sync=True):
    if sync:
        torch.cuda.synchronize()
    t = torch.from_numpy(gray).float().div(255.0)[None, None].to(DEVICE)
    with torch.no_grad():
        out = model({"image": t})
    if sync:
        torch.cuda.synchronize()
    kp = out["keypoints"][0].cpu().numpy()
    sc = out["scores"][0].cpu().numpy()
    de = out["descriptors"][0].cpu().numpy().T  # (N,256)
    return kp, sc, de


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--offset", type=int, default=1)
    ap.add_argument("--ratio", type=float, default=0.85)
    ap.add_argument("--pnp-px", type=float, default=3.0)
    ap.add_argument("--no-sync", action="store_true",
                    help="不做 cuda 同步（用于展示错误口径，结果偏小）")
    ap.add_argument("--preload", action="store_true",
                    help="先把图像读进内存，只计时前向+匹配+PnP（模拟机载相机取流，不含磁盘 I/O）")
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args()

    K, w, h, cam = load_camera()
    poses = load_poses()
    imgs = load_images()
    pts, dm, obj, fname, sem, sem_names = load_desc_map("scene")
    dmap_t = torch.from_numpy(np.ascontiguousarray(dm)).to(DEVICE)
    dmap_t = dmap_t / dmap_t.norm(dim=1, keepdim=True).clamp(min=1e-8)

    print(f"[online] 场景 {SCENE} | 地图 {fname} {len(pts):,} 点 | 设备 {DEVICE} "
          f"| sync={not args.no_sync}")

    model = build_superpoint()

    frames = list(range(args.offset, len(imgs), args.stride))[:args.limit]
    cache = {}
    if args.preload:
        for fid in frames:
            cache[fid] = read_gray(imgs[fid])
        print(f"[online] 已预载 {len(cache)} 帧到内存（{sum(v.nbytes for v in cache.values())/1e6:.0f} MB），"
              f"decode 段不计时")
    for fid in frames[:args.warmup]:
        infer(model, cache.get(fid) if args.preload else read_gray(imgs[fid]),
              sync=not args.no_sync)

    T = {k: [] for k in ("decode", "forward", "match", "pnp", "total")}
    rows = []
    for fid in frames:
        t_all = time.perf_counter()

        if args.preload:
            gray = cache[fid]
        else:
            t0 = time.perf_counter()
            gray = read_gray(imgs[fid])
            T["decode"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        kp, sc, de = infer(model, gray, sync=not args.no_sync)
        T["forward"].append((time.perf_counter() - t0) * 1000)

        if len(kp) < 8:
            rows.append((fid, 0, 0, 0, 0, 0))
            T["total"].append((time.perf_counter() - t_all) * 1000)
            continue

        t0 = time.perf_counter()
        qi, mi, _ = match_desc_gpu(de.astype(np.float32), dmap_t, ratio=args.ratio)
        T["match"].append((time.perf_counter() - t0) * 1000)

        if len(qi) < 8:
            rows.append((fid, 0, 0, 0, len(qi), 0))
            T["total"].append((time.perf_counter() - t_all) * 1000)
            continue

        t0 = time.perf_counter()
        res = solve_pnp(pts[mi[qi]], kp[qi], K, args.pnp_px)
        T["pnp"].append((time.perf_counter() - t0) * 1000)
        T["total"].append((time.perf_counter() - t_all) * 1000)

        if res is None:
            rows.append((fid, 0, 0, 0, len(qi), 0))
            continue
        te, re_ = pose_error(res[0], pose_c2w(poses[fid]))
        rows.append((fid, 1, te, re_, len(qi), res[1]))

    arr = np.array(rows, dtype=np.float64)
    ok = arr[:, 1] > 0
    err = arr[ok, 2] * 100

    print("=" * 64)
    print(f"帧数 {len(arr)} | 成功 {int(ok.sum())} | 成功率 {ok.mean()*100:.2f}%")
    if err.size:
        print(f"平移 中位 {np.median(err):.2f} cm | 90% {np.percentile(err, 90):.2f} cm")
        print(f"旋转 中位 {np.median(arr[ok, 3]):.2f}°")
        print(f"对应 中位 {np.median(arr[ok, 4]):.0f} | 内点 中位 {np.median(arr[ok, 5]):.0f}")
    print("-" * 64)
    for k, v in T.items():
        if not v:
            print(f"耗时 {k:8s} ——（本口径不测该段）")
            continue
        v = np.array(v)
        print(f"耗时 {k:8s} 均值 {v.mean():7.2f} ms | 中位 {np.median(v):7.2f} ms "
              f"| 90% {np.percentile(v, 90):7.2f} ms")
    tot = np.array(T["total"])
    print(f"吞吐（单线程串行）≈ {1000/np.median(tot):.1f} FPS")
    print("=" * 64)

    tag = f"online_{SCENE}_s{args.stride}n{args.limit}" \
          + ("_nosync" if args.no_sync else "") + ("_preload" if args.preload else "")
    np.savetxt(OUT_DIR / f"{tag}.csv", arr, delimiter=",",
               header="frame,success,trans_err_m,rot_err_deg,n_matches,n_inliers", comments="")
    summary = {
        "scene": SCENE, "map": fname, "n_map": int(len(pts)),
        "n_frames": int(len(arr)), "success_rate": float(ok.mean()),
        "trans_med_cm": float(np.median(err)) if err.size else None,
        "trans_p90_cm": float(np.percentile(err, 90)) if err.size else None,
        "timings_ms": {k: float(np.median(v)) for k, v in T.items()},
        "sync": not args.no_sync,
    }
    (OUT_DIR / f"{tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print(f"结果已存 {OUT_DIR / (tag + '.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
