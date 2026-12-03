"""建观测索引：记录每个建图帧能看到哪些地图点。"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from localize import OUT_DIR, SCENE, load_camera, load_desc_map, load_images, load_poses, pose_c2w  # noqa: E402
from retrieval import load_depth, visible_points  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tol", type=float, default=0.05)
    args = ap.parse_args()

    K, w, h, cam = load_camera()
    pts, dm, obj, fname, sem, _ = load_desc_map("scene")
    imgs = load_images()
    poses = load_poses()
    frame_ids = np.arange(0, len(imgs), 2, dtype=np.int32)   # 建图帧 = 偶数帧
    if args.limit:
        frame_ids = frame_ids[:args.limit]
    print(f"[观测索引] 场景 {SCENE} | 地图 {len(pts):,} 点 | 建图帧 {len(frame_ids)} | tol {args.tol} m")

    parts, offsets = [], [0]
    t0 = time.perf_counter()
    counts = []
    for n, fid in enumerate(frame_ids):
        dep = load_depth(imgs[fid].parent / f"depth{fid:06d}.png")
        vi = visible_points(pose_c2w(poses[fid]), dep, K, pts, tol=args.tol)
        parts.append(vi.astype(np.int32))
        offsets.append(offsets[-1] + len(vi))
        counts.append(len(vi))
        if (n + 1) % 200 == 0:
            print(f"  {n+1}/{len(frame_ids)}  {(time.perf_counter()-t0):.1f}s  "
                  f"可见中位 {np.median(counts[-200:]):,.0f}", flush=True)
    dt = time.perf_counter() - t0

    indices = np.concatenate(parts) if parts else np.zeros(0, np.int32)
    offsets = np.array(offsets, dtype=np.int32)
    out = OUT_DIR / f"obs_index_{SCENE}.npz"
    np.savez_compressed(out, indices=indices, offsets=offsets, frame_ids=frame_ids)

    counts = np.array(counts)
    print("\n判据")
    fails = 0

    def check(cond, msg):
        nonlocal fails
        print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")
        fails += 0 if cond else 1

    check(len(offsets) == len(frame_ids) + 1,
          f"offsets 长度 {len(offsets)} == 帧数+1 {len(frame_ids)+1}")
    check(counts.min() >= 500,
          f"每帧可见点 最小 {counts.min():,} / 中位 {np.median(counts):,.0f} / "
          f"最大 {counts.max():,}（应 >=500）")
    cover = len(np.unique(indices)) / len(pts)
    if args.limit:
        print(f"  [info] 冒烟模式（{len(frame_ids)} 帧），覆盖 {cover*100:.1f}%，跳过覆盖判据")
    else:
        check(cover > 0.90, f"地图点被至少一帧覆盖 {cover*100:.1f}%（应 >90%）")

    meta = {"scene": SCENE, "n_frames": int(len(frame_ids)), "n_points": int(len(pts)),
            "visible_med": float(np.median(counts)), "visible_min": int(counts.min()),
            "coverage": float(cover), "seconds": dt, "tol": args.tol, "fails": fails}
    (OUT_DIR / f"obs_index_{SCENE}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n耗时 {dt:.1f}s（{dt/len(frame_ids)*1000:.0f} ms/帧，含深度解码）| 已存 {out}")
    print("结果：" + ("全部通过" if fails == 0 else f"{fails} 项未通过"))
    return fails


if __name__ == "__main__":
    sys.exit(main())
