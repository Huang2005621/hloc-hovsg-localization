"""构建 2D-3D 描述子地图：深度反投影 -> 体素聚合 -> 吸附 HOV-SG 点云。"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from localize import (  # noqa: E402
    BASE, IMG_DIR, FEAT_H5, HOVSG_DIR, OUT_DIR,
    load_camera, load_map, load_poses, load_images, pose_c2w,
)

MAX_DEPTH = 6.0
MIN_DEPTH = 0.1


def kp_to_3d(kp, depth, K, w, h):
    """关键点 + 深度 -> 相机系 3D。深度取 3x3 中值，抑制空洞。"""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = np.clip(np.round(kp[:, 0]).astype(int), 0, w - 1)
    v = np.clip(np.round(kp[:, 1]).astype(int), 0, h - 1)
    pad = np.pad(depth, 1, mode="edge")
    stack = np.stack([pad[v + dy, u + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 0)
    z = np.median(stack, axis=0).astype(np.float32)
    ok = (z > MIN_DEPTH) & (z < MAX_DEPTH)
    pc = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], 1)
    return pc, ok


def vkey(P, voxel):
    """把坐标压成 int64 体素键（房间范围内安全：偏移 1024 后 < 2^20）。"""
    idx = np.floor(P / voxel).astype(np.int64) + 1024
    return (idx[:, 0] << 40) | (idx[:, 1] << 20) | idx[:, 2]


def reduce_chunk(P, D, voxel):
    k = vkey(P, voxel)
    uq, inv = np.unique(k, return_inverse=True)
    n = len(uq)
    cnt = np.bincount(inv, minlength=n).astype(np.float32)
    sums = np.empty((n, 256), dtype=np.float32)
    for i in range(256):
        sums[:, i] = np.bincount(inv, weights=D[:, i], minlength=n)
    xyz = np.stack(
        [np.bincount(inv, weights=P[:, j], minlength=n) for j in range(3)], 1
    ).astype(np.float64)
    return uq, sums, cnt, xyz


def merge_all(chunks):
    keys = np.concatenate([c[0] for c in chunks])
    sums = np.concatenate([c[1] for c in chunks])
    cnts = np.concatenate([c[2] for c in chunks])
    xyzs = np.concatenate([c[3] for c in chunks])

    uq, inv = np.unique(keys, return_inverse=True)
    n = len(uq)
    cnt = np.bincount(inv, weights=cnts, minlength=n)
    sums2 = np.empty((n, 256), dtype=np.float64)
    for i in range(256):
        sums2[:, i] = np.bincount(inv, weights=sums[:, i], minlength=n)
    xyz = np.stack(
        [np.bincount(inv, weights=xyzs[:, j], minlength=n) for j in range(3)], 1
    )
    return uq, sums2, cnt, xyz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame-stride", type=int, default=2, help="建图用帧的步长，2=偶数帧")
    ap.add_argument("--frame-start", type=int, default=0, help="建图帧区间起点(含)")
    ap.add_argument("--frame-end", type=int, default=-1, help="建图帧区间终点(含)，-1=到最后一帧")
    ap.add_argument("--voxel", type=float, default=0.03, help="体素边长(m)，与 HOV-SG 一致")
    ap.add_argument("--min-obs", type=int, default=2, help="体素最少观测帧数")
    ap.add_argument("--snap-tol", type=float, default=0.06, help="吸附到 HOV-SG 点的最大距离(m)")
    ap.add_argument("--map", default="hovsg_all",
                    choices=["hovsg_all", "hovsg_full", "hovsg_obj", "replica"],
                    help="吸附到哪种地图：hovsg_all=全景点云+实例，hovsg_full=仅结构，replica=真值网格(对照)")
    ap.add_argument("--chunk", type=int, default=120, help="每批处理帧数（控内存）")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 帧（调试）")
    ap.add_argument("--out", default="desc_map_v3.npz")
    args = ap.parse_args()

    t_start = time.perf_counter()
    K, w, h, _ = load_camera()
    poses = load_poses()
    imgs = load_images()
    frames = list(range(0, len(imgs), args.frame_stride))
    _end = len(imgs) - 1 if args.frame_end < 0 else args.frame_end
    frames = [f for f in frames
              if args.frame_start <= f <= _end]
    if args.limit:
        frames = frames[:args.limit]

    print("=" * 72)
    print(f"建图 2D-3D 描述子地图 | 帧 {len(frames)} 个 (stride {args.frame_stride}) "
          f"voxel {args.voxel} min_obs {args.min_obs}")

    chunks = []
    n_landmark = 0
    t0 = time.perf_counter()
    with h5py.File(FEAT_H5, "r") as fd:
        for s in range(0, len(frames), args.chunk):
            batch = frames[s:s + args.chunk]
            Ps, Ds = [], []
            for fid in batch:
                name = imgs[fid].name
                if name not in fd:
                    continue
                dep = cv2.imread(str(IMG_DIR / f"depth{fid:06d}.png"), cv2.IMREAD_UNCHANGED)
                if dep is None:
                    continue
                depth = dep.astype(np.float32) / 6553.5
                kp = fd[name]["keypoints"][:]
                desc = fd[name]["descriptors"][:].T.astype(np.float32)  # (N,256)
                if len(kp) != len(desc):
                    continue
                pc, ok = kp_to_3d(kp, depth, K, w, h)
                if ok.sum() < 20:
                    continue
                T = pose_c2w(poses[fid])
                pw = pc[ok] @ T[:3, :3].T + T[:3, 3]
                Ps.append(pw.astype(np.float64))
                Ds.append(desc[ok])
            if not Ps:
                continue
            P = np.vstack(Ps)
            D = np.vstack(Ds)
            n_landmark += len(P)
            chunks.append(reduce_chunk(P, D, args.voxel))
            print(f"  批次 {s//args.chunk + 1}: 帧 {batch[0]}~{batch[-1]} "
                  f"地标 {len(P)} 累计 {n_landmark} | {time.perf_counter()-t0:.1f}s", flush=True)

    keys, sums, cnts, xyz = merge_all(chunks)
    print(f"\n原始地标 {n_landmark} -> 体素 {len(keys)} 个 | 耗时 {time.perf_counter()-t0:.1f}s")

    P = xyz / cnts[:, None]
    keep = cnts >= args.min_obs
    P, sums, cnts = P[keep], sums[keep], cnts[keep]
    print(f"保留观测 >= {args.min_obs} 的体素: {len(P)} 个 "
          f"({len(P)/len(keep)*100:.1f}%) | 观测次数中位 {np.median(cnts):.0f}")

    desc = sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-8)
    desc = desc.astype(np.float32)

    print(f"\n吸附到 HOV-SG 点云 ({args.map}) ...", flush=True)
    map_pts, map_obj = load_map(args.map, max_points=None, seed=0)
    tree = cKDTree(map_pts)
    dist, idx = tree.query(P, k=1, workers=-1)
    near = dist <= args.snap_tol
    print(f"  吸附成功 {near.sum()}/{len(P)} = {near.mean()*100:.1f}% "
          f"| 距离中位 {np.median(dist)*100:.1f} mm | p95 {np.percentile(dist,95)*100:.1f} mm")

    final_pts = map_pts[idx[near]].astype(np.float32)
    final_desc = desc[near]
    final_obs = cnts[near].astype(np.int32)
    final_obj = map_obj[idx[near]].astype(np.int32) if map_obj is not None \
        else np.full(near.sum(), -1, np.int32)
    final_dist = dist[near].astype(np.float32)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / args.out
    np.savez_compressed(
        out_path,
        points=final_pts, desc=final_desc, n_obs=final_obs,
        obj=final_obj, snap_dist=final_dist,
        frames_used=np.array(frames, dtype=np.int32),
        voxel=np.array([args.voxel], np.float32),
        frame_stride=np.array([args.frame_stride], np.int32),
        min_obs=np.array([args.min_obs], np.int32),
        map_kind=np.array([args.map]),
    )

    print("\n" + "=" * 72)
    print(f"地图点数 {len(final_pts)}")
    print(f"  包围盒 {final_pts.min(0).round(3)} ~ {final_pts.max(0).round(3)}")
    print(f"  有实例 ID 的点 {int((final_obj >= 0).sum())} 个 "
          f"({(final_obj >= 0).mean()*100:.1f}%)")
    print(f"  描述子归一化 max 偏差 {abs(np.linalg.norm(final_desc, axis=1)-1).max():.2e}")
    print(f"  已保存 {out_path}")
    print(f"总耗时 {time.perf_counter()-t_start:.1f}s")
    print("=" * 72)

    # 基本自检：地标必须落在房间内
    lo, hi = map_pts.min(0) - 0.2, map_pts.max(0) + 0.2
    inside = np.all((final_pts >= lo) & (final_pts <= hi), axis=1).mean()
    if inside < 0.95:
        print(f"[FAIL] 落在房间包围盒内的点只有 {inside*100:.1f}%，预期 >95%")
        sys.exit(1)
    if len(final_pts) < 5000:
        print(f"[FAIL] 地图点太少 ({len(final_pts)})，无法支撑定位")
        sys.exit(1)
    print(f"[PASS] 落在房间内 {inside*100:.1f}%，点数 {len(final_pts)}")


if __name__ == "__main__":
    main()
