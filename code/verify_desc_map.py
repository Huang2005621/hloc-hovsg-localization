"""描述子地图验收：结构、覆盖、2D-3D 匹配、端到端。"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import open3d as o3d
import torch
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from localize import (  # noqa: E402
    BASE, IMG_DIR, FEAT_H5, HOVSG_DIR, OUT_DIR,
    load_camera, load_poses, load_images, pose_c2w, pose_w2c, solve_pnp, pose_error,
)


def top2_match(Q, M, chunk=40000):
    """归一化描述子 -> 余弦相似度，取全局 top-2（分块合并）。"""
    dev = Q.device
    nq = Q.shape[0]
    best_sim = torch.full((nq,), -2.0, device=dev)
    second_sim = torch.full((nq,), -2.0, device=dev)
    best_idx = torch.zeros(nq, dtype=torch.long, device=dev)
    for off in range(0, M.shape[0], chunk):
        blk = M[off:off + chunk]
        sim = Q @ blk.T
        v, i = sim.topk(2, dim=1)
        old_best, old_second = best_sim.clone(), second_sim.clone()
        mask = v[:, 0] > old_best
        best_sim = torch.where(mask, v[:, 0], old_best)
        best_idx = torch.where(mask, i[:, 0] + off, best_idx)
        second_sim = torch.where(
            mask, torch.maximum(old_best, v[:, 1]), torch.maximum(old_second, v[:, 0])
        )
    return best_sim, second_sim, best_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map-file", default="desc_map_v3.npz")
    ap.add_argument("--n-frames", type=int, default=15, help="验证用查询帧数")
    ap.add_argument("--ratio", type=float, default=0.85, help="Lowe 比值阈值")
    ap.add_argument("--px", type=float, default=5.0, help="重投影正确阈值(px)")
    ap.add_argument("--pnp-px", type=float, default=3.0)
    args = ap.parse_args()

    ok_all = True

    def check(name, cond, detail=""):
        nonlocal ok_all
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)
        ok_all = ok_all and bool(cond)

    print("=" * 72)
    print("描述子地图验收")
    print("=" * 72)

    p = OUT_DIR / args.map_file
    if not p.exists():
        print(f"[FAIL] 找不到 {p}")
        sys.exit(1)
    z = np.load(p)
    P = z["points"].astype(np.float64)
    D = z["desc"].astype(np.float32)
    obs = z["n_obs"]
    obj = z["obj"]
    snap = z["snap_dist"]
    stride = int(z["frame_stride"][0])
    print(f"地图 {args.map_file}: {len(P)} 点 | 建图 stride={stride} "
          f"voxel={float(z['voxel'][0])} min_obs={int(z['min_obs'][0])}")

    # A. 结构
    map_pts, _ = None, None
    hov = np.asarray(o3d.io.read_point_cloud(str(HOVSG_DIR / "full_pcd.ply")).points)
    lo, hi = hov.min(0) - 0.2, hov.max(0) + 0.2
    inside = np.all((P >= lo) & (P <= hi), axis=1).mean()
    check("点在房间包围盒内(>95%)", inside > 0.95, f"{inside*100:.2f}%")

    ln = np.linalg.norm(D, axis=1)
    check("描述子已归一化", abs(ln - 1).max() < 1e-4, f"最大偏差 {abs(ln-1).max():.2e}")
    check("观测次数 >= min_obs", obs.min() >= int(z["min_obs"][0]),
          f"中位 {int(np.median(obs))} 最大 {obs.max()}")
    check("吸附距离合理(p95<60mm)", np.percentile(snap, 95) < 0.06,
          f"中位 {np.median(snap)*1000:.1f}mm p95 {np.percentile(snap,95)*1000:.1f}mm")
    print(f"[INFO] 挂到 HOV-SG 实例的点 {int((obj >= 0).sum())} 个 "
          f"({(obj >= 0).mean()*100:.1f}%) —— 多数地标落在墙面/地板，比例低属正常")

    # B. 覆盖
    tree = cKDTree(P)
    d_hov, _ = tree.query(hov, k=1, workers=-1)
    cov = (d_hov <= 0.05).mean()
    print(f"[INFO] HOV-SG 全景点云被描述子覆盖 {cov*100:.1f}% (5cm 内)")

    # C. 2D-3D 匹配（未参与建图的帧）
    K, w, h, _ = load_camera()
    poses = load_poses()
    imgs = load_images()
    query = [f for f in range(len(imgs)) if f % stride != 0][:args.n_frames]
    print(f"\n查询帧 {len(query)} 个（均未参与建图）: {query[:6]}...")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    M = torch.from_numpy(D).to(dev)
    M = M / M.norm(dim=1, keepdim=True)

    rows = []
    with h5py.File(FEAT_H5, "r") as fd:
        for fid in query:
            name = imgs[fid].name
            if name not in fd:
                continue
            kp = fd[name]["keypoints"][:]
            qd = fd[name]["descriptors"][:].T.astype(np.float32)
            Q = torch.from_numpy(qd).to(dev)
            Q = Q / Q.norm(dim=1, keepdim=True)

            t0 = time.perf_counter()
            bsim, ssim, bidx = top2_match(Q, M)
            t_match = (time.perf_counter() - t0) * 1000

            db = torch.sqrt(torch.clamp(2 - 2 * bsim, min=0))
            ds = torch.sqrt(torch.clamp(2 - 2 * ssim, min=0))
            ratio = (db / torch.clamp(ds, min=1e-8)).cpu().numpy()
            keep = ratio < args.ratio
            if keep.sum() < 8:
                rows.append((fid, 0, 0.0, 0.0, -1.0, 0, t_match))
                continue

            qi = np.where(keep)[0]
            mi = bidx.cpu().numpy()[qi]
            X = P[mi]
            x2 = kp[qi]

            T_gt = pose_c2w(poses[fid])
            T_w2c = np.linalg.inv(T_gt)
            cam = X @ T_w2c[:3, :3].T + T_w2c[:3, 3]
            zc = cam[:, 2]
            uv = (cam @ K.T)[:, :2] / np.where(np.abs(zc)[:, None] > 1e-6, zc[:, None], 1e-6)
            err = np.linalg.norm(uv - x2, axis=1)
            front = zc > 0.1
            correct = (err < args.px) & front
            cr = correct.mean()

            res = solve_pnp(X, x2, K, args.pnp_px) if len(X) >= 8 else None
            if res is None:
                rows.append((fid, 0, cr, 0.0, -1.0, int(keep.sum()), t_match))
            else:
                te, re_ = pose_error(res[0], T_gt)
                rows.append((fid, 1, cr, te, re_, int(keep.sum()), t_match))

    arr = np.array([r[:6] for r in rows], dtype=np.float64)
    tm = np.array([r[6] for r in rows])

    print(f"\n{'帧':>5}{'匹配':>8}{'几何正确率':>12}{'成功':>6}{'平移cm':>10}{'旋转°':>9}{'匹配ms':>10}")
    for r in rows:
        print(f"{int(r[0]):>5}{int(r[5]):>8}{r[2]*100:>11.1f}%{int(r[1]):>6}"
              f"{r[3]*100:>10.2f}{r[4]:>9.2f}{r[6]:>10.0f}")

    match_counts = arr[:, 5]
    crs = arr[:, 2]
    succ = arr[:, 1] > 0
    check("比值检验后匹配数(中位>=50)", np.median(match_counts) >= 50,
          f"中位 {np.median(match_counts):.0f} 最小 {match_counts.min():.0f}")
    check("2D-3D 几何正确率(中位>=15%)", np.median(crs) >= 0.15,
          f"中位 {np.median(crs)*100:.1f}% 最高 {crs.max()*100:.1f}%")

    # D. 端到端
    if succ.any():
        te = arr[succ, 3] * 100
        re_ = arr[succ, 4]
        print(f"\nPnP: 成功 {int(succ.sum())}/{len(arr)} | "
              f"平移 中位 {np.median(te):.2f}cm 均值 {te.mean():.2f}cm 90% {np.percentile(te,90):.2f}cm "
              f"最大 {te.max():.2f}cm")
        print(f"     旋转 中位 {np.median(re_):.2f}° 均值 {re_.mean():.2f}° 最大 {re_.max():.2f}°")
        print(f"     匹配耗时 中位 {np.median(tm):.0f} ms（GPU 暴力检索）")
        check("PnP 成功率(>=80%)", succ.mean() >= 0.8, f"{succ.mean()*100:.0f}%")
        check("PnP 平移中位(<10cm)", np.median(te) < 10, f"{np.median(te):.2f}cm")
    else:
        check("PnP 至少成功一帧", False, "全部失败")

    print("\n" + "=" * 72)
    print(f"验收结果：{'全部通过，可进入第 2 步' if ok_all else '存在失败项，先修再继续'}")
    print("=" * 72)
    if not ok_all:
        sys.exit(1)


if __name__ == "__main__":
    main()
