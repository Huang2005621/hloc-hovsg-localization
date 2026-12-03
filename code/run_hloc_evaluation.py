"""检验入口：单帧、全序列、MeshLab 可视化。"""
import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import open3d as o3d
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from localize import (  # noqa: E402
    DEVICE, FEAT_H5, OUT_DIR, SCENE,
    load_camera, load_desc_map, load_images, load_poses,
    match_desc_gpu, pose_c2w, pose_error, solve_pnp,
)

FINAL = OUT_DIR.parent / "final"
RES_DIR = FINAL / "results"
VIS_DIR = FINAL / "visualization"


def log(msg=""):
    print(msg)


def make_context(args):
    """统一准备：相机/真值/图像/地图/特征读取函数。"""
    K, w, h, cam = load_camera()
    poses = load_poses()
    imgs = load_images()
    pts, dm, obj, fname, sem, sem_names = load_desc_map("scene")
    dmap_t = torch.from_numpy(np.ascontiguousarray(dm)).to(DEVICE)
    dmap_t = dmap_t / dmap_t.norm(dim=1, keepdim=True).clamp(min=1e-8)

    used = set()
    with np.load(OUT_DIR / f"desc_map_{SCENE}.npz") as z:
        if "frames_used" in z:
            used = set(int(x) for x in z["frames_used"])

    fd = h5py.File(str(FEAT_H5), "r")

    def get_feat(fid):
        name = imgs[fid].name
        kp = fd[name]["keypoints"][:].astype(np.float64)
        de = fd[name]["descriptors"][:].T.astype(np.float32)
        return kp, de, (fid in used)

    return {"K": K, "poses": poses, "imgs": imgs, "pts": pts,
            "dmap_t": dmap_t, "fname": fname, "get_feat": get_feat, "used": used}


def camera_axis_points(T_c2w, axis_len=0.12, pts_per_axis=24):
    """相机位姿画成三条轴（x 右、y 下、z 前）。"""
    o = T_c2w[:3, 3]
    basis = [T_c2w[:3, 0], T_c2w[:3, 1], T_c2w[:3, 2]]
    scales = [1.0, 0.7, 0.45]
    pts, cols = [], []
    for b, s in zip(basis, scales):
        b = b / (np.linalg.norm(b) + 1e-9)
        t = np.linspace(0.0, axis_len, pts_per_axis)[:, None]
        pts.append(o[None, :] + t * b[None, :])
        cols.append(np.tile(np.array([s, s, s]), (pts_per_axis, 1)))
    return np.vstack(pts), np.vstack(cols)


def build_camera_cloud(poses, base_color, axis_len=0.12):
    P, C = [], []
    for T in poses:
        p, c = camera_axis_points(T, axis_len=axis_len)
        P.append(p)
        C.append(c * np.array(base_color)[None, :])
    if not P:
        return None
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.vstack(P))
    pcd.colors = o3d.utility.Vector3dVector(np.clip(np.vstack(C), 0, 1))
    return pcd


def run_single(args, ctx):
    K, poses, imgs = ctx["K"], ctx["poses"], ctx["imgs"]
    pts, dmap_t, fname = ctx["pts"], ctx["dmap_t"], ctx["fname"]
    fid = args.frame
    if not (0 <= fid < len(imgs)):
        raise SystemExit(f"--frame 超出范围：0..{len(imgs)-1}")

    t_frame = time.perf_counter()
    t0 = time.perf_counter()
    kp, de, is_map_frame = ctx["get_feat"](fid)
    t_feat = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    qi, mi, _ = match_desc_gpu(de, dmap_t, ratio=args.ratio)
    t_match = (time.perf_counter() - t0) * 1000

    T_gt = pose_c2w(poses[fid])
    log("=" * 68)
    log(f"帧 {fid}（{'建图帧' if is_map_frame else '非建图帧'}） | 地图 {fname} | "
        f"地图点 {len(pts):,}")
    log(f"关键点 {len(kp)} | 2D-3D 对应 {len(qi)}")

    if len(qi) < 8:
        log("[FAIL] 对应不足 8 个，无法解算")
        return None

    t0 = time.perf_counter()
    res = solve_pnp(pts[mi[qi]], kp[qi], K, args.pnp_px)
    t_pnp = (time.perf_counter() - t0) * 1000
    t_total = (time.perf_counter() - t_frame) * 1000

    if res is None:
        log("[FAIL] PnP 未收敛")
        return None

    T_est, n_in = res
    te, re_ = pose_error(T_est, T_gt)
    d = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]))

    log(f"内点 {n_in} / {len(qi)} = {n_in/max(len(qi),1)*100:.1f}%")
    log(f"平移误差 {te*100:.2f} cm | 旋转误差 {re_:.2f}°")
    log(f"预测位置 (x,y,z) = {np.round(T_est[:3,3], 4).tolist()}")
    log(f"实际位置 (x,y,z) = {np.round(T_gt[:3,3], 4).tolist()}")
    log(f"两点直线距离 {d*100:.2f} cm")
    log(f"耗时 特征读入 {t_feat:.1f} ms | 匹配 {t_match:.1f} ms | "
        f"PnP {t_pnp:.1f} ms | 合计 {t_total:.1f} ms")
    log("-" * 68)
    log("实际位姿 T_gt (c2w, OpenCV 相机系):")
    log(np.array2string(T_gt, precision=5, suppress_small=True))
    log("预测位姿 T_est (c2w):")
    log(np.array2string(T_est, precision=5, suppress_small=True))
    log("=" * 68)

    RES_DIR.mkdir(parents=True, exist_ok=True)
    out = RES_DIR / f"pose_compare_frame{fid:04d}.txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"frame {fid} ({'map frame' if is_map_frame else 'non-map frame'})\n")
        f.write(f"map {fname} | map points {len(pts)}\n")
        f.write(f"keypoints {len(kp)} | correspondences {len(qi)} | inliers {n_in}\n")
        f.write(f"translation error {te*100:.3f} cm | rotation error {re_:.3f} deg\n")
        f.write(f"GT  position {np.round(T_gt[:3,3],5).tolist()}\n")
        f.write(f"EST position {np.round(T_est[:3,3],5).tolist()}\n\n")
        f.write("T_gt (c2w, OpenCV camera)\n")
        np.savetxt(f, T_gt, fmt="%.6f")
        f.write("\nT_est (c2w)\n")
        np.savetxt(f, T_est, fmt="%.6f")
    log(f"已写 {out}")
    return T_est, T_gt, te, re_


def eval_frames(args, ctx, frames, verbose=True):
    K, poses, pts = ctx["K"], ctx["poses"], ctx["pts"]
    dmap_t = ctx["dmap_t"]
    T = {"feat": [], "match": [], "pnp": [], "total": []}
    rows = []
    for fid in frames:
        t_all = time.perf_counter()
        t0 = time.perf_counter()
        kp, de, _ = ctx["get_feat"](fid)
        T["feat"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        qi, mi, _ = match_desc_gpu(de, dmap_t, ratio=args.ratio)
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
    return arr, T


def run_sequence(args, ctx):
    imgs = ctx["imgs"]
    if args.frames:
        frames = [int(x) for x in args.frames.split(",")]
    elif args.all_frames:
        frames = list(range(len(imgs)))
    else:
        frames = list(range(1, len(imgs), 2))  # 建图用偶数帧，这里只跑奇数帧

    arr, T = eval_frames(args, ctx, frames)
    ok = arr[:, 1] > 0
    err = arr[ok, 2] * 100 if ok.any() else np.array([])

    log("=" * 68)
    log(f"全序列评测 | 场景 {SCENE} | 地图 {ctx['fname']} {len(ctx['pts']):,} 点")
    log(f"帧数 {len(arr)}（{'全部 2000' if args.all_frames else '非建图帧'}） | "
        f"成功 {int(ok.sum())} | 成功率 {ok.mean()*100:.2f}%")
    if err.size:
        log(f"平移 均值 {err.mean():.2f} | 中位 {np.median(err):.2f} | "
            f"90% {np.percentile(err,90):.2f} | 最大 {err.max():.2f} cm")
        re_all = arr[ok, 3]
        log(f"旋转 均值 {re_all.mean():.2f}° | 中位 {np.median(re_all):.2f}° | "
            f"90% {np.percentile(re_all,90):.2f}° | 最大 {re_all.max():.2f}°")
        mr = arr[ok, 5] / np.maximum(arr[ok, 4], 1) * 100
        log(f"对应 中位 {np.median(arr[ok,4]):.0f} | 内点中位 {np.median(arr[ok,5]):.0f} | "
            f"内点率 {np.median(mr):.1f}%")
    for k, v in T.items():
        if not v:
            continue
        v = np.array(v)
        log(f"耗时 {k:6s} 均值 {v.mean():7.2f} ms | 中位 {np.median(v):7.2f} ms | "
            f"90% {np.percentile(v,90):7.2f} ms")
    if T["total"]:
        log(f"吞吐（单线程串行）≈ {1000/np.median(T['total']):.1f} FPS")
    log("=" * 68)

    RES_DIR.mkdir(parents=True, exist_ok=True)
    scope = "all2000" if args.all_frames else "odd1000"
    csv_path = RES_DIR / f"eval_{SCENE}_{scope}.csv"
    np.savetxt(csv_path, arr, delimiter=",",
               header="frame,success,trans_err_m,rot_err_deg,n_matches,n_inliers", comments="")
    summary = {
        "scene": SCENE, "map": ctx["fname"], "n_map": int(len(ctx["pts"])), "scope": scope,
        "n_frames": int(len(arr)), "success_rate": float(ok.mean()),
        "trans_mean_cm": float(err.mean()) if err.size else None,
        "trans_med_cm": float(np.median(err)) if err.size else None,
        "trans_p90_cm": float(np.percentile(err, 90)) if err.size else None,
        "trans_max_cm": float(err.max()) if err.size else None,
        "rot_med_deg": float(np.median(arr[ok, 3])) if ok.any() else None,
        "timings_ms": {k: float(np.median(v)) for k, v in T.items() if v},
    }
    (RES_DIR / f"eval_{SCENE}_{scope}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"已写 {csv_path}")
    return arr


def run_vis(args, ctx, arr=None):
    K, poses = ctx["K"], ctx["poses"]
    pts, dmap_t = ctx["pts"], ctx["dmap_t"]
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    if arr is None:
        frames = list(range(1, len(ctx["imgs"]), 2))  # 与评测一致：非建图帧
        arr, _ = eval_frames(args, ctx, frames, verbose=False)

    ids = arr[arr[:, 1] > 0, 0].astype(int)
    sel = ids[::max(args.vis_stride, 1)]
    log(f"[vis] 画 {len(sel)} 个相机（成功 {len(ids)} 帧，stride={args.vis_stride}）")

    T_gt, T_est = [], []
    for f in sel:
        kp, de, _ = ctx["get_feat"](f)
        qi, mi, _ = match_desc_gpu(de, dmap_t, ratio=args.ratio)
        if len(qi) < 8:
            continue
        res = solve_pnp(pts[mi[qi]], kp[qi], K, args.pnp_px)
        if res is None:
            continue
        T_gt.append(pose_c2w(poses[f]))
        T_est.append(res[0])

    gt_cloud = build_camera_cloud(T_gt, (0.10, 0.85, 0.20))
    pr_cloud = build_camera_cloud(T_est, (0.95, 0.10, 0.10))

    idx = np.random.default_rng(0).choice(
        len(pts), size=min(args.map_points, len(pts)), replace=False)
    mp = o3d.geometry.PointCloud()
    mp.points = o3d.utility.Vector3dVector(pts[idx])
    mp.colors = o3d.utility.Vector3dVector(np.tile([0.55, 0.55, 0.55], (len(idx), 1)))

    o3d.io.write_point_cloud(str(VIS_DIR / f"cameras_gt_{SCENE}.ply"), gt_cloud)
    o3d.io.write_point_cloud(str(VIS_DIR / f"cameras_pred_{SCENE}.ply"), pr_cloud)
    o3d.io.write_point_cloud(str(VIS_DIR / f"map_{SCENE}.ply"), mp)

    merged = o3d.geometry.PointCloud()
    merged.points = o3d.utility.Vector3dVector(np.vstack([
        np.asarray(gt_cloud.points), np.asarray(pr_cloud.points), np.asarray(mp.points)]))
    merged.colors = o3d.utility.Vector3dVector(np.vstack([
        np.asarray(gt_cloud.colors), np.asarray(pr_cloud.colors), np.asarray(mp.colors)]))
    o3d.io.write_point_cloud(str(VIS_DIR / f"all_{SCENE}.ply"), merged)
    log(f"[vis] 已写 {VIS_DIR}（all / map / cameras_gt / cameras_pred）")
    return arr


def warmup(ctx, n=3):
    """预热：首次调用含 CUDA 上下文/内核编译与 h5 冷读，不计入耗时统计。"""
    for fid in range(min(n, len(ctx["imgs"]))):
        kp, de, _ = ctx["get_feat"](fid)
        match_desc_gpu(de, ctx["dmap_t"], ratio=0.85)


def main():
    ap = argparse.ArgumentParser(description="HLoc + HOV-SG 重定位检验")
    ap.add_argument("--frame", type=int, default=None, help="只看某一帧")
    ap.add_argument("--frames", type=str, default=None, help="逗号分隔的帧号列表")
    ap.add_argument("--all-frames", action="store_true",
                    help="跑全部 2000 帧（含建图帧，偏乐观）")
    ap.add_argument("--vis", action="store_true", help="生成 MeshLab 可视化 ply")
    ap.add_argument("--vis-stride", type=int, default=5, help="每隔多少帧画一个相机")
    ap.add_argument("--map-points", type=int, default=60000, help="可视化里地图抽样点数")
    ap.add_argument("--ratio", type=float, default=0.85, help="描述子比值检验阈值")
    ap.add_argument("--pnp-px", type=float, default=3.0, help="RANSAC 重投影阈值（像素）")
    args = ap.parse_args()

    ctx = make_context(args)
    log(f"[入口] 场景 {SCENE} | 图像 {len(ctx['imgs'])} 帧 | "
        f"地图 {ctx['fname']} {len(ctx['pts']):,} 点 | 设备 {DEVICE}")
    if ctx["used"]:
        log(f"[入口] 建图帧 {len(ctx['used'])} 个（偶数帧）；只跑奇数帧可避免泄漏")

    warmup(ctx)

    if args.frame is not None:
        run_single(args, ctx)
        if args.vis:
            run_vis(args, ctx)
        return 0

    arr = run_sequence(args, ctx)
    if args.vis:
        run_vis(args, ctx, arr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
