"""定位主链路：selftest 自检与 eval 评测（map3d 盲定位）。"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import open3d as o3d
import torch
from scipy.spatial import cKDTree

# 场景由环境变量覆盖，默认 office0
BASE = Path(os.environ.get("BASE", "/mnt/d/dataset"))
SCENE = os.environ.get("SCENE", "office0")


def _scene_paths(scene):
    """返回该场景的 (数据根, HOV-SG 产物目录, 特征 h5, 轨迹, 网格, 参考帧匹配 h5)。"""
    if scene == "office0":
        root = BASE / "office0"
        return (root, BASE / "office0/hovsg_output/replica/office0",
                root / "outputs/feats-superpoint-n4096-rmax1600.h5",
                root / "traj.txt", BASE / "office0_mesh.ply",
                root / "outputs/feats-superpoint-n4096-rmax1600_matches-superglue_pairs_gt.h5")
    rep = Path("/mnt/d/replica数据集/Replica")
    root = rep / scene
    out = root / "hovsg_output" / "replica"
    # HOV-SG 的落盘位置随 save_path 配置而异：有的带 scene_id 子目录，有的不带
    hovsg_dir = out / scene if (out / scene / "full_pcd.ply").exists() else out
    return (root, hovsg_dir,
            root / "outputs" / f"feats-{scene}-n4096.h5",
            root / "traj.txt", rep / f"{scene}_mesh.ply",
            root / "outputs" / f"feats-{scene}-n4096_matches.h5")


_SCENE_ROOT, HOVSG_DIR, _FEAT_DEFAULT, TRAJ, MESH, _MATCH_DEFAULT = _scene_paths(SCENE)
IMG_DIR = _SCENE_ROOT / "results"
OUT_ROOT = BASE / "2026.11"
OUT_DIR = OUT_ROOT / "results"
FEAT_H5 = Path(os.environ.get("FEAT_H5", str(_FEAT_DEFAULT)))
MATCH_H5 = Path(os.environ.get("MATCH_H5", str(_MATCH_DEFAULT)))
CAM = (_SCENE_ROOT.parent / "cam_params.json") if SCENE != "office0" else (BASE / "cam_params.json")

CV2GL = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float64)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 描述子地图文件名：--map 在 map3d 模式下选择用哪张图
DESC_MAP_FILES = {
    "hovsg_all": "desc_map_v3.npz",
    "hovsg_full": "desc_map_v3_hovsg_full.npz",
    "hovsg_obj": "desc_map_v3_hovsg_obj.npz",
    "replica": "desc_map_v3_replica.npz",
    "s50": "desc_map_v3_s50.npz",
    "s100": "desc_map_v3_s100.npz",
    "holdA": "desc_map_v3_holdA.npz",
    "holdB": "desc_map_v3_holdB.npz",
    "hovsg_sem": "desc_map_v3_sem.npz",
}
DESC_MAP_FILES["scene"] = f"desc_map_{SCENE}.npz"

# 验收用：置 FORBID_DEPTH=1 后，任何读深度图/匹配文件的行为直接报错
if os.environ.get("FORBID_DEPTH") == "1":
    _orig_imread = cv2.imread
    _orig_h5 = h5py.File

    def _guard_imread(path, *a, **k):
        if "depth" in str(path).lower():
            raise RuntimeError(f"[FORBID_DEPTH] 该模式不应读取深度图：{path}")
        return _orig_imread(path, *a, **k)

    def _guard_h5(path, *a, **k):
        if str(MATCH_H5.name) in str(path):
            raise RuntimeError(f"[FORBID_DEPTH] 该模式不应读取参考帧匹配：{path}")
        return _orig_h5(path, *a, **k)

    cv2.imread = _guard_imread
    h5py.File = _guard_h5

def log(msg):
    print(msg, flush=True)


def load_camera():
    with open(CAM, "r") as f:
        cam = json.load(f)["camera"]
    K = np.array([[cam["fx"], 0, cam["cx"]],
                  [0, cam["fy"], cam["cy"]],
                  [0, 0, 1]], dtype=np.float64)
    return K, int(cam["w"]), int(cam["h"]), cam


def load_poses():
    return np.loadtxt(TRAJ).reshape(-1, 4, 4)


def load_images():
    """只取 RGB 帧，按文件名排序（frame000000.jpg ...）。"""
    files = sorted([p for p in IMG_DIR.iterdir() if p.name.startswith("frame")])
    return files


def pose_c2w(traj):
    """traj.txt 的 4x4 已是 OpenCV 相机系 c2w，不做翻转。"""
    return np.asarray(traj, dtype=np.float64)


def pose_w2c(traj):
    return np.linalg.inv(pose_c2w(traj))


def load_map(kind, max_points=None, seed=0):
    """返回 (points Nx3, obj_ids N or None)。obj_ids 仅 hovsg_obj 有效。"""
    if kind == "replica":
        pcd = o3d.io.read_point_cloud(str(MESH))
        pts = np.asarray(pcd.points, dtype=np.float64)
        obj = None
    elif kind == "hovsg_full":
        pcd = o3d.io.read_point_cloud(str(HOVSG_DIR / "full_pcd.ply"))
        pts = np.asarray(pcd.points, dtype=np.float64)
        obj = None
    elif kind == "hovsg_obj":
        files = sorted([p for p in (HOVSG_DIR / "objects").glob("*.ply")],
                       key=lambda p: int(p.stem.split("_")[1]))
        pts_list, obj_list = [], []
        for i, p in enumerate(files):
            q = np.asarray(o3d.io.read_point_cloud(str(p)).points, dtype=np.float64)
            if len(q) == 0:
                continue
            pts_list.append(q)
            obj_list.append(np.full(len(q), i, dtype=np.int32))
        pts = np.vstack(pts_list)
        obj = np.concatenate(obj_list)
    elif kind == "hovsg_all":
        # HOV-SG 全景点云 + 物体实例点云 的并集：结构面 + 稠密物体
        base = np.asarray(o3d.io.read_point_cloud(str(HOVSG_DIR / "full_pcd.ply")).points,
                          dtype=np.float64)
        files = sorted([p for p in (HOVSG_DIR / "objects").glob("*.ply")],
                       key=lambda p: int(p.stem.split("_")[1]))
        pts_list, obj_list = [], []
        for i, p in enumerate(files):
            q = np.asarray(o3d.io.read_point_cloud(str(p)).points, dtype=np.float64)
            if len(q) == 0:
                continue
            pts_list.append(q)
            obj_list.append(np.full(len(q), i, dtype=np.int32))
        pts = np.vstack([base] + pts_list)
        obj = np.concatenate([np.full(len(base), -1, dtype=np.int32)] + obj_list)
    else:
        raise ValueError(f"未知地图类型：{kind}")

    if max_points and len(pts) > max_points:
        rng = np.random.default_rng(seed)  # 固定种子，保证可复现
        idx = rng.choice(len(pts), max_points, replace=False)
        pts = pts[idx]
        if obj is not None:
            obj = obj[idx]
    return pts, obj


def correspond_projection(pts, T_w2c, K, w, h, kp, radius=3.0):
    """oracle：真值位姿投影地图点，与 2D 关键点最近邻配对。"""
    cam = (pts @ T_w2c[:3, :3].T) + T_w2c[:3, 3]
    z = cam[:, 2]
    uv = (cam @ K.T)[:, :2] / np.where(np.abs(z)[:, None] > 1e-6, z[:, None], 1e-6)
    vis = (z > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    idx = np.where(vis)[0]
    if len(idx) < 8:
        return None, None
    tree = cKDTree(uv[idx])
    dist, kk = tree.query(kp, k=1, workers=-1)
    ok = dist < radius
    return idx[kk[ok]], np.where(ok)[0]


_ref3d_cache = {}


def ref_kp3d(fid, fd, imgs, poses, K, w, h):
    """参考帧关键点的世界坐标（深度反投影）。参考帧位姿属于建图信息，不算查询真值。"""
    if fid in _ref3d_cache:
        return _ref3d_cache[fid]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    kp = fd[imgs[fid].name]["keypoints"][:]
    dep = cv2.imread(str(IMG_DIR / f"depth{fid:06d}.png"), cv2.IMREAD_UNCHANGED)
    if dep is None:
        pw = np.full((len(kp), 3), np.nan)
    else:
        z = dep.astype(np.float32) / 6553.5
        u = np.clip(np.round(kp[:, 0]).astype(int), 0, w - 1)
        v = np.clip(np.round(kp[:, 1]).astype(int), 0, h - 1)
        zs = np.array([np.median(z[max(0, b - 1):b + 2, max(0, a - 1):a + 2])
                       for a, b in zip(u, v)])
        pcam = np.stack([(u - cx) * zs / fx, (v - cy) * zs / fy, zs], 1)
        T = pose_c2w(poses[fid])
        pw = (pcam @ T[:3, :3].T) + T[:3, 3]
        pw[zs <= 0.1] = np.nan
    _ref3d_cache[fid] = (kp, pw)
    return _ref3d_cache[fid]


def correspond_sg(qid, refs, fd, fm, imgs, poses, K, w, h, score_th=0.7, max_depth=6.0):
    """查询帧与参考帧 SuperGlue 匹配，取参考帧关键点的深度 3D。不使用查询帧真值。"""
    qname = imgs[qid].name
    kp_q = fd[qname]["keypoints"][:]
    p3, p2 = [], []
    for rid in refs:
        rname = imgs[rid].name
        kp_r, pw_r = ref_kp3d(rid, fd, imgs, poses, K, w, h)
        if len(pw_r) == 0:
            continue
        if qname in fm and rname in fm[qname] and fm[qname][rname]["matches0"].shape[0] == len(kp_q):
            m0 = fm[qname][rname]["matches0"][:]
            sc = fm[qname][rname]["matching_scores0"][:]
            qi = np.where((m0 > -1) & (sc > score_th))[0]
            ri = m0[qi]
        elif rname in fm and qname in fm[rname] and fm[rname][qname]["matches0"].shape[0] == len(kp_r):
            m0 = fm[rname][qname]["matches0"][:]
            sc = fm[rname][qname]["matching_scores0"][:]
            ri = np.where((m0 > -1) & (sc > score_th))[0]
            qi = m0[ri]
        else:
            continue
        good = np.isfinite(pw_r[ri, 0]) & (pw_r[ri, 2] < max_depth)
        p3.append(pw_r[ri[good]])
        p2.append(kp_q[qi[good]])
    if not p3:
        return None, None
    return np.vstack(p3), np.vstack(p2)


def solve_pnp(pts3d, kp2d, K, ransac_px=3.0, iters=1000):
    if len(pts3d) < 8:
        return None
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts3d.astype(np.float64), kp2d.astype(np.float64), K, None,
        flags=cv2.SOLVEPNP_EPNP, reprojectionError=ransac_px, iterationsCount=iters)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    T_w2c = np.eye(4)
    T_w2c[:3, :3], T_w2c[:3, 3] = R, tvec.flatten()
    return np.linalg.inv(T_w2c), (len(inliers) if inliers is not None else 0)


def pose_error(T_est, T_gt):
    R_rel = T_est[:3, :3].T @ T_gt[:3, :3]
    rot = np.rad2deg(np.arccos(np.clip((np.trace(R_rel) - 1) / 2, -1, 1)))
    trans = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]))
    return trans, float(rot)


def load_desc_map(kind, max_points=None, seed=0):
    """加载描述子地图；带语义时一并返回类别名与标签。"""
    fname = DESC_MAP_FILES.get(kind)
    if fname is None:
        raise ValueError(f"未知地图类型 {kind}")
    path = OUT_DIR / fname
    if not path.exists():
        raise FileNotFoundError(
            f"缺少 {path}\n请先运行：python build_desc_map.py --map {kind} --out {fname}")
    z = np.load(path, allow_pickle=True)
    P = z["points"].astype(np.float64)
    D = z["desc"].astype(np.float32)
    obj = z["obj"].astype(np.int32)
    sem = z["sem_gt"].astype(np.int32) if "sem_gt" in z else None
    sem_names = [str(x) for x in z["class_names"]] if "class_names" in z else None
    if max_points and len(P) > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(P), max_points, replace=False)
        P, D, obj = P[idx], D[idx], obj[idx]
        if sem is not None:
            sem = sem[idx]
    return P, D, obj, path.name, sem, sem_names


def match_desc_gpu(qd, M, ratio=0.85, chunk=40000, impl="twopass"):
    """GPU 检索 + Lowe 比值检验；twopass 与 topk 结果应一致。"""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Q = torch.from_numpy(np.ascontiguousarray(qd)).to(dev)
    Q = Q / Q.norm(dim=1, keepdim=True).clamp(min=1e-8)
    nq = Q.shape[0]
    best = torch.full((nq,), -2.0, device=dev)
    second = torch.full((nq,), -2.0, device=dev)
    bidx = torch.zeros(nq, dtype=torch.long, device=dev)
    for off in range(0, M.shape[0], chunk):
        blk = M[off:off + chunk]
        sim = Q @ blk.T
        if impl == "topk":
            v, i = sim.topk(2, dim=1)
            v1, v2, i1 = v[:, 0], v[:, 1], i[:, 0]
        else:
            v1, i1 = sim.max(dim=1)
            sim.scatter_(1, i1[:, None], -2.0)
            v2 = sim.max(dim=1).values
        old_b, old_s = best.clone(), second.clone()
        mask = v1 > old_b
        best = torch.where(mask, v1, old_b)
        bidx = torch.where(mask, i1 + off, bidx)
        second = torch.where(mask, torch.maximum(old_b, v2),
                             torch.maximum(old_s, v1))
    db = torch.sqrt(torch.clamp(2 - 2 * best, min=0))
    ds = torch.sqrt(torch.clamp(2 - 2 * second, min=0))
    r = (db / ds.clamp(min=1e-8)).cpu().numpy()
    return np.where(r < ratio)[0], bidx.cpu().numpy(), r


def selftest(args):
    ok_all = True

    def check(name, cond, detail=""):
        nonlocal ok_all
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)
        ok_all = ok_all and bool(cond)

    log("=" * 70)
    log("环境自检  localize.py / 2026.11")
    log("=" * 70)
    log(f"Python   : {sys.version.split()[0]} ({platform.platform()})")
    log(f"numpy    : {np.__version__}")
    log(f"torch    : {torch.__version__}  cuda={torch.cuda.is_available()}"
        + (f"  {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
    log(f"open3d   : {o3d.__version__}")
    log(f"cv2      : {cv2.__version__}")
    log(f"h5py     : {h5py.__version__}")
    log(f"DEVICE   : {DEVICE}")

    # 1. 文件完整性
    for p in (CAM, TRAJ, FEAT_H5, MATCH_H5, HOVSG_DIR / "full_pcd.ply", MESH):
        check(f"文件存在 {p.name}", p.exists(), f"({p})")

    K, w, h, cam = load_camera()
    imgs = load_images()
    poses = load_poses()
    check("图像数量与轨迹数量一致", len(imgs) == len(poses),
          f"images={len(imgs)} poses={len(poses)}")
    check("相机内参合理", 400 < cam["fx"] < 1500 and w == 1200 and h == 680,
          f"fx={cam['fx']} w={w} h={h}")

    # 2. 特征 h5 覆盖情况
    with h5py.File(FEAT_H5, "r") as f:
        keys = list(f.keys())
        n_rgb = sum(1 for k in keys if k.startswith("frame"))
        check("特征覆盖全部 RGB 帧", n_rgb == len(imgs), f"{n_rgb}/{len(imgs)}")
        k0 = imgs[0].name
        desc = f[k0]["descriptors"][:]
        kp = f[k0]["keypoints"][:]
        check("描述子形状为 (256, N)", desc.shape[0] == 256 and desc.shape[1] == len(kp),
              f"{desc.shape} vs kp {kp.shape}")
        check("关键点坐标落在图像内",
              kp[:, 0].max() <= w and kp[:, 1].max() <= h,
              f"u<={kp[:, 0].max():.0f} v<={kp[:, 1].max():.0f}")
        d0 = desc[:, 0].astype(np.float32)
        check("描述子已归一化", abs(np.linalg.norm(d0) - 1.0) < 1e-3,
              f"|d|={np.linalg.norm(d0):.4f}")
        check("深度图存在", (IMG_DIR / "depth000000.png").exists())

    # 3. 地图坐标系与 Replica 一致
    pts_full, _ = load_map(args.map, max_points=args.max_points, seed=args.seed)
    pts_rep, _ = load_map("replica", max_points=args.max_points, seed=args.seed)
    check("HOV-SG 地图点数 > 0", len(pts_full) > 0, f"{len(pts_full)} 点")
    diff = np.abs(pts_full.min(0) - pts_rep.min(0)).max(), np.abs(pts_full.max(0) - pts_rep.max(0)).max()
    check("HOV-SG 与 Replica 包围盒一致(<0.15m)", max(diff) < 0.15,
          f"min差 {diff[0]:.3f} max差 {diff[1]:.3f}")

    # 4a. 地图覆盖率
    cov = []
    for fid in range(0, len(imgs), 100):
        T_w2c = pose_w2c(poses[fid])
        cam3 = (pts_full @ T_w2c[:3, :3].T) + T_w2c[:3, 3]
        z = cam3[:, 2]
        uv = (cam3 @ K.T)[:, :2] / np.where(z[:, None] > 1e-6, z[:, None], 1e-6)
        v = (z > 0.2) & (z < 5.0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        cov.append((fid, int(v.sum())))
    vals = np.array([c[1] for c in cov])
    n_low = int((vals < 1000).sum())
    check("地图覆盖率(20帧中位可见点>3000)", np.median(vals) > 3000,
          f"中位 {np.median(vals):.0f} 最低 {vals.min():.0f}")
    check("低覆盖帧比例(<=25%)", n_low / len(vals) <= 0.25,
          f"{n_low}/{len(vals)} 帧 <1000 点")

    # 5. oracle 端到端
    top3 = [fid for fid, _ in sorted(cov, key=lambda c: -c[1])[:3]]
    with h5py.File(FEAT_H5, "r") as f:
        errs, corrs = [], []
        for fid in top3:
            kp = f[imgs[fid].name]["keypoints"][:]
            pidx, qidx = correspond_projection(pts_full, pose_w2c(poses[fid]), K, w, h, kp, args.proj_radius)
            if pidx is None or len(pidx) < 8:
                errs.append(None)
                corrs.append(0 if pidx is None else len(pidx))
                continue
            corrs.append(len(qidx))
            res = solve_pnp(pts_full[pidx], kp[qidx], K, args.pnp_px)
            if res is None:
                errs.append(None)
                continue
            te, re_ = pose_error(res[0], pose_c2w(poses[fid]))
            errs.append((len(qidx), res[1] / max(len(qidx), 1), te, re_))
        n_ok = sum(e is not None for e in errs)
        check("oracle 端到端 3/3 帧可解", n_ok == 3,
              f"帧 {top3} 对应数 {corrs}")
        if n_ok:
            ok_errs = [e for e in errs if e is not None]
            check("oracle 精度(毫米级)", max(e[2] for e in ok_errs) < 0.05,
                  f"最大平移 {max(e[2] for e in ok_errs) * 1000:.1f} mm")

    # 4b. 位姿/深度/内参自洽
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    dz = []
    for a, b in [(0, 1), (500, 501), (1500, 1501)]:
        ka = np.array([[100 + i * 37, 120 + (i * 53) % 500] for i in range(200)], dtype=np.float64)
        dep = cv2.imread(str(IMG_DIR / f"depth{a:06d}.png"), cv2.IMREAD_UNCHANGED)
        za = dep.astype(np.float32) / 6553.5
        u = np.clip(ka[:, 0].astype(int), 0, w - 1)
        vv = np.clip(ka[:, 1].astype(int), 0, h - 1)
        zs = za[vv, u]
        pc = np.stack([(u - cx) * zs / fx, (vv - cy) * zs / fy, zs], 1)
        T_a = pose_c2w(poses[a])
        pw = (pc @ T_a[:3, :3].T) + T_a[:3, 3]
        T_b_w2c = pose_w2c(poses[b])
        cb = (pw @ T_b_w2c[:3, :3].T) + T_b_w2c[:3, 3]
        zb = cb[:, 2]
        uvb = (cb @ K.T)[:, :2] / np.where(np.abs(zb)[:, None] > 1e-6, zb[:, None], 1e-6)
        dep_b = cv2.imread(str(IMG_DIR / f"depth{b:06d}.png"), cv2.IMREAD_UNCHANGED)
        zbimg = dep_b.astype(np.float32) / 6553.5
        uu = np.clip(np.round(uvb[:, 0]).astype(int), 0, w - 1)
        vbb = np.clip(np.round(uvb[:, 1]).astype(int), 0, h - 1)
        zb_s = zbimg[vbb, uu]
        m = (zs > 0.2) & (zb_s > 0.2) & (zb > 0.1)
        dz.append(float(np.median(np.abs(zb[m] - zb_s[m]))))
    check("相邻帧深度自洽(中位<0.10m)", len(dz) == 3 and max(dz) < 0.10,
          f"各对 {['%.3f' % x for x in dz]} m")

    # 4c. 位姿约定
    tree = cKDTree(pts_full)
    dist_on_map = []
    for fid in [0, 340, 920, 1500]:
        T = pose_c2w(poses[fid])
        d_img = cv2.imread(str(IMG_DIR / f"depth{fid:06d}.png"), cv2.IMREAD_UNCHANGED)
        zimg = d_img.astype(np.float32) / 6553.5
        uu, vv = np.meshgrid(np.linspace(60, w - 60, 30), np.linspace(50, h - 50, 16))
        uu, vv = uu.ravel(), vv.ravel()
        zs = zimg[vv.astype(int), uu.astype(int)]
        pc = np.stack([(uu - cx) * zs / fx, (vv - cy) * zs / fy, zs], 1)
        pw = (pc @ T[:3, :3].T) + T[:3, 3]
        pw = pw[zs > 0.2]
        dist_on_map.append(float(np.median(tree.query(pw)[0])))
    check("深度反投影落在地图表面(中位<0.05m)", max(dist_on_map) < 0.05,
          f"各帧 {['%.3f' % x for x in dist_on_map]} m")

    # 6. 盲定位端到端
    with h5py.File(FEAT_H5, "r") as fd, h5py.File(MATCH_H5, "r") as fm:
        errs = []
        for fid in [5, 500, 1005]:
            refs = [fid + d for d in args.refs if 0 <= fid + d < len(imgs)]
            X, x2d = correspond_sg(fid, refs, fd, fm, imgs, poses, K, w, h, args.score_th)
            if X is None:
                errs.append(None)
                continue
            res = solve_pnp(X, x2d, K, args.pnp_px)
            if res is None:
                errs.append(None)
                continue
            te, re_ = pose_error(res[0], pose_c2w(poses[fid]))
            errs.append((len(X), res[1], te, re_))
        good = all(e is not None for e in errs)
        check("盲定位端到端可解算", good,
              "; ".join("None" if e is None else f"corr={e[0]} inl={e[1]}" for e in errs))
        if good:
            check("盲定位精度(cm 级)", max(e[2] for e in errs) < 0.20,
                  f"最大平移 {max(e[2] for e in errs)*100:.1f} cm")

    # 7. 可复现性
    with h5py.File(FEAT_H5, "r") as f:
        kp = f[imgs[7].name]["keypoints"][:]
        r1 = correspond_projection(pts_full, pose_w2c(poses[7]), K, w, h, kp, args.proj_radius)
        r2 = correspond_projection(pts_full, pose_w2c(poses[7]), K, w, h, kp, args.proj_radius)
        check("同一帧两次结果一致", r1[0] is not None and np.array_equal(r1[0], r2[0]),
              f"corr={0 if r1[0] is None else len(r1[0])}")

    log("=" * 70)
    log(f"自检结果：{'全部通过' if ok_all else '存在失败项，请先修复再继续'}")
    log("=" * 70)
    if not ok_all:
        sys.exit(1)


def run_eval(args):
    K, w, h, cam = load_camera()
    poses = load_poses()
    imgs = load_images()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    dmap_t = None
    if args.mode == "gt":
        pts, obj = load_map(args.map, max_points=args.max_points, seed=args.seed)
        map_label = args.map
    elif args.mode == "map3d":
        pts, dm, obj, fname, sem, sem_names = load_desc_map(
            args.map, max_points=args.max_points, seed=args.seed)
        n_all = len(pts)
        if sem is not None and (args.sem_drop or args.sem_keep):
            keep = np.ones(len(pts), dtype=bool)
            if args.sem_drop:
                drop = [s.strip() for s in args.sem_drop.split(",") if s.strip()]
                miss = [s for s in drop if s not in sem_names]
                if miss:
                    raise ValueError(f"--sem-drop 里有未知类别 {miss}；"
                                     f"可选 {sem_names}")
                did = {sem_names.index(s) for s in drop}
                keep &= ~np.isin(sem, list(did))
                log(f"[SEM] 丢弃类别 {drop}，候选 {n_all} -> {int(keep.sum())}")
            if args.sem_keep:
                keepn = [s.strip() for s in args.sem_keep.split(",") if s.strip()]
                miss = [s for s in keepn if s not in sem_names]
                if miss:
                    raise ValueError(f"--sem-keep 里有未知类别 {miss}")
                kid = {sem_names.index(s) for s in keepn}
                keep &= np.isin(sem, list(kid))
                log(f"[SEM] 仅保留类别 {keepn}，候选 {n_all} -> {int(keep.sum())}")
            if keep.sum() < 50:
                raise ValueError(f"语义门控后仅剩 {int(keep.sum())} 个候选点，过少")
            pts, dm, obj = pts[keep], dm[keep], obj[keep]
            log(f"[SEM] 候选点占比 {keep.mean()*100:.1f}%")
        dmap_t = torch.from_numpy(np.ascontiguousarray(dm)).to(DEVICE)
        dmap_t = dmap_t / dmap_t.norm(dim=1, keepdim=True).clamp(min=1e-8)
        if args.shuffle_desc:
            # 反事实对照：点位置不变，只把描述子随机置换
            g = torch.Generator(device=dmap_t.device).manual_seed(args.seed + 12345)
            perm = torch.randperm(dmap_t.shape[0], generator=g,
                                  device=dmap_t.device)
            dmap_t = dmap_t[perm]
            log("[CTRL] 已打乱地图描述子（位置不变），用于反事实对照")
        map_label = f"{args.map}({fname})"
    else:
        pts, obj = load_map("hovsg_full", max_points=args.max_points, seed=args.seed)
        map_label = "hovsg_full(参考帧深度)"
    log(f"[eval] mode={args.mode} map={map_label} "
        f"点数={len(pts)} 加载={(time.perf_counter() - t0) * 1000:.0f}ms device={DEVICE}")

    if args.mode == "map3d":
        # map3d 硬约束：不读深度、不读参考帧匹配
        log(f"[eval] map3d 模式：仅用地图 {map_label}，不读深度图、不用参考帧")
        fm = None
    else:
        fm = h5py.File(MATCH_H5, "r") if args.mode == "sg" else None
    fd = h5py.File(FEAT_H5, "r")
    frames = list(range(args.offset, len(imgs), args.stride))[:args.limit]
    if args.mode == "map3d":
        # 以地图记录的建图帧判断重叠
        _used = None
        try:
            with np.load(OUT_DIR / DESC_MAP_FILES[args.map]) as _z:
                if "frames_used" in _z:
                    _used = set(int(x) for x in _z["frames_used"])
        except Exception:
            _used = None
        if _used is not None:
            _ov = [f for f in frames if f in _used][:5]
            if _ov:
                log(f"[WARN] 评估帧与建图帧重叠 {len(_ov)}+ 个，例如 {_ov}；"
                    f"该结果含泄漏，请换 --offset/--limit")
            else:
                log(f"[INFO] 与建图帧零重叠（建图 {len(_used)} 帧）")
        elif args.offset % 2 == 0:
            log(f"[WARN] 地图未记录 frames_used，且偏移 {args.offset} 为偶数，"
                f"可能与建图帧重叠；建议 --offset 1")

    rows, timings = [], {"feat": [], "desc_io": [], "match": [], "pnp": [], "total": [], "corr": []}
    for fid in frames:
        name = imgs[fid].name
        if name not in fd:
            continue
        t_frame = time.perf_counter()
        t0 = time.perf_counter()
        kp = fd[name]["keypoints"][:]
        timings["feat"].append((time.perf_counter() - t0) * 1000)
        T_gt = pose_c2w(poses[fid])

        if args.kp_noise > 0:
            kp = kp + np.random.default_rng(fid).normal(0, args.kp_noise, kp.shape)

        t0 = time.perf_counter()
        if args.mode == "gt":
            pidx, qidx = correspond_projection(pts, np.linalg.inv(T_gt), K, w, h, kp, args.proj_radius)
            X2d = kp[qidx] if qidx is not None else None
            X3d = pts[pidx] if pidx is not None else None
        elif args.mode == "map3d":
            t_io = time.perf_counter()
            qd = fd[name]["descriptors"][:].T.astype(np.float32)
            timings["desc_io"].append((time.perf_counter() - t_io) * 1000)
            t_m = time.perf_counter()
            qi, mi, _ = match_desc_gpu(qd, dmap_t, ratio=args.ratio,
                                       impl=(args.match_impl or "twopass"))
            timings["match"].append((time.perf_counter() - t_m) * 1000)
            X3d = pts[mi[qi]] if len(qi) else None
            X2d = kp[qi] if len(qi) else None
        else:
            refs = [fid + d for d in args.refs if 0 <= fid + d < len(imgs)]
            X3d, X2d = correspond_sg(fid, refs, fd, fm, imgs, poses, K, w, h, args.score_th)
        if args.mode != "map3d":
            timings["corr"].append((time.perf_counter() - t0) * 1000)

        if X3d is None or len(X3d) < 8:
            rows.append((fid, 0, 0, 0, 0, 0))
            timings["pnp"].append(0.0)
            timings["total"].append((time.perf_counter() - t_frame) * 1000)
            continue

        if args.map_noise > 0:
            X3d = X3d + np.random.default_rng(fid + 7).normal(0, args.map_noise, X3d.shape)
        if args.outlier_ratio > 0:
            rng = np.random.default_rng(fid + 11)
            n_out = int(len(X3d) * args.outlier_ratio)
            if n_out:
                oi = rng.choice(len(X3d), n_out, replace=False)
                X3d = X3d.copy()
                X3d[oi] = rng.uniform(X3d.min(0), X3d.max(0), (n_out, 3))

        t0 = time.perf_counter()
        res = solve_pnp(X3d, X2d, K, args.pnp_px)
        timings["pnp"].append((time.perf_counter() - t0) * 1000)
        timings["total"].append((time.perf_counter() - t_frame) * 1000)

        if res is None:
            rows.append((fid, 0, 0, 0, len(X3d), 0))
            continue
        te, re_ = pose_error(res[0], T_gt)
        rows.append((fid, 1, te, re_, len(X3d), res[1]))

    arr = np.array(rows, dtype=np.float64)
    tag = f"{args.mode}_{args.map if args.mode == 'gt' else 'hovsg'}_s{args.stride}n{args.limit}" \
          f"_r{'_'.join(str(x) for x in args.refs)}" \
          f"_kp{args.kp_noise}_out{args.outlier_ratio}_map{args.map_noise}"
    if args.mode == "map3d":
        tag = f"map3d_{args.map}_o{args.offset}s{args.stride}n{args.limit}_ratio{args.ratio}" \
              f"_kp{args.kp_noise}_out{args.outlier_ratio}_map{args.map_noise}"
        if SCENE != "office0":
            tag = f"{SCENE}_" + tag
        if getattr(args, "shuffle_desc", False):
            tag += "_ctrlshuffle"
        if getattr(args, "sem_drop", ""):
            tag += "_drop" + args.sem_drop.replace(",", "+").replace(" ", "")
        if getattr(args, "sem_keep", ""):
            tag += "_keep" + args.sem_keep.replace(",", "+").replace(" ", "")
        if getattr(args, "match_impl", None):
            tag += "_m" + args.match_impl
    csv_path = OUT_DIR / f"eval_{tag}.csv"
    np.savetxt(csv_path, arr, delimiter=",",
               header="frame,success,trans_err_m,rot_err_deg,n_matches,n_inliers", comments="")

    ok = arr[:, 1] > 0
    log("=" * 64)
    log(f"帧数 {len(arr)} | 成功 {int(ok.sum())} | 成功率 {ok.mean() * 100:.2f}%")
    if ok.any():
        te, re_ = arr[ok, 2], arr[ok, 3]
        log(f"平移 均值 {te.mean() * 100:.2f} cm | 中位 {np.median(te) * 100:.2f} cm | "
            f"90% {np.percentile(te, 90) * 100:.2f} cm | 最大 {te.max() * 100:.2f} cm")
        log(f"旋转 均值 {re_.mean():.2f}° | 中位 {np.median(re_):.2f}° | "
            f"90% {np.percentile(re_, 90):.2f}° | 最大 {re_.max():.2f}°")
        mr = arr[ok, 5] / np.maximum(arr[ok, 4], 1) * 100
        log(f"对应中位 {np.median(arr[ok, 4]):.0f} | 内点中位 {np.median(arr[ok, 5]):.0f} | "
            f"内点率中位 {np.median(mr):.1f}%")
    for k, v in timings.items():
        if v:
            v = np.array(v)
            log(f"耗时 {k:6s} 均值 {v.mean():8.2f} ms | 中位 {np.median(v):8.2f} ms | "
                f"90% {np.percentile(v, 90):8.2f} ms")
    log(f"结果已存 {csv_path}")

    # 耗时单独存 JSON，不进逐帧 CSV
    summ = dict(tag=tag, mode=args.mode, map=args.map, n=int(len(arr)),
                success=float(ok.mean()),
                med_cm=float(np.median(arr[ok, 2]) * 100) if ok.any() else None,
                p90_cm=float(np.percentile(arr[ok, 2], 90) * 100) if ok.any() else None,
                max_cm=float(arr[ok, 2].max() * 100) if ok.any() else None,
                med_rot=float(np.median(arr[ok, 3])) if ok.any() else None,
                med_inlier=float(np.median(arr[ok, 5] / np.maximum(arr[ok, 4], 1)))
                if ok.any() else None,
                sem_drop=args.sem_drop, sem_keep=args.sem_keep,
                n_map=int(len(pts)),
                timings={k: float(np.median(v)) for k, v in timings.items() if v})
    json.dump(summ, open(OUT_DIR / f"eval_{tag}.json", "w"), indent=1)
    log("=" * 64)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--map", default="hovsg_all",
                       choices=(sorted(DESC_MAP_FILES.keys()) if SCENE == "office0"
                                else ["scene"]))
        p.add_argument("--max-points", type=int, default=300000)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--proj-radius", type=float, default=3.0, help="oracle 投影匹配阈值(px)")
        p.add_argument("--pnp-px", type=float, default=3.0, help="PnP 重投影阈值(px)")
        p.add_argument("--refs", type=lambda s: [int(x) for x in s.split(",")],
                       default=[-5, -3, -2, -1, 1, 2, 3, 5], help="sg 参考帧偏移")
        p.add_argument("--score-th", type=float, default=0.7, help="SuperGlue 分数阈值")

    p_st = sub.add_parser("selftest", help="环境与数据自检")
    add_common(p_st)

    p_ev = sub.add_parser("eval", help="位姿评估")
    add_common(p_ev)
    p_ev.add_argument("--mode", default="gt", choices=["gt", "sg", "map3d"])
    p_ev.add_argument("--ratio", type=float, default=0.85, help="map3d 的 Lowe 比值阈值")
    p_ev.add_argument("--stride", type=int, default=10)
    p_ev.add_argument("--offset", type=int, default=0,
                      help="起始帧偏移；建图用偶数帧时，评估请用 1 以避免重叠")
    p_ev.add_argument("--limit", type=int, default=200)
    p_ev.add_argument("--kp-noise", type=float, default=0.0)
    p_ev.add_argument("--outlier-ratio", type=float, default=0.0)
    p_ev.add_argument("--map-noise", type=float, default=0.0)
    p_ev.add_argument("--shuffle-desc", action="store_true",
                      help="反事实对照：打乱地图描述子，位置不变")
    p_ev.add_argument("--sem-drop", default="",
                      help="逗号分隔的类别名，从地图候选中丢弃（需带语义的地图）")
    p_ev.add_argument("--sem-keep", default="",
                      help="逗号分隔的类别名，只保留这些候选（需带语义的地图）")
    p_ev.add_argument("--match-impl", default=None, choices=["topk", "twopass"],
                      help="匹配实现：twopass=两次max(默认，快)，topk=旧实现(A/B 对照)")

    args = ap.parse_args()

    # 全局固定种子
    o3d.utility.random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.cmd == "selftest":
        selftest(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
