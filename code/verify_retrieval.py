"""检索验收：检索质量、精度不降、扩展性。"""
import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from localize import (DEVICE, FEAT_H5, OUT_DIR, SCENE, load_camera,  # noqa: E402
                      load_desc_map, load_images, load_poses, match_desc_gpu,
                      pose_c2w, pose_error, solve_pnp)
from retrieval import VladIndex  # noqa: E402


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--offset", type=int, default=1, help="查询帧偏移（奇数=非建图帧）")
    ap.add_argument("--ks", type=str, default="1,3,5,10")
    ap.add_argument("--ratio", type=float, default=0.85)
    ap.add_argument("--pnp-px", type=float, default=3.0)
    ap.add_argument("--min-cand", type=int, default=800)
    ap.add_argument("--scale-test", type=int, default=0, help="合成放大倍数，0=不做")
    ap.add_argument("--scale-frames", type=int, default=20)
    args = ap.parse_args()

    K, w, h, cam = load_camera()
    poses = load_poses()
    imgs = load_images()
    pts, dm, obj, fname, sem, _ = load_desc_map("scene")
    fd = h5py.File(str(FEAT_H5), "r")
    index = VladIndex(OUT_DIR / f"vlad_index_{SCENE}.npz")
    obs = np.load(OUT_DIR / f"obs_index_{SCENE}.npz")
    o_ind, o_off = obs["indices"], obs["offsets"]
    o_fid = {int(f): i for i, f in enumerate(obs["frame_ids"])}
    print(f"[验收] 场景 {SCENE} | 地图 {fname} {len(pts):,} 点 | "
          f"检索库 {len(index.frame_ids)} 帧（建图帧） | 观测索引 {len(obs['frame_ids'])} 帧")

    dmap_full = torch.from_numpy(np.ascontiguousarray(dm)).to(DEVICE)
    dmap_full = dmap_full / dmap_full.norm(dim=1, keepdim=True).clamp(min=1e-8)

    def feat(fid):
        name = imgs[fid].name
        kp = fd[name]["keypoints"][:].astype(np.float64)
        de = fd[name]["descriptors"][:].T.astype(np.float32)
        return kp, de

    frames = list(range(args.offset, len(imgs), args.stride))[:args.limit]
    C = poses[:, :3, 3]

    def cand_of(ids):
        parts = [o_ind[o_off[o_fid[int(j)]]:o_off[o_fid[int(j)] + 1]] for j in ids
                 if int(j) in o_fid]
        return np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.int32)

    # R1 检索质量
    print("-" * 80)
    print("R1 检索质量（检索库 = 建图帧，查询 = 非建图帧，无自匹配可能）")
    retr_ms = []
    for k in [1, 5, 10]:
        dists, hits = [], []
        for fid in frames:
            _, de = feat(fid)
            sync()
            t0 = time.perf_counter()
            ids, _ = index.search(de, k=k, exclude=[fid])
            sync()
            retr_ms.append((time.perf_counter() - t0) * 1000)
            d = np.linalg.norm(C[ids] - C[fid], axis=1)
            dists.append(d.min())
            hits.append((d < 2.0).any())
        print(f"  k={k:2d} | top-1 距离 中位 {np.median(dists)*100:5.1f} cm | "
              f"90% {np.percentile(dists,90)*100:5.1f} cm | R@k(2m) {np.mean(hits)*100:5.1f}%")
    print(f"  检索耗时（VLAD 编码+检索）中位 {np.median(retr_ms):.2f} ms")

    # R2 精度
    print("-" * 80)
    print("R2 精度：全图 vs 检索裁剪")
    rows = {}

    def run(fid, cand, dmap):
        kp, de = feat(fid)
        sync()
        t0 = time.perf_counter()
        qi, mi, _ = match_desc_gpu(de, dmap, ratio=args.ratio)
        sync()
        t_match = (time.perf_counter() - t0) * 1000
        if len(qi) < 8:
            return None, t_match
        t0 = time.perf_counter()
        p3 = pts[mi[qi]] if cand is None else pts[cand][mi[qi]]
        res = solve_pnp(p3, kp[qi], K, args.pnp_px)
        t_pnp = (time.perf_counter() - t0) * 1000
        if res is None:
            return None, t_match + t_pnp
        return pose_error(res[0], pose_c2w(poses[fid]))[0] * 100, t_match + t_pnp

    be, bm = [], []
    for fid in frames:
        e, t = run(fid, None, dmap_full)
        if e is not None:
            be.append(e)
        bm.append(t)
    be = np.array(be)
    rows["full"] = dict(n=len(pts), med=float(np.median(be)),
                        p90=float(np.percentile(be, 90)), ms=float(np.median(bm)),
                        success=len(be) / len(frames))
    print(f"  全图       | 点 {len(pts):6,d} | 中位 {rows['full']['med']:.2f} cm | "
          f"90% {rows['full']['p90']:.2f} cm | 匹配+PnP {rows['full']['ms']:.2f} ms")

    for k in [int(x) for x in args.ks.split(",")]:
        errs, ms, ncan, fb = [], [], [], 0
        for fid in frames:
            _, de = feat(fid)
            ids, _ = index.search(de, k=k, exclude=[fid])
            ci = cand_of(ids)
            if len(ci) < args.min_cand:
                ci = np.arange(len(pts))
                fb += 1
            dsub = torch.from_numpy(np.ascontiguousarray(dm[ci])).to(DEVICE)
            dsub = dsub / dsub.norm(dim=1, keepdim=True).clamp(min=1e-8)
            e, t = run(fid, ci, dsub)
            if e is not None:
                errs.append(e)
            ms.append(t)
            ncan.append(len(ci))
        errs = np.array(errs)
        rows[f"k{k}"] = dict(n=int(np.median(ncan)), med=float(np.median(errs)),
                             p90=float(np.percentile(errs, 90)),
                             ms=float(np.median(ms)), fallback=fb,
                             success=len(errs) / len(frames))
        r = rows[f"k{k}"]
        print(f"  k={k:<2d}       | 点 {r['n']:6,d} | 中位 {r['med']:.2f} cm | "
              f"90% {r['p90']:.2f} cm | 匹配+PnP {r['ms']:.2f} ms | 回退 {fb}")

    # R3 扩展性
    if args.scale_test:
        print("-" * 80)
        print(f"R3 扩展性：合成 ×{args.scale_test} 地图（点复制+5mm 抖动），只测匹配耗时")
        rng = np.random.default_rng(0)
        rep = args.scale_test
        big = np.repeat(pts, rep, axis=0) + rng.normal(0, 0.005, (len(pts) * rep, 3))
        big_d = np.repeat(dm, rep, axis=0)
        dbig = torch.from_numpy(np.ascontiguousarray(big_d)).to(DEVICE)
        dbig = dbig / dbig.norm(dim=1, keepdim=True).clamp(min=1e-8)
        test = frames[:args.scale_frames]
        tm_full, tm_sub, nsub = [], [], []
        for fid in test:
            _, de = feat(fid)
            sync()
            t0 = time.perf_counter()
            match_desc_gpu(de, dbig, ratio=args.ratio)
            sync()
            tm_full.append((time.perf_counter() - t0) * 1000)

            ids, _ = index.search(de, k=10, exclude=[fid])
            ci = cand_of(ids)
            dsub = torch.from_numpy(np.ascontiguousarray(dm[ci])).to(DEVICE)
            dsub = dsub / dsub.norm(dim=1, keepdim=True).clamp(min=1e-8)
            sync()
            t0 = time.perf_counter()
            match_desc_gpu(de, dsub, ratio=args.ratio)
            sync()
            tm_sub.append((time.perf_counter() - t0) * 1000)
            nsub.append(len(ci))
        rows["scale"] = dict(rep=rep, n_full=int(len(big)),
                             match_full_ms=float(np.median(tm_full)),
                             match_sub_ms=float(np.median(tm_sub)),
                             n_sub=int(np.median(nsub)))
        s = rows["scale"]
        print(f"  全图 {s['n_full']:7,d} 点 | 匹配 {s['match_full_ms']:6.1f} ms")
        print(f"  裁剪 {s['n_sub']:7,d} 点 | 匹配 {s['match_sub_ms']:6.1f} ms | "
              f"加速 {s['match_full_ms']/max(s['match_sub_ms'],1e-6):.1f}×")

    # 判据
    print("-" * 80)
    fails = 0

    def check(cond, msg):
        nonlocal fails
        print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")
        fails += 0 if cond else 1

    b = rows["full"]
    for k in [int(x) for x in args.ks.split(",")]:
        r = rows[f"k{k}"]
        check(r["med"] <= b["med"] + 0.2,
              f"k={k} 精度不降：{r['med']:.2f} vs 全图 {b['med']:.2f} cm（允许劣化 ≤0.2）")
        check(r["success"] > 0.99, f"k={k} 成功率 {r['success']*100:.1f}%")
        check(r["fallback"] <= max(1, 0.02 * len(frames)),
              f"k={k} 回退 {r['fallback']} 帧（≤2%，回退是保护而非失败）")
    if args.scale_test:
        check(rows["scale"]["match_sub_ms"] < rows["scale"]["match_full_ms"] / 3,
              f"扩展性：裁剪后匹配 {rows['scale']['match_sub_ms']:.1f} ms "
              f"< 全图 {rows['scale']['match_full_ms']:.1f} ms 的 1/3")

    out = OUT_DIR / f"retrieval_eval_{SCENE}.json"
    out.write_text(json.dumps({"scene": SCENE, "n_frames": len(frames),
                               "retrieval_ms": float(np.median(retr_ms)),
                               "rows": rows, "fails": fails}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n已写 {out}")
    print("结果：" + ("全部通过" if fails == 0 else f"{fails} 项未通过"))
    return fails


if __name__ == "__main__":
    sys.exit(main())
