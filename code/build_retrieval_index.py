"""建 VLAD 检索索引（逐场景）。"""
import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from localize import FEAT_H5, OUT_DIR, SCENE, load_images, load_poses, pose_c2w  # noqa: E402
from retrieval import VladIndex  # noqa: E402


def read_desc(fd, name):
    return fd[name]["descriptors"][:].T.astype(np.float32)


def gt_neighbors(poses, radius):
    C = poses[:, :3, 3]
    D = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=2)
    np.fill_diagonal(D, np.inf)
    return D < radius


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--clusters", type=int, default=64)
    ap.add_argument("--dim", type=int, default=256, help="PCA 后的维度")
    ap.add_argument("--sample", type=int, default=60, help="聚类采样帧数")
    ap.add_argument("--radius", type=float, default=2.0)
    ap.add_argument("--even-only", action="store_true",
                    help="只索引建图帧（偶数帧）。检索库必须与建图集一致，否则会用未建图帧的真值位姿")
    args = ap.parse_args()

    imgs_all = load_images()
    if args.even_only:
        sel = list(range(0, len(imgs_all), 2))
        imgs = [imgs_all[i] for i in sel]
        frame_ids = np.array(sel, dtype=np.int32)
    else:
        imgs = imgs_all
        frame_ids = np.arange(len(imgs), dtype=np.int32)
    if args.limit:
        imgs = imgs[:args.limit]
        frame_ids = frame_ids[:args.limit]
    poses = load_poses()
    fd = h5py.File(str(FEAT_H5), "r")
    print(f"[VLAD] 场景 {SCENE} | 帧 {len(imgs)}"
          f"{'（仅建图帧）' if args.even_only else ''} | K={args.clusters} -> PCA {args.dim}")

    # 1. 采样做聚类
    step = max(len(imgs) // args.sample, 1)
    sample = []
    for i in range(0, len(imgs), step):
        d = read_desc(fd, imgs[i].name)
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-8)
        sample.append(d)
    sample = np.vstack(sample)
    t0 = time.perf_counter()
    km = MiniBatchKMeans(n_clusters=args.clusters, batch_size=4096, n_init=3,
                         random_state=0).fit(sample)
    centroids = km.cluster_centers_.astype(np.float32)
    t_km = time.perf_counter() - t0
    print(f"[VLAD] 聚类样本 {len(sample):,} 条 | 用时 {t_km:.1f}s")

    # 2. 逐帧编码（这里直接算 VLAD 原始向量，PCA 之后再投影）
    K, D = centroids.shape
    raw = np.zeros((len(imgs), K * D), np.float32)
    t0 = time.perf_counter()
    for i, p in enumerate(imgs):
        d = read_desc(fd, p.name)
        if len(d) == 0:
            continue
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-8)
        assign = (d @ centroids.T).argmax(1)
        V = np.zeros((K, D), np.float32)
        np.add.at(V, assign, d - centroids[assign])
        V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-8)
        raw[i] = V.reshape(-1)
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(imgs)}  {(time.perf_counter()-t0):.1f}s", flush=True)
    t_enc = time.perf_counter() - t0

    # 3. PCA 白化 + 归一化（白化系数存下来，查询端必须用同一套变换）
    ncomp = min(args.dim, len(imgs) - 1, raw.shape[1])
    pca = PCA(n_components=ncomp, whiten=False, random_state=0).fit(raw)
    # 不做白化：实测白化会放大低方差（噪声）方向，相邻帧相似度从 0.80 掉到 0.12
    scale = np.ones(ncomp, np.float32)
    v = ((raw - pca.mean_) @ pca.components_.T) * scale
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
    v = v.astype(np.float32)

    out = OUT_DIR / f"vlad_index_{SCENE}.npz"
    np.savez_compressed(out, frame_ids=frame_ids, vlad=v,
                        centroids=centroids, pca_mean=pca.mean_.astype(np.float32),
                        pca_comp=pca.components_.astype(np.float32), pca_scale=scale)

    idx = VladIndex(out)
    sim = idx.vlad @ idx.vlad.T
    np.fill_diagonal(sim, -np.inf)
    adj = (idx.vlad[:-1] * idx.vlad[1:]).sum(1)
    pos = gt_neighbors(np.asarray(poses[frame_ids], np.float64), args.radius)
    top1 = sim.argmax(1)
    r1 = np.array([pos[i, top1[i]] for i in range(len(v))]).mean()

    print("\n判据")
    fails = 0

    def check(cond, msg):
        nonlocal fails
        print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")
        fails += 0 if cond else 1

    check(len(v) == len(imgs), f"帧数一致 {len(v)}/{len(imgs)}")
    check(abs(np.linalg.norm(v, axis=1).mean() - 1) < 1e-4,
          f"全局描述子已归一化 |v|={np.linalg.norm(v, axis=1).mean():.6f}")
    check(float(np.median(adj)) > 0.5, f"相邻帧相似度中位 {np.median(adj):.3f}（应 >0.5）")
    check(float(r1) > 0.6, f"Recall@1（GT {args.radius} m 内）= {r1*100:.1f}%（应 >60%）")

    meta = {"scene": SCENE, "n_frames": int(len(v)), "dim": int(ncomp),
            "clusters": int(K), "kmeans_s": t_km, "encode_s": t_enc,
            "ms_per_frame": t_enc / len(v) * 1000,
            "recall1": float(r1), "limit": args.limit, "fails": fails}
    (OUT_DIR / f"vlad_index_{SCENE}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n编码 {t_enc:.1f}s（{t_enc/len(v)*1000:.1f} ms/帧）| 已存 {out}")
    print("结果：" + ("全部通过" if fails == 0 else f"{fails} 项未通过"))
    return fails


if __name__ == "__main__":
    sys.exit(main())
