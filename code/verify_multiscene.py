"""多场景验收：地图几何、定位结果、反事实对照。"""
import argparse
import json
import sys
from pathlib import Path

import h5py  # noqa: F401  （保持与其他脚本一致的环境依赖）
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from localize import DESC_MAP_FILES, OUT_DIR, _scene_paths  # noqa: E402

LOG = []


def log(s=""):
    print(s)
    LOG.append(s)


def map_file(scene):
    return OUT_DIR / f"desc_map_{scene}.npz"


def eval_csvs(scene):
    """返回 (主结果 csv, 对照 csv)。"""
    pat = (f"eval_{scene}_map3d_scene_*.csv" if scene != "office0"
           else "eval_map3d_scene_*.csv")
    bad = ("_ctrlshuffle", "_drop", "_keep")
    main = [p for p in sorted(OUT_DIR.glob(pat)) if not any(b in p.name for b in bad)]
    ctrl = [p for p in sorted(OUT_DIR.glob(pat)) if "_ctrlshuffle" in p.name]
    return main[:1], ctrl[:1]


def read_csv(path):
    # 列：frame, success, trans_err_m, rot_err_deg, n_matches, n_inliers
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    a = np.atleast_2d(a)
    ok = a[:, 1] > 0.5
    err = a[ok, 2] * 100  # m -> cm
    if err.size == 0:
        return ok.mean() * 100, float("inf"), float("inf")
    return ok.mean() * 100, np.median(err), np.percentile(err, 90)


def check_scene(scene):
    log("=" * 70)
    log(f"[{scene}]")
    root, hovsg_dir, feat_default, traj, mesh, _ = _scene_paths(scene)
    mp = map_file(scene)
    res = {}

    if not mp.exists():
        log(f"  [FAIL] C0 缺地图 {mp.name}（先跑 build_desc_map.py）")
        return False
    if not mesh.exists():
        log(f"  [FAIL] C0 缺真值网格 {mesh}")
        return False

    z = np.load(mp)
    P, D = z["points"], z["desc"]
    log(f"  地图 {mp.name}：{len(P):,} 点 / 描述子 {D.shape}")

    # C1 归一化
    n = np.linalg.norm(D, axis=1)
    dev = float(np.abs(n - 1).max())
    c1 = dev < 1e-5
    log(f"  [{'PASS' if c1 else 'FAIL'}] C1 描述子归一化 max偏差 {dev:.2e}")

    # C2/C3 与 GT 网格的几何一致性
    m = o3d.io.read_point_cloud(str(mesh))
    G = np.asarray(m.points)
    lo, hi = G.min(0) - 0.10, G.max(0) + 0.10
    inside = float(np.all((P >= lo) & (P <= hi), axis=1).mean())
    c2 = inside > 0.999
    log(f"  [{'PASS' if c2 else 'FAIL'}] C2 点在网格包围盒内 {inside * 100:.2f}%")

    d, _ = cKDTree(G).query(P, k=1, workers=-1)
    med, frac5 = float(np.median(d)) * 100, float((d < 0.05).mean()) * 100
    c3 = med < 3.0 and frac5 > 90.0
    log(f"  [{'PASS' if c3 else 'FAIL'}] C3 贴合格网 中位 {med:.2f} cm | <5cm 占比 {frac5:.1f}%")

    # C4/C5 定位结果
    main, ctrl = eval_csvs(scene)
    if not main:
        log(f"  [FAIL] C4/C5 缺评测结果（先跑 localize.py eval --map scene）")
        return False
    sr, med_e, p90 = read_csv(main[-1])
    c4, c5 = sr >= 95.0, (med_e < 5.0 and p90 < 10.0)
    log(f"  [{'PASS' if c4 else 'FAIL'}] C4 成功率 {sr:.2f}%（{main[-1].name}）")
    log(f"  [{'PASS' if c5 else 'FAIL'}] C5 平移中位 {med_e:.2f} cm | 90% {p90:.2f} cm")
    res.update(sr=sr, med=med_e, p90=p90)

    # C6 反事实
    c6 = False
    if ctrl:
        csr, cmed, _ = read_csv(ctrl[-1])
        c6 = csr <= 50.0 or cmed >= 20.0
        log(f"  [{'PASS' if c6 else 'FAIL'}] C6 置换对照 成功率 {csr:.2f}% | 中位 {cmed:.2f} cm")
    else:
        log("  [FAIL] C6 缺置换对照结果（--shuffle-desc）")

    ok = all([c1, c2, c3, c4, c5, c6])
    res.update(points=int(len(P)), med_mesh=med, frac5=frac5, ok=bool(ok))
    log(f"  -> {scene}: {'通过' if ok else '未通过'}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=["office0", "office1"])
    args = ap.parse_args()

    log("多场景泛化验收")
    rows = {}
    for s in args.scenes:
        rows[s] = check_scene(s)

    log("=" * 70)
    log(f"{'场景':<10}{'点数':>9}{'贴合格网':>10}{'成功率':>9}{'中位cm':>9}{'90%cm':>8}  结论")
    for s, r in rows.items():
        if not isinstance(r, dict):
            log(f"{s:<10}{'—':>9}{'—':>10}{'—':>9}{'—':>9}{'—':>8}  材料缺失")
            continue
        log(f"{s:<10}{r['points']:>9,}{r['med_mesh']:>9.2f}{r['sr']:>8.1f}%"
            f"{r['med']:>9.2f}{r['p90']:>8.2f}  {'PASS' if r['ok'] else 'FAIL'}")

    all_ok = all(isinstance(r, dict) and r["ok"] for r in rows.values())
    log(f"\n总结论：{'全部通过' if all_ok else '存在未通过项'}")

    (OUT_DIR / "verify_multiscene.log").write_text("\n".join(LOG), encoding="utf-8")
    (OUT_DIR / "verify_multiscene.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
