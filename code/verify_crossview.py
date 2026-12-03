"""跨视角验收：泄漏核查、距离分箱、空间留出。"""
import os
import sys
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(OUT, "results")
ROOT = "/mnt/d/dataset"
TRAJ = os.path.join(ROOT, "office0/traj.txt")
K = np.array([[600.0, 0, 599.5], [0, 600.0, 339.5], [0, 0, 1.0]])
W, H = 1200, 680


def load_poses():
    return np.loadtxt(TRAJ).reshape(-1, 4, 4)


def read_csv(path):
    import csv
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def col(rows, name, default=np.nan):
    out = []
    for r in rows:
        try:
            out.append(float(r[name]))
        except (KeyError, TypeError, ValueError):
            out.append(default)
    return np.array(out, dtype=np.float64)


def visible_count(Pmap, pose, K, W, H, min_z=0.10):
    """地图点投影进该相机图像、且落在画幅内的个数（粗略覆盖率指标）。"""
    R, t = pose[:3, :3], pose[:3, 3]
    Pc = (Pmap - t) @ R          # world -> camera
    z = Pc[:, 2]
    m = z > min_z
    if m.sum() == 0:
        return 0
    Pc = Pc[m]
    u = K[0, 0] * Pc[:, 0] / Pc[:, 2] + K[0, 2]
    v = K[1, 1] * Pc[:, 1] / Pc[:, 2] + K[1, 2]
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return int(inb.sum())


def analyze(tag, map_npz, csv_path, P):
    print("\n" + "-" * 76)
    print(f"【{tag}】地图 {map_npz}")
    z = np.load(os.path.join(RES, map_npz))
    used = np.array(z["frames_used"], dtype=int)
    Pmap = z["points"].astype(np.float64)
    rows = read_csv(os.path.join(RES, csv_path))
    fids = col(rows, "frame").astype(int)
    ok = col(rows, "success") > 0.5
    terr = col(rows, "trans_err_m")
    rerr = col(rows, "rot_err_deg")

    print(f"  地图帧 {len(used)} 个 [{used.min()},{used.max()}] | "
          f"地图点 {len(Pmap)} | 评估帧 {len(fids)} 个")

    # A. 泄漏：把与建图帧重叠的评估帧剔除后再统计
    ov_mask = np.isin(fids, used)
    print(f"  [A] 评估帧与建图帧重叠: {int(ov_mask.sum())} 个"
          f"{'（已剔除后再统计）' if ov_mask.sum() else '（无泄漏）'}")
    fids, ok, terr, rerr = fids[~ov_mask], ok[~ov_mask], terr[~ov_mask], rerr[~ov_mask]

    # B. 到最近建图帧的距离 + 光轴夹角
    Cu = P[:, :3, 3][used]
    Zu = P[:, :3, 2][used]
    dmin = np.empty(len(fids))
    amin = np.empty(len(fids))
    for i, f in enumerate(fids):
        d = np.linalg.norm(Cu - P[f, :3, 3], axis=1)
        j = int(np.argmin(d))
        dmin[i] = d[j]
        amin[i] = np.degrees(np.arccos(np.clip(Zu[j] @ P[f, :3, 2], -1, 1)))

    bins = [(0.00, 0.05), (0.05, 0.10), (0.10, 0.20),
            (0.20, 0.30), (0.30, 0.50), (0.50, 9.99)]
    print(f"  [B] 按视距分箱（到最近建图帧）")
    print(f"      {'距离区间':>12} {'帧数':>5} {'成功率':>7} "
          f"{'平移中位':>9} {'平移90%':>9} {'夹角中位':>9}")
    for lo, hi in bins:
        m = (dmin >= lo) & (dmin < hi)
        if m.sum() == 0:
            continue
        s = ok[m].mean() * 100
        te = terr[m & ok]
        print(f"      {f'{lo:.2f}-{hi:.2f}m':>12} {m.sum():5d} {s:6.1f}% "
              f"{np.median(te)*100 if len(te) else np.nan:8.2f}cm "
              f"{np.percentile(te, 90)*100 if len(te) else np.nan:8.2f}cm "
              f"{np.median(amin[m]):8.1f}°")

    # C. 覆盖率
    vis = np.array([visible_count(Pmap, P[f], K, W, H) for f in fids])
    print(f"  [C] 每帧可见建图点数 中位 {np.median(vis):.0f} | "
          f"最低 {vis.min()} | <100 点的帧 {int((vis<100).sum())} 个")
    if (vis < 100).any():
        mv = vis < 100
        print(f"      低覆盖帧成功率 {ok[mv].mean()*100:.1f}%  "
              f"vs 其余 {ok[~mv].mean()*100:.1f}%")

    print(f"  小结: 成功率 {ok.mean()*100:.1f}% | 平移中位 "
          f"{np.median(terr[ok])*100:.2f}cm | 旋转中位 {np.median(rerr[ok]):.2f}° "
          f"| 视距中位 {np.median(dmin)*100:.1f}cm | 夹角中位 {np.median(amin):.1f}°")
    return dict(tag=tag, overlap=int(ov_mask.sum()), ok=ok, terr=terr, dmin=dmin,
                amin=amin, vis=vis, fids=fids)


def main():
    P = load_poses()
    print("=" * 76)
    print("第 3 步验收：跨视角 / 空间留出")
    print("=" * 76)

    res = []
    jobs = [
        ("s50 稀疏地图(40帧建图)", "desc_map_v3_s50.npz",
         "eval_map3d_s50_o1s1n2000_ratio0.85_kp0.0_out0.0_map0.0.csv"),
        ("s100 极稀疏地图(20帧建图)", "desc_map_v3_s100.npz",
         "eval_map3d_s100_o1s1n2000_ratio0.85_kp0.0_out0.0_map0.0.csv"),
        ("holdA 空间留出[0,199]", "desc_map_v3_holdA.npz",
         "eval_map3d_holdA_o0s1n200_ratio0.85_kp0.0_out0.0_map0.0.csv"),
        ("holdB 空间留出[1800,1999]", "desc_map_v3_holdB.npz",
         "eval_map3d_holdB_o1800s1n200_ratio0.85_kp0.0_out0.0_map0.0.csv"),
        ("CTRL holdB 打乱描述子", "desc_map_v3_holdB.npz",
         "eval_map3d_holdB_o1800s1n200_ratio0.85_kp0.0_out0.0_map0.0_ctrlshuffle.csv"),
    ]
    for tag, npz, csv in jobs:
        if not os.path.exists(os.path.join(RES, csv)):
            print(f"  [SKIP] 缺 {csv}")
            continue
        res.append(analyze(tag, npz, csv, P))

    # 硬判据
    print("\n" + "=" * 76)
    print("判据")
    print("=" * 76)
    fails = 0

    # holdA/holdB 必须零重叠；s50/s100 的重叠帧已在分箱前剔除
    ov_hold = sum(r["overlap"] for r in res if r["tag"].startswith("hold"))
    print(f"  [{'PASS' if ov_hold == 0 else 'FAIL'}] 空间留出实验零重叠"
          f"（holdA/holdB 重叠合计 {ov_hold} 个）")
    fails += 0 if ov_hold == 0 else 1

    n_drop = sum(r["overlap"] for r in res if not r["tag"].startswith("hold"))
    print(f"  [INFO] s50/s100 分箱前剔除了 {n_drop} 个与建图帧重叠的评估帧")

    for r in res:
        if r["tag"].startswith("s50") or r["tag"].startswith("s100"):
            m = r["dmin"] > 0.30
            if m.sum() < 20:
                continue
            s = r["ok"][m].mean() * 100
            t = np.median(r["terr"][m & r["ok"]]) * 100
            good = s >= 90 and t <= 4.0
            print(f"  [{'PASS' if good else 'FAIL'}] {r['tag']} 远视距(>0.30m) "
                  f"{m.sum()} 帧: 成功率 {s:.1f}% 平移中位 {t:.2f}cm")
            fails += 0 if good else 1

    for r in res:
        if r["tag"].startswith("hold"):
            s = r["ok"].mean() * 100
            good = s >= 80
            print(f"  [{'PASS' if good else 'FAIL'}] {r['tag']} 空间留出成功率 {s:.1f}% "
                  f"(判据 >=80%)")
            fails += 0 if good else 1

    for r in res:
        if r["tag"].startswith("CTRL"):
            s = r["ok"].mean() * 100
            good = s < 10
            print(f"  [{'PASS' if good else 'FAIL'}] {r['tag']} 成功率 {s:.1f}% "
                  f"(判据 <10%，否则说明成功不依赖描述子)")
            fails += 0 if good else 1

    print("=" * 76)
    print(f"第 3 步结果：{'全部通过' if fails == 0 else f'{fails} 项未通过'}")
    print("=" * 76)
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
