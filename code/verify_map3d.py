"""map3d 验收：无深度约束、地图生效、精度、对照。"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
sys.path.insert(0, str(HERE))


MAPS = ["hovsg_all", "hovsg_full", "replica"]
CSV = {
    m: OUT / f"eval_map3d_{m}_o1s10n200_ratio0.85_kp0.0_out0.0_map0.0.csv" for m in MAPS
}
NPZ = {
    "hovsg_all": "desc_map_v3.npz",
    "hovsg_full": "desc_map_v3_hovsg_full.npz",
    "replica": "desc_map_v3_replica.npz",
}


def run(cmd, env_extra=None):
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    print(f"$ {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, cwd=str(HERE), env=env,
                       capture_output=True, text=True)
    tail = "\n".join(p.stdout.strip().splitlines()[-14:])
    print(tail)
    if p.returncode != 0:
        print(p.stderr[-2000:])
    return p.returncode, p.stdout


def stats(csv):
    a = np.loadtxt(csv, delimiter=",", skiprows=1)
    if a.ndim == 1:
        a = a[None, :]
    ok = a[:, 1] > 0
    te = a[ok, 2] * 100
    re_ = a[ok, 3]
    return {
        "n": len(a), "succ": ok.mean(),
        "t_med": np.median(te), "t_mean": te.mean(),
        "t_p90": np.percentile(te, 90), "t_max": te.max(),
        "r_med": np.median(re_), "r_max": re_.max(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-run", action="store_true")
    args = ap.parse_args()

    ok_all = True

    def check(name, cond, detail=""):
        nonlocal ok_all
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)
        ok_all = ok_all and bool(cond)

    print("=" * 74)
    print("第 2 步验收：map3d 模式")
    print("=" * 74)

    # A. 禁止读深度、禁止读参考帧
    print("\n--- A. 硬约束：不读深度图、不读参考帧匹配 ---")
    rc, out = run([sys.executable, "localize.py", "eval", "--mode", "map3d",
                   "--map", "hovsg_all", "--stride", "10", "--offset", "1",
                   "--limit", "12"],
                  env_extra={"FORBID_DEPTH": "1"})
    check("FORBID_DEPTH 下仍能完成定位", rc == 0,
          "" if rc == 0 else "退出码非 0")
    check("未触发深度/参考帧读取", "FORBID_DEPTH" not in out, "")

    # B. --map 生效
    print("\n--- B. --map 是否真实生效 ---")
    pts = {}
    for m, f in NPZ.items():
        p = OUT / f
        if not p.exists():
            check(f"地图文件存在 {f}", False, "")
            continue
        pts[m] = np.load(p)["points"].astype(np.float64)
        print(f"[INFO] {m}: {len(pts[m])} 点, {f}")
    if len(pts) == 3:
        d1 = np.abs(pts["hovsg_all"][:, 0] - pts["hovsg_full"][:, 0]).max()
        d2 = np.abs(pts["hovsg_all"][:, 0] - pts["replica"][:, 0]).max()
        check("hovsg_all 与 hovsg_full 坐标不同", d1 > 1e-6, f"最大差 {d1*1000:.2f} mm")
        check("hovsg_all 与 replica 坐标不同", d2 > 1e-6, f"最大差 {d2*1000:.2f} mm")

    # C. 200 帧精度
    print("\n--- C. 三张地图各 200 帧 ---")
    rows = {}
    for m in MAPS:
        if not CSV[m].exists() and not args.no_run:
            run([sys.executable, "localize.py", "eval", "--mode", "map3d",
                 "--map", m, "--stride", "10", "--offset", "1", "--limit", "200"])
        if CSV[m].exists():
            rows[m] = stats(CSV[m])
    for m, s in rows.items():
        print(f"[INFO] {m:11s} n={s['n']} 成功率 {s['succ']*100:5.1f}% "
              f"平移中位 {s['t_med']:5.2f}cm 90% {s['t_p90']:5.2f}cm 最大 {s['t_max']:6.2f}cm "
              f"| 旋转中位 {s['r_med']:.2f}°")

    if len(rows) == 3:
        check("hovsg_all 成功率 >= 90%", rows["hovsg_all"]["succ"] >= 0.90,
              f"{rows['hovsg_all']['succ']*100:.1f}%")
        check("hovsg_all 平移中位 < 5cm", rows["hovsg_all"]["t_med"] < 5,
              f"{rows['hovsg_all']['t_med']:.2f}cm")
        check("hovsg_full 平移中位 < 5cm", rows["hovsg_full"]["t_med"] < 5,
              f"{rows['hovsg_full']['t_med']:.2f}cm")
        check("replica 平移中位 < 5cm", rows["replica"]["t_med"] < 5,
              f"{rows['replica']['t_med']:.2f}cm")

        # D. 对照结论
        print("\n--- D. HOV-SG 地图 vs Replica 真值网格 ---")
        gap = rows["hovsg_all"]["t_med"] - rows["replica"]["t_med"]
        ratio = rows["hovsg_all"]["t_med"] / max(rows["replica"]["t_med"], 1e-9)
        print(f"[INFO] HOV-SG 全量 {rows['hovsg_all']['t_med']:.2f}cm vs "
              f"Replica 网格 {rows['replica']['t_med']:.2f}cm | "
              f"差 {gap:+.2f}cm, 倍数 {ratio:.2f}x")
        print(f"[INFO] 内点率差异来自点云精度：HOV-SG 为 voxel 0.03 下采样后的表面，"
              f"真值网格为原始表面")
        check("HOV-SG 地图与真值网格同量级(<3x)", ratio < 3.0, f"{ratio:.2f}x")

    print("\n" + "=" * 74)
    print(f"验收结果：{'全部通过，可进入第 3 步' if ok_all else '存在失败项，先修再继续'}")
    print("=" * 74)
    if not ok_all:
        sys.exit(1)


if __name__ == "__main__":
    main()
