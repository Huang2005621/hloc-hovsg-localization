"""校验可视化产物并输出俯视/侧视预览图。"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from localize import OUT_DIR, SCENE  # noqa: E402

VIS = OUT_DIR.parent / "final" / "visualization"
PPA = 24  # 每条轴的点数
PER_CAM = PPA * 3

LOG = []


def log(s=""):
    print(s)
    LOG.append(s)


def load_cams(path):
    p = np.asarray(o3d.io.read_point_cloud(str(path)).points)
    if len(p) % PER_CAM:
        raise SystemExit(f"{path.name} 点数 {len(p)} 不是 {PER_CAM} 的整数倍")
    return p.reshape(-1, PER_CAM, 3)


def main():
    gt = load_cams(VIS / f"cameras_gt_{SCENE}.ply")
    pr = load_cams(VIS / f"cameras_pred_{SCENE}.ply")
    log(f"可视化校验 | 场景 {SCENE}")
    log(f"GT 相机 {len(gt)} 个 | 预测相机 {len(pr)} 个 | 每相机 {PER_CAM} 点")

    c1 = len(gt) == len(pr) and len(gt) > 0
    log(f"  [{'PASS' if c1 else 'FAIL'}] V1/V2 相机数量一致且非空")

    # 每台相机的原点 = 该相机点块的第 0 个点（三条轴都从原点出发）
    o_gt = gt[:, 0, :]
    o_pr = pr[:, 0, :]
    d = np.linalg.norm(o_gt - o_pr, axis=1) * 100
    med = float(np.median(d))
    c3 = med < 5.0
    log(f"  [{'PASS' if c3 else 'FAIL'}] V3 相机原点距离 中位 {med:.2f} cm | "
        f"90% {np.percentile(d,90):.2f} cm | 最大 {d.max():.2f} cm")

    lo, hi = o_gt.min(0) - 1.0, o_gt.max(0) + 1.0
    inside = np.all((o_pr >= lo) & (o_pr <= hi), axis=1).mean() * 100
    c4 = inside > 95
    log(f"  [{'PASS' if c4 else 'FAIL'}] V4 预测相机在 GT 包围盒外扩 1 m 内 {inside:.1f}%")

    # 地图点（灰）用于背景
    mp = np.asarray(o3d.io.read_point_cloud(str(VIS / f"map_{SCENE}.ply")).points)

    for name, (a, b), lab in [("top", (0, 1), "x / y (m)"),
                              ("side", (0, 2), "x / z (m)")]:
        fig, ax = plt.subplots(figsize=(9, 7), dpi=120)
        ax.scatter(mp[:, a], mp[:, b], s=0.4, c="0.75", label="map points", zorder=1)
        ax.scatter(o_gt[:, a], o_gt[:, b], s=16, c="#1f9d3a", label="GT", zorder=2)
        ax.scatter(o_pr[:, a], o_pr[:, b], s=16, c="#d62728", marker="x",
                   label="predicted", zorder=3)
        ax.set_aspect("equal")
        ax.set_xlabel(lab.split(" / ")[0])
        ax.set_ylabel(lab.split(" / ")[1])
        ax.set_title(f"{SCENE}: GT vs predicted camera centers ({name} view), "
                     f"median {med:.2f} cm")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)
        out = VIS / f"preview_{name}.png"
        fig.tight_layout()
        fig.savefig(out)
        plt.close(fig)
        log(f"  已写 {out}")

    ok = all([c1, c3, c4])
    log(f"总结论：{'通过' if ok else '未通过'}")
    (VIS / "verify_vis.log").write_text("\n".join(LOG), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
