# HLoc-HOVSG-Localization

基于 HOV-SG 语义点云与 SuperPoint 描述子的单目 6DoF 视觉重定位。
输入一张 RGB 图像，输出相机在场景坐标系下的位姿；推理不使用深度图，不使用查询帧真值。

Python 3.9 · PyTorch 2.8 (cu128) · Replica

![trajectory](results/figures/preview_top.png)

office0 俯视：灰点为地图，绿点为真值相机中心，红叉为预测相机中心（200 台，每 5 帧一台）。

---

## 数据

| 项 | 设置 |
|---|---|
| 场景 | Replica office0 / office1 / office2 |
| 图像 | 1200×680，fx=fy=600，cx=599.5，cy=339.5 |
| 序列长度 | 每场景 2000 帧 |
| 建图帧 | 偶数帧，1000 帧 |
| 查询帧 | 奇数帧；三场景各 200 帧（stride 10），office0 全序列 1000 帧 |
| 地图 | HOV-SG `full_pcd.ply`，2D-3D 描述子地图（点坐标 + 256 维描述子） |

---

## 方法

1. 离线：逐帧 SuperPoint 关键点 + 深度反投影生成 3D 点。
2. 离线：voxel 0.03 m 聚合（保留被观测 ≥2 次的体素），吸附到 HOV-SG 点云最近点（容差 6 cm）。
3. 在线：查询图 SuperPoint 描述子与地图描述子做比值检验匹配（0.85）。
4. 在线：RANSAC PnP 解 6DoF 位姿。

可选检索分支：VLAD 全局描述子（K=64 → PCA 256）+ 观测索引，检索 top-k 建图帧后用可见点并集匹配。

---

## 结果

### 精度（200 帧/场景）

| 场景 | 地图点数 | 贴合格网中位 | PnP 成功率 | 平移中位 | 90% | 旋转中位 | 内点率 |
|---|---|---|---|---|---|---|---|
| office0 | 26,698 | 0.55 cm | 100% | 1.10 cm | 2.23 cm | 0.21° | 50.9% |
| office1（低照度） | 9,656 | 0.53 cm | 100% | 1.51 cm | 2.77 cm | 0.37° | 46.3% |
| office2 | 26,101 | 0.54 cm | 100% | 1.14 cm | 2.43 cm | 0.19° | 58.3% |

描述子随机置换对照：成功率 0.0% / 0.5% / 0.0%。

![scenes](results/figures/fig_scene_comparison.png)

### 全序列（office0，1000 非建图帧）

| 帧数 | 成功率 | 均值 | 中位 | 90% | 最大 | 旋转中位 |
|---|---|---|---|---|---|---|
| 1000 | 100% | 1.57 cm | 1.26 cm | 2.68 cm | 18.53 cm | 0.25° |

按误差分档：<1 cm 35.2%、<2 cm 78.8%、<5 cm 98.1%、<10 cm 99.3%。
误差超过 5 cm 的 19 帧中 14 帧位于 1519–1585 连续段。

![cdf](results/figures/fig_precision_cdf.png)

![error-by-frame](results/figures/fig_error_by_frame.png)

### 空间留出（office0）

建图 [0, 1799]，测试 [1800, 1999]：200 帧，成功率 100%，平移中位 1.19 cm；
距最近建图帧中位 64.6 cm，光轴夹角中位 133.8°；建图侧对应置换后成功率 0.5%。

### 延迟（office0，200 帧，单线程）

| 口径 | forward | match | pnp | total 中位 | 吞吐 |
|---|---|---|---|---|---|
| 磁盘读 JPEG | 21.6 ms | 3.4 ms | 9.5 ms | 75.9 ms | 13.2 FPS |
| 图像在内存 | 19.9 ms | 3.3 ms | 9.4 ms | 33.3 ms | 30.0 FPS |

![latency](results/figures/fig_latency_breakdown.png)

### 检索（200 帧/场景，k=5）

| 场景 | 检索 | 全图（点/中位/匹配+PnP） | k=5（点/中位/匹配+PnP） |
|---|---|---|---|
| office0 | 1.46 ms | 26,698 / 1.31 cm / 12.5 ms | 5,914 / 1.15 cm / 15.7 ms |
| office1 | 1.20 ms | 9,656 / 1.51 cm / 15.8 ms | 2,359 / 1.19 cm / 16.0 ms |
| office2 | 1.30 ms | 26,101 / 1.14 cm / 8.4 ms | 5,592 / 1.14 cm / 8.2 ms |

合成 ×10 地图（266,980 点）：匹配 34.6 → 2.2 ms，候选点 7,463。

![retrieval](results/figures/fig_retrieval_scaling.png)

### 鲁棒性（office0，50 帧/组）

| 扰动 | 平移中位 | 90% | 内点率 |
|---|---|---|---|
| 无 | 1.31 cm | 2.48 cm | 55% |
| 关键点噪声 1 px | 1.41 cm | 2.67 cm | 49% |
| 30% 错误对应 | 1.75 cm | 3.65 cm | 38% |
| 地图点噪声 2 cm | 4.41 cm | 8.02 cm | 14% |

![robustness](results/figures/fig_robustness.png)

### 语义接口（office0）

文字检索 Recall@5：核心 16 类 93.8%，全部 26 类 76.2%，随机基线 10.2% / 16.3%。
类别门控用于定位：23.08 → 23.20 ms，精度下降，故不参与定位。

![semantic](results/figures/fig_semantic_r5.png)

---

## 复现

```bash
# 数据检查 / 抽特征 / 建图
python code/check_scene.py
python code/extract_feats_scene.py --scene-root /path/to/office0 --out /path/to/feats.h5
python code/build_desc_map.py --out results/desc_map_office0.npz

# 定位
python code/run_hloc_evaluation.py --frame 775
python code/run_hloc_evaluation.py                     # 奇数帧 1000 帧
python code/run_hloc_evaluation.py --all-frames        # 全部 2000 帧
python code/run_hloc_evaluation.py --vis --vis-stride 5

# 验收
python code/verify_desc_map.py
python code/verify_map3d.py
python code/verify_crossview.py
python code/verify_multiscene.py --scenes office0 office1 office2
python code/verify_retrieval.py --limit 200 --ks 5 --scale-test 10
python code/verify_vis.py

# 图表
python code/make_figures.py
```

结果表中的三场景数字对应 `results/eval/office{0,1,2}_200.csv`。
`BASE`（默认 `/mnt/d/dataset`）与 `SCENE`（默认 `office0`）可用环境变量覆盖。
环境依赖见 [`env/HOV-SG_HLoc_environment.yml`](env/HOV-SG_HLoc_environment.yml)。

MeshLab：打开 `results/meshlab/all_office0.ply`（地图灰 + GT 绿 + 预测红），
或分别打开 `map_office0.ply` 与 `cameras_pred_office0.ply`。

---

## 仓库结构

```
code/                 18 个脚本（定位、建图、特征、验收、作图）
env/                  环境依赖
results/
  eval/               逐帧 CSV + 汇总 JSON
  tables/             索引元信息、语义证据、位姿对照
  figures/            图表
  meshlab/            PLY 可视化
```

---

## 说明

- 成功率为 PnP 收敛率；误差阈值口径见上表分档。
- 检索 R@k = 100% 为饱和值（建图帧沿轨迹密布，相邻约 1 cm）。
- 三场景规模下检索端到端不变快（PnP 占 8–9 ms）。

## 许可

MIT。基于 [HLoc](https://github.com/cvg/Hierarchical-Localization)、
[HOV-SG](https://github.com/hovsg/HOV-SG) 与 [Replica](https://github.com/facebookresearch/Replica-Dataset)。
