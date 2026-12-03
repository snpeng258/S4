# 可见光 12.1：1500 nm 金光栅，入射角 60°

总装只有一台大靶面相机，光轴固定，半角按 6.4°（样品到相机原点 166 mm，靶面半宽 18.5 mm）。0 级进光斑分析仪。−1 级没有接收相机。方位角沿用 S4：0° 时光栅矢量在入射面内，90° 时垂直入射面。

样品是硅基底上的金光栅。周期 1500 nm，线宽 750 nm，槽深 300 nm，侧壁角 85°。周期在这次反演里已知，待反演的是线宽、槽深和侧壁角。入射角固定 60°。

## 光学常数

CXRO 的 `Au.txt` 止于约 40 nm，`si.txt` 止于约 0.18 nm。375、405、445 nm 若沿用那两张表，插值会给出接近真空的 ε。可见光改从 refractiveindex.info 的 CC0 数据库补进 `shared/materials.lua`：

| 材料 | 文献 | 页面 |
|---|---|---|
| Au | P. B. Johnson and R. W. Christy, Phys. Rev. B **6**, 4370 (1972) | https://refractiveindex.info/?shelf=main&book=Au&page=Johnson |
| Si | M. A. Green, Sol. Energy Mater. Sol. Cells **92**, 1305 (2008)，300 K | https://refractiveindex.info/?shelf=main&book=Si&page=Green |

库文件在 https://github.com/polyanskiy/refractiveindex.info-database 。原先 Au 在 633 nm 的单点近似已换成 Johnson 表上的相邻点。相邻波长相距超过 100 nm 时不做线性插值，改用较近的那个端点。可见光波长落在 Johnson / Green 的点与点之间，仍按表插值。Si 的 CXRO 表只到约 0.18 nm，13.5 nm 因此继续用那张表的端点，和补可见光之前一样。

## 相机收得到的方位角

光轴仍是总装里那一根，对准 θ ≈ 61.5°、φ = 90° 的三波长 +1 级平均方向。入射角改成 60° 之后，整数方位角上 +1 级还在 6.4° 锥里的范围是：

| 波长 | +1 级在靶面上 |
|---:|---|
| 375 nm | 82°–93° |
| 405 nm | 84°–95° |
| 445 nm | 86°–96° |

82° 上只有 375 nm 的 +1 级，96° 上只有 445 nm。三波长同时在靶面上是 86°–93°。0 级在这些方位角上都进光斑分析仪。传播条件比这个窗口宽（405 nm 大约从 68° 起就能传播），落在靶面外的 +1 级不进反演。

采样就做在 82°–96°：

| 掩膜 | 步长 | 方位角 |
|---|---:|---|
| d1 | 1° | 82°–96°，15 点 |
| d2 | 2° | 82°、84°、…、96°，8 点 |
| d5 | 5° | 85°、90°、95° |

5° 网格在这个窗口里只有三个点，80° 和 100° 的 +1 级不在这台固定相机上。

## 抗误差怎么比

最密的 1° 网格算一张雅可比。2° 和 5° 是它的行子集，CRLB 不用重跑 S4。蒙特卡罗用 `run_crlb_mc.py` 的 A 模式：从真值出发的 LM，噪声仍是现有的两台相机模型（N0 = 10^6，功率抖动 1%）。不建光谱库，也不跑遗传算法。

```bash
cd inverse
python3 fim_study.py --config config_visible_p1500.yaml --layout-only
python3 fim_study.py --config config_visible_p1500.yaml
python3 run_crlb_mc.py --config config_visible_p1500.yaml --mode probe
python3 run_crlb_mc.py --config config_visible_p1500.yaml --mask d1 --mode A
python3 run_crlb_mc.py --config config_visible_p1500.yaml --mask d2 --mode A
python3 run_crlb_mc.py --config config_visible_p1500.yaml --mask d5 --mode A
```

`probe` 先看一次 A 的墙钟，再决定 40 次要不要并行。三个 mask 写到不同子目录，可以同时开。
