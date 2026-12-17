# 用 NumPy 检查 Go2 运控和导航逻辑

这里提取了项目在 Unitree RL Lab、Isaac Lab、RSL-RL 和 ETH FDM 上增加的实验逻辑。原训练和规划使用 PyTorch 与仿真器，离线版改用 NumPy 和合成输入，只验证公式、数据排列和局部规划行为。仓库未在此实现上游 PPO、动力学网络或 MPPI 优化器。测试无需模型权重、GPU 或 Isaac Sim。

在仓库根目录运行，建议 Python 3.10 以上、NumPy 1.23 以上。

```bash
python -m unittest discover -s tests -v
```

## 两个最小示例

```python
from src.locomotion import reward_delta
from src.route_guidance import RouteGuide

# 两个前足各承重 20 N，各以 1 m/s 横向滑动。前进指令 0.5 m/s。
r = reward_delta([[20, 20, 0, 0]], [[1, 1, 0, 0]], [[0.5, 0, 0]], "reward")
print(r)  # [-0.0144] = (-0.12 - 0.60) × 0.02

# 目标在正前方 4 m。射线在前方偏左测到高于地面 0.21 m 的障碍。
guide = RouteGuide([0, 0], [4, 0])
xy, resample = guide.update([0, 0], [[1.5, 0.25, 0.21]], height=0)
print(xy, resample)  # [ 1.3 -0.8] False
```

## 运控改了什么

[locomotion.py](locomotion.py) 以左前、右前、左后、右后为足序。`foot_inputs` 分别按名称对齐力传感器和刚体速度。`diagonal_cost` 用大于 1 N 的接触力模判断支撑，同时惩罚对角不一致及支撑足数偏离 2。平移指令从 0.20 到 0.45 m/s 线性开启惩罚。`load_cost` 对支撑足水平速度平方做负载加权。三维净力模和足部刚体速度只能近似衡量接触点滑移。`reward_delta` 只返回本次新增两项经控制步长积分后的值。

原 Go2 已有非对称观测。Actor 接收带噪的 45 项，Critic 原有 60 项。`critic_input` 把原 Critic 的 `[3:36]` 与 `[48:60]` 拼回 45 项共享观测，把真实机身线速度与关节力矩放到 `[45:60]`，最后 8 项留给四足力模与水平速度模。各分支均使用 68 个输入槽，未启用部分置零，Actor 输入维度不变。

| 分支 | Critic 可用信息 | 新增惩罚 |
|---|---|---|
| sym / clean | Actor 的同一份带噪输入 / 对应的干净输入 | 无 |
| asym / fixed | 干净输入加原有 15 项特权量 | 无，fixed 仅改变 PPO 学习率调度 |
| contact | asym 加 8 项足端信息 | 无 |
| sync / reward | 同 asym | 对角支撑 / 对角支撑加承重足滑移 |
| combo | 同 contact | 同 reward |

学习率调度仅作为配置记录。原实验从同一 Actor 和探索标准差开始微调，各分支重建 Critic 和优化器。对角项与滑移项没有做完整析因实验。

## 导航为何要对齐两套编号

[active_batch.py](active_batch.py) 修复了部分环境结束后，模型观测和速度候选可能对应不同机器人的问题。以活动编号 `[3, 1]` 为例，模型的局部行 0、1 应读取全场景行 3、1。`pack_fdm` 只对四类模型观测按活动编号取行，保留全局起点、目标和重采样标志，规划器仍使用原编号。[回归测试](../tests/test_navigation.py) 给每行填入可识别的值，先复现错位，再与完整批次相同候选的对应行比较。该测试无需运行真实 FDM。

[geometry.py](geometry.py) 为恒速和学习动力学候选计算相同的几何惩罚。从起点到首个预测点及之后各段均插入 5 个采样位置，求与可见障碍点的最近距离。默认半径含裕量为 0.62 m。每条候选返回一个惩罚，保留末尾单维以便加到各时间步的代价上。

[route_guidance.py](route_guidance.py) 在每个回合保存独立的 0.1 m 栅格。只累积高出地面 0.2 m 以上的有效射线命中点，结合 0.72 m 膨胀带、净空和上一条路径选择约 1.55 m 前视子目标。停滞时返回重采样标志。调用方继续用原目标判断是否到达。

原网格搜索使用 SciPy 距离变换与 scikit-image 几何最短路。这里用 NumPy 计算欧氏距离场，用八邻域 Dijkstra 搜索，等代价路径可能不同。未知区域暂按可通行处理，障碍记忆不会自动清除。起终点越界或搜索失败会回退到原目标，不能保证直线路径无碰撞。离线实现的耗时不代表原仿真的规划延迟。
