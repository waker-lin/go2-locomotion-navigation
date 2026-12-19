# Go2 四足强化学习运控与局部导航

[▶ 完整视频 · 2 分 20 秒](https://waker-lin.github.io/go2-locomotion-navigation/Demo.html) · [双障碍绕行 · 01:06](https://waker-lin.github.io/go2-locomotion-navigation/Go2.mp4#t=66,83.7) · [在线演示](https://waker-lin.github.io/go2-locomotion-navigation/) · [交互轨迹回放](https://waker-lin.github.io/go2-locomotion-navigation/replay.html) · [运控视频](docs/media/locomotion.mp4) · [算法实现](src/README.md)

我在 Isaac Lab 中用 PPO 训练 Go2 跟踪速度指令，再把学到的步态策略接入 FDM–MPPI 局部规划器。项目围绕两个问题展开：如何让四足机器人走得更稳，同时保留侧移能力？遇到障碍时，规划器怎样引导它绕行到达？

## 我做了哪些实验

| 方向 | 实现与验证 | 关键结果 |
|---|---|---|
| [强化学习与运控](docs/media/ppo-training.png) | 50 Hz Actor 将 45 维观测映射到 12 个关节残差，200 Hz PD 跟踪目标角。固定 Actor 输入，对比 Critic 的接触信息和奖励设计 | 8 个微调分支，每个分支 2 个随机种子，分别更新 200 次 |
| [步态与奖励消融](docs/media/gait_contact.png) | 加入对角接触奖励和承重足滑移惩罚，分别检查前进和侧移表现 | 前进时对角双支撑占比从 49.9% 升至 55.8%，侧移 RMSE 从 0.1808 增至 0.2209 m/s |
| [动力学预测与导航](https://waker-lin.github.io/go2-locomotion-navigation/replay.html) | FDM 预测候选速度指令下的运动和失败概率，MPPI 滚动选取指令。固定底层控制器，对比直接规划和网格子目标引导 | 144 组留出测试中，直接规划到达 75 次，网格引导到达 76 次。下方成功案例展示局部改进，整体增益有限 |

[![Go2 直接规划与网格引导对照](docs/media/navigation.webp)](docs/media/navigation.mp4)

上图为开发场景的两倍速演示。左侧直接规划在 20 秒超时，右侧引导规划在 17.64 秒到达。[原速视频](docs/media/navigation.mp4) · [同回合轨迹](https://waker-lin.github.io/go2-locomotion-navigation/replay.html?case=recheck/staggered/obstacle/12731/0)

## 上阶专项训练的新结果

[查看完整实验与退化分析](docs/ascent.md) · [实际仿真视频](docs/media/ascent.mp4) · [逐时刻轨迹](data/ascent/tracks.csv)

![上阶专项对照](docs/media/ascent.jpg)

修正训练朝向与实际指令生成后，两个种子各微调 400 次 PPO 更新。在同一 4 cm 阶梯起点、0.5 m/s 前进指令下，原策略 12 秒前进 0.55 米，两个专项策略分别前进 5.19、4.99 米并走上平台。平地侧移和转向显著退化，因此未替换导航控制器。该上阶检查每模型一个起点，尚未估计通过率。

## 六组对照视频

[打开视频展厅](https://waker-lin.github.io/go2-locomotion-navigation/#films) · [在线切换 144 组目标](https://waker-lin.github.io/go2-locomotion-navigation/#cases)

|案例|观察重点|
|---|---|
|[01　侧移时，为什么四足始终着地？](docs/media/lateral.mp4)|asym 与 reward 接收相同的 0.25 m/s 侧移命令。观察右侧四条接触带，四足同时着地时，侧移均速几乎为零。|
|[02　前进时，哪两只脚一起落地？](docs/media/forward.mp4)|前进指令 0.50 m/s。对比左前与右后、右前与左后两组接触带，检查对角支撑的时序。|
|[03　Critic 多看八个量，有什么变化？](docs/media/critic.mp4)|右侧 contact 在训练时加入四足接触力模和水平速度模，推理时两边 Actor 都只看 45 维观测。|
|[04　侧推后转过折角](docs/media/bend.mp4)|第 5 秒沿世界 +y 施加 0.5 m/s 速度增量。直接规划停在起点附近，引导规划在 19.84 秒到达。|
|[05　走得更短，却没能到达](docs/media/slalom.mp4)|右侧路径为 6.52 米，截止时仍距终点 0.54 米。左侧走了 7.76 米，并在时限内到达。|
|[06　两种路线都可行，哪条更快？](docs/media/mirror.mp4)|低起伏地面上，直接规划用时 12.88 秒，引导规划用时 17.42 秒。几何引导并非总能节省时间。|

前三段用 MuJoCo 在固定机身上重放 Isaac 关节角，色条和速度来自种子 42 的单环境原始记录。后三段为既有独立测试的 XY 轨迹回放。六段均不增加实验样本量。[回放口径与索引](data/replays.md)

![Go2 控制系统架构](docs/media/system.svg)

## 从关节控制到绕行

- **运控**　50 Hz 的 PPO Actor 接收 45 维观测，输出 12 个关节残差。目标角为默认角加 0.25 倍残差，200 Hz 的 PD 执行跟踪。独立测试覆盖[随机化、地形课程与动作惩罚](docs/media/control-ablations.png)。
- **预测**　FDM 根据地形、10 帧历史与未来 10 步候选指令预测运动和失败概率。5 组输入各训练 4 个种子。旋转箱体测试中，完整输入、去地形、去未来指令的 XY RMSE 分别为 0.1881、0.2725、0.3853 米。实际导航冻结的模型为 0.2458 米。[预测消融](data/navigation/prediction.csv)
- **规划**　MPPI 每 0.1 秒评估 512 条候选，结合目标、几何与风险代价执行首条指令。用射线命中点建立 0.1 米网格并选取子目标。修复了部分环境结束后候选与观测行错位的问题。[批次修复](src/active_batch.py) · [网格引导](src/route_guidance.py)

## 新布局上，减少停滞能提高到达率吗？

开发集 288 回合单列。独立测试采用 4 种新布局 × 3 种条件（平地、低起伏、侧推）× 3 个种子 × 4 个目标 × 5 种方法，共 720 回合。

|方法|到达数 / 144|到达率|失败记零的路径效率|批规划 p50 / p95（毫秒）|
|---|---:|---:|---:|---:|
|直接恒速|69|47.9%|0.381|11.0 / 14.2|
|直接 FDM|75|52.1%|0.403|51.4 / 61.6|
|引导恒速|18|12.5%|0.117|17.3 / 34.0|
|引导 FDM|76|52.8%|0.453|57.3 / 76.9|
|引导 FDM 去风险|78|54.2%|0.465|27.5 / 47.0|

引导使 FDM 停滞超时从 68 次降至 6 次，但新增 20 个到达也丢失了 19 个。引导后的 68 次超时中有 55 次终点距目标不足 0.75 米。当前结果未显示独立风险项提高了到达率。[逐回合数据](data/navigation/unseen-episodes.csv) · [布局分项](docs/media/unseen-cases.png)

到达要求距离小于 0.5 米且根部六维速度范数低于 1。20 秒截止。机身或头部接触力超过 1 N 优先判失败，720 回合中未出现此类终止，足部碰撞不在该统计内。效率取直线距离与行程之比并封顶 1。规划耗时每批含 1 至 4 个环境，剔除各组前 5 次预热，未计物理步进和渲染。

## 奖励设计与非对称 Actor–Critic

原策略已有 45 维 Actor 与 60 维 Critic。以相同 Actor 初始化，重建 Critic 与 Adam，统一 68 个 Critic 输入槽，未用项补零。8 个分支各 2 个种子，每个微调 200 次更新。共评估 1,632 个 Isaac 窗口和 256 个 MuJoCo 回合。

- **奖励权衡**　相对同预算 asym，新增对角接触和承重足滑移惩罚后，平地前进对角双支撑占比从 49.9% 提高到 55.8%，绝对关节机械功率从 40.07 降至 34.40 W，侧移 RMSE 却从 0.1808 升至 0.2209 m/s。
- **特权观测**　单独增加四足接触力和水平速度共 8 维后，侧移 RMSE 降至 0.1208 m/s。原策略为 0.0842 m/s，导航继续冻结原策略。
- **更新核验**　用 NumPy 对 6,144 条真实转移复算 GAE 与裁剪目标。1,311 条概率比越界，909 条实际改变策略目标，损失与 Torch 相差约 5.8 × 10⁻⁹。

![步态与侧移失效分析](docs/media/summary.png)

<a id="verify"></a>
## 离线复核

使用 Python 3.10+，在仓库根目录执行。下载后直接打开 [docs/index.html](docs/index.html) 即可离线浏览。

~~~bash
python -m pip install numpy
python tools/verify_results.py
python tools/verify_control.py
python tools/verify_ppo.py
python -m unittest discover -s tests -v
~~~

[运控数据说明](data/control/README.md) · [算法与测试边界](src/README.md) · [PPO 曲线](docs/media/ppo-training.png)

本仓库提供实测数据、离线复算和提取的 NumPy 算法。完整训练权重、机器人资产和仿真环境未发布。原实验在单张 RTX 4090 上完成，使用 Isaac Sim 4.5、Isaac Lab 2.2.1（运控）与 2.1.1（导航）、RSL-RL 2.3.3 和 MuJoCo 3.3.6。结论仅限仿真，未验证真机或复现 ETH 论文指标。

## 上游项目

[Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab) · [Isaac Lab](https://github.com/isaac-sim/IsaacLab) · [RSL-RL](https://github.com/leggedrobotics/rsl_rl) · [ETH FDM](https://github.com/leggedrobotics/fdm) · [legged_gym](https://github.com/leggedrobotics/legged_gym)
