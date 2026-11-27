# G1-D + BrainCo Revo2 模型迁移包

本次先迁移**已经训练好的模型与离线推理程序**。笔记本端还没有调通机器人，
因此目前不发送机械臂或手指命令，不假设有可用遥操接口。

## 第一关：笔记本只运行模型，不连接运动控制

下面是 Linux 示例。先确认笔记本操作系统，再选择实际安装方式。

```bash
git clone https://github.com/MedicalWU/G1D_Sim2Real.git
cd G1D_Sim2Real
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python scripts/replay_policy.py --model scan_tactile --smoke
python scripts/replay_policy.py --model scan_no_tactile --smoke
python -m unittest discover -s tests -v
```

`smoke_passed=true` 只表示模型导出后的预测与原模型一致，**不表示机器人抓取、
人体接触或真机安全测试通过**。测试输入是人工构造的软件测试向量。

## 包内模型

- `scan_tactile`：触觉扫查 PPO，输入720维，输出一个法向运动动作。
- `scan_no_tactile`：独立训练的无触觉对照，输入维度不变、触觉通道屏蔽。
- `grasp_initializer`：之前抓取策略的原始权重与配套归一化文件，仅存档；
  不能直接当作真机手指命令。

扫查模型不是从RGB直接输出所有关节运动的端到端策略。它仍需要表面法向、
探头间隙、姿态误差等几何输入；原实验中这些来自仿真特权信息。
指尖五路仿真 touch 也不等于 BrainCo 原始触觉点阵，不能未经标定直接替换。

## 然后我们配合完成

1. 确认笔记本系统、网络连接和官方 SDK，先读取机器人状态，不发动作。
2. 读取 BrainCo 关节与触觉数据，确认编号、量纲、时戳和频率。
3. 按 `schema.json` 构造真实观测，离线或影子推理，只保存输出。
4. 补齐几何估计、FK/Jacobian、独立保护和急停后，再在软仿体上验证接触。

完整边界见 [模型说明](MODEL_CARD.md) 和 [部署步骤](DEPLOYMENT.md)。
不复制整个19GB训练目录，不包含173MiB编译场景，也不包含SonoGym人体资产。
最近的双手拿瓶、拿探头、挤胶演示是脚本动作，不冒充强化学习模型。
