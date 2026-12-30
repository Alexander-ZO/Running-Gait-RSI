# Running-Gait-RSI · 步态计数的递归自我改进实验

系统根据整段视频的触地次数误差调整检测规则，并用历次修改的收益更新下一轮的选择策略。姿态模型权重保持固定。

## 最小闭环复现（无需视频）

使用 Windows x64、Python 3.9.13，在仓库根目录执行以下命令。仅需 NumPy 和 SciPy。安装完成后可断网运行，使用普通 CPU 即可。

~~~powershell
py -3.9 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-core.txt
.venv\Scripts\python.exe experiments/reproduce.py
.venv\Scripts\python.exe scripts/verify_evidence.py
~~~

第一条实验命令从公式生成四组轨迹，重新搜索并逐轮校验 500 个候选和 10 组策略状态。第二条命令独立核对历史实拍记录。两个入口均不需要原项目。完整测试、视频标注和姿态推理需安装下节的完整依赖。

|模拟留出损失（越低越好）|默认检测器|冻结策略统计量|学习策略统计量|
|---|---:|---:|---:|
|五种子均值|1.0000|0.0885|0.0794|

打开 results/synthetic/paired/summary.json 查看逐种子结果。learn0.json 与 frozen0.json 为同一种子下的两组完整记录。每轮可检查 before、candidate、metrics、reward、accepted 和 parent，末尾含留出预测及策略状态。预期输出包含 Verified 500 和 Verified 1250。固定环境下重复运行会覆盖相同文件。请保留默认断言检查，不使用 python -O。

[实验技术说明与局限](docs/实验原理.md) · [模拟入口](experiments/reproduce.py) · [策略更新](src/rsi/v3.py) · [检测与反馈](src/rsi/evaluator.py)

## 完整环境与单轨迹演示

仅核对归档结果时，使用 Python 3.9 执行 `python scripts/verify_evidence.py` 即可。脚本逐轮检查父版本、收益与接受决定，再从留出损失重算 18 行均值和标准差。

在 Windows PowerShell 中运行模拟实验（测试环境为 Python 3.9.13）：

~~~powershell
py -3.9 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s tests
.venv\Scripts\python.exe experiments/demo_v3.py
~~~

模拟器生成双脚交替运动轨迹，固定种子 7。打开 `results/synthetic/v3.json` 可查看 50 次修改和保留的配置。模拟得分与下表的实拍结果分开计算。

## 实拍实验

六段非同步跑步机视频，2 名参与者、3 种视角。表中为关闭频域后处理时的平均留出损失（%，越低越好）。每个随机种子先对六段视频取均值，再对五个种子取均值。

|留出方式|随机搜索|V1|V2|V3|
|---|---:|---:|---:|---:|
|跨人|34.01|39.82|36.75|30.10|
|跨视角|32.30|40.18|43.20|34.26|

V3 在跨人划分中较随机搜索降低 3.91 个百分点，在跨视角划分中高出 1.96 个百分点。两名参与者使用不同速度，跨人差异同时包含速度差异。

![方法对比](assets/comparison.png)

- [实验原理与结果解读](docs/实验原理.md)
- [自备数据运行说明](data/README.md)
- [决策记录](evidence/iterations.csv) · [留出损失](evidence/losses.csv) · [跨代复测](evidence/transfer.csv) · [方法汇总](evidence/v3.csv)

实拍记录来自原实验。仓库排除了视频、音频、关键点、个人标注及论文，支持模拟重跑与实拍统计复核。重新推理原六段视频需要本地原始数据。发布版单独实现视频读取适配器，未引入原项目的旧基线源码。

