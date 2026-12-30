# 使用自己的六段视频

在仓库根目录操作，使用已安装依赖的虚拟环境，并将 FFmpeg 加入 PATH。准备 data/raw/treadmill/clip1.mp4 至 clip6.mp4。默认顺序为 A 后、A 前、B 侧、A 侧、B 前、B 后，A 为 3 km/h，B 为 6 km/h。实际情况不同时修改 experiments/run_treadmill.py 的 CLIPS，保持每人每视角各一段。

~~~powershell
.venv\Scripts\python.exe experiments/run_treadmill.py
.venv\Scripts\python.exe experiments/treadmill_timestamps.py
.venv\Scripts\python.exe scripts/annotate.py
~~~

分别完成两轮标注，以参与者左右为准。确认每次触地，遇到总数不一致先回看对应片段。两轮均完成后依次执行：

~~~powershell
.venv\Scripts\python.exe scripts/count_reference.py
.venv\Scripts\python.exe experiments/run_real.py
.venv\Scripts\python.exe experiments/run_v2.py
.venv\Scripts\python.exe experiments/run_v3.py
.venv\Scripts\python.exe experiments/report_v3.py
~~~

V3 读取前两版运行日志。结果在 results/real_v3 下，重复运行前请备份旧结果。可选的 ONNX 诊断需另装 requirements-pose.txt 并自备模型。
