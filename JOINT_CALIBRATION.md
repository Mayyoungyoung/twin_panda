# 901 腕部双目、手眼联合标定和挡板测孔

保留 STYT 腕部双目和现有末端。一次实验分为固定棋盘标定和空爪测孔两个阶段。各阶段单独启动。程序不安装候选标定，不抓销、不插销。

## 现场准备

请安全员先按现场规程处理上一轮的持件状态，确认空爪、停机并防止意外启动后再布置。按照[设备手册](https://download.franka.de/documents/100010_Product%20Manual%20Franka%20Emika%20Robot_10.21_EN.pdf)和工位风险评估操作。不要在机械臂或夹爪下方伸手。

- 沿用上一张横竖标尺均实测 100 mm 的棋盘。横向 10 格、纵向 7 格，每格 18 mm。图案大小 180 × 126 mm，内角点 9 × 6。不要重复做打印比例补偿。
- 若仍固定在上次的位置，先保留。重新放置时，取黑白图案中心，放在基座中心沿 +X 向工作台前方约 350 mm、Y 约 0 的木板平面。中心尽量靠近目标，长边平行基座 Y 轴。允许在桌面上转 180°，不转 90°。固定四周空白处，纸面平整、无反光和遮挡。
- 纸与零件、导轨不能叠放。遇到冲突先核对工位布局，不要垫高、拆固定件或手持棋盘。第一阶段不需要销和挡板参与。三组采集中保持棋盘、相机安装、焦距、分辨率和工具配置不变。
- 第二阶段单独安排。在安全员重新允许布置后，挡板稳固落座，两个上层方孔均为空、孔沿无遮挡。测孔不需要抓销。独立量具测得的上口宽、两孔中心距和相对固定工位基准的位置有助于核实 CAD 和绝对误差。

俯视示意，距离从基座中心量到图案中心。

```text
                 +X
                  ↑
        ┌───────────────────┐
        │         ●         │  ● 为 10 × 7 格图案中心
        └───────────────────┘
                  │
              约 350 mm
                  │
        +Y ←  机械臂基座
```

## 901 上的操作顺序

在 `~/twin_panda` 下运行，使用工位现有 Python 3 和运行库。每轮指定新的目录名。示例假定两条标尺实测均为 100 mm。以下每条命令单独执行，检查结果后再进行下一步。

### 1. 离线预览

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 handeye_capture.py preview
python3 handeye_capture.py preview --offset
python3 handeye_capture.py preview --wide
```

预览只使用本机运行库、关节采样和相机模型，不连接机械臂。不能判断现场碰撞、线缆余量或实际图像遮挡。

### 2. HOME 静止检查

确认实验 HOME、空爪、负载配置正确、现场人员已退出、FCI 已激活且安全员全程监护可急停。以下检查连接设备，只拍摄三对原图并预测三组视野，不下发运动。

```bash
python3 handeye_capture.py check runs/J01/check --gauges 100 100
```

程序检查中心距目标不超过 45 mm、板面姿态、双目角点及各视角的图案外边缘余量大于 25 像素。实际可用位置也受朝向和画面范围限制。检查未通过时按具体报错处理，停止后由安全员安排重新布置。

### 3. 分组三次采集

以下命令会驱动机械臂。必须经现场确认，逐组执行并在提示时输入 CAPTURE。每组从空爪实验 HOME 开始，顺利完成时回到 HOME。任何中断均先核对实际状态，不自动重试运动。STOP 文件在段间生效，不能替代急停。

```bash
python3 handeye_capture.py capture runs/J01/center --gauges 100 100
python3 handeye_capture.py capture runs/J01/offset --offset --gauges 100 100
python3 handeye_capture.py capture runs/J01/wide --wide --gauges 100 100
```

三组分别以绕板中心转腕、独立平移与旋转、较大倾角和偏心取景为主。每组 16 个非 HOME 姿态加首尾 HOME，每次拍三对原图，共 162 对。拍摄次序和单调时钟要求三组在同一次开机期间完成。棋盘移动后请重开一轮。

### 4. 离线联合求解

```bash
python3 joint_calibration.py runs/J01/candidate runs/J01/center runs/J01/offset runs/J01/wide
```

从原图提取角点并对三帧取中位数。每组前 12 个姿态参与拟合，后 4 个独立验证。6 次 HOME 用于检查稳定性和独立报告。左右目分别估计 fx、fy、cx、cy 和 k1、k2、p1、p2、k3。随后联合优化双目外参、左目到末端的变换、基座下的固定棋盘位姿及每次拍摄的局部棋盘位姿。图像与机械臂几何约束使用 0.2 px 和 1 mm 相对权重，采用稳健损失。这些是拟合超参数。

候选目录中的 `joint_stereo.npz` 与 `joint_report.json` 必须配套，手眼字段 `ee_T_left_m` 使用原始左目坐标和米。检查原参数与新候选在相同留出视角下的中心 XY 均方根、最大偏差、角点重投影和左右行差。两组历史资料仅支持显式 `--replay-pair` 离线诊断。控制程序仍读取工位的现用参数。

### 5. 空爪检查已落座挡板

先完成第二阶段布置并重新确认测孔路径的现场条件。第一条只做离线预览。第二条含 `--execute` 会在交互确认后驱动机械臂。第三条只读本轮照片和配套候选，写出新报告。

```bash
python3 right_hole.py runs/J01/plate
python3 right_hole.py runs/J01/plate --execute
python3 cad_aperture.py runs/J01/plate runs/J01/candidate runs/J01/plate_compare.json
```

几何取自 `03_end_stop.stl` 上表面，两个方孔宽 8 mm，中心距 64 mm。先独立估计孔距并保留原始值，避免强制符合 CAD 后用同一尺寸自证精度。再用双目近侧孔缘和两条横向边约束，按挡板水平落座假设拟合 XYZ 和平面转角。对四种高度分别整组留出，将回程 200 mm 留给重复性检验。同一轮的相机原始参数必须一致。

报告中的 `max_held_xy_mm` 表示不同高度测量之间的最大平面分歧。即使小于 0.5 mm，也需用独立真值核对孔心和重复抓取后的销尖。倾斜或未落座的挡板不适用此模型。报告不产生运动指令。

### 离线测试

```bash
python3 -m unittest -v test_joint_calibration test_relative_fit
```

测试覆盖联合优化解析导数、三个采集组的拟合与留出划分、合成双目参数恢复、CAD 孔缘几何以及缺帧拒绝。
