# TwinSift 滑台装配实验

在 901 的 `~/twin_panda` 运行。默认入口必须明确选择模式。实机只适用于本工位的 Panda、当前手指和腕部 STYT 双目、对应示教基准与固定导轨。请确认空爪 HOME、部件复位、工位隔离、现场人员监护和急停就绪，遵守设备手册。FCI 激活本身无法确认这些条件。

```bash
ssh 901
cd ~/twin_panda
python3 experiment.py --test
```

| 命令 | 操作 |
|---|---|
| `python3 experiment.py --static` | 在 HOME 读取状态、拍照、计算深度，无运动命令 |
| `python3 experiment.py --survey` | **空爪运动**，高位巡拍后仿真、修复、映射 |
| `python3 experiment.py --execute` | **实机运动**，从新巡拍开始，双次仿真通过后自动衔接装配 |
| `python3 report.py runs/实验目录` | 汇总各队列到 summary.csv，无运动 |

首次运行可在终端隐藏输入 DeepSeek 密钥，也支持 DEEPSEEK_API_KEY。模型为 deepseek-flash。只发送部件 XY、角度和可选技能参数。未向 API 传输图像、关节数据和历史记录。

## 实验路径

启动检查由 `vision.py` 的 `check_start` 执行。按工位负责人指定值，250 次读数中外力矩三轴向量模长的最大值必须严格小于 1.8 N·m。该值仅用于 Python 启动检查，不修改控制器配置。

使用 `python3 repeatability.py runs/live01` 离线比较同一轮的初次巡拍与滑块放置后的挡板巡拍。两组拍摄需使用相同标定，零件区与导轨区各两个视角，每个视角三对原图。输出 `repeatability.json` 记录三帧中位数下的 XY 和 Z 变化、孔距、极线误差及相对定位柱的销帽视差残差。仅比较两次都应保持静止的特征。该结果反映重复性，不能单独确认绝对定位精度，也不替代接触前的定位检查。实际挡板技能的 0.85 像素校验仍在生效。

1. `vision.py` 读取 FCI、新建实验时拍摄十个视角（含三个正交视角）。手眼标定、极线校正、Fast FoundationStereo、轮廓和相对基准共同定位。由 64 mm 双孔和 92 mm CAD 偏置恢复导轨中心。高度使用支撑面和 CAD，滑块方向沿用工位约定，销筒与销同心。擦拭件是场景占位，不执行清洁。初始巡拍在本轮估计手眼横向偏差。
2. `planner.py` 用实测初态搭建 MuJoCo 2.3.7 场景并检查静置偏移。生成分部件的有界参数表，再由 DeepSeek 组合 8 个方案。拒绝越界索引、重复调用和无效计划。冻结的步骤风险 MLP 及耗时模型按通过概率与预计验证秒数之比排序。小概率只用于排序。
3. `verify.py` 在完整控制器内保存可编辑调用前的检查点。失败时由技能依赖关系限定局部参数，按校准的后缀概率和预计耗时重新入队，每个谱系最多两轮。修复使用原 E3 有界枚举。默认核验预算 1800 秒，使用同一物理抽样复用前缀，独立抽样全程复验另计。无通过方案则结束。默认单队列，`--branch P07` 等可另建仿真队列。实验中也可用 `replay.py RUN ACTION` 并行计算另一抽样，`report.py RUN --select` 从已完成的两次通过记录中按原始 MLP 名次锁定方案。
4. `skills.py` 核对场景、方案、两个仿真回执和抽样编号。固定顺序为滑块、挡板、右销、左销、手柄。旧技能要求这个顺序。真机复用示教姿态、抓宽、力和局部接触策略，每阶段重拍并检查漂移。映射方案的工序和速度，仿真抓取偏移、接触力、压入深度不直接下发。因此实物执行与仿真轨迹存在差异。
5. `execute.py` 使用原有 panda_py、libfranka 轨迹驱动和夹持反馈。关节转运指令比例最多 2.2%，直线平移目标上限 10 mm/s，低速段最多 5 mm/s，插销配合段最多 1.7 mm/s，夹爪最多 5 mm/s。限速为轨迹参数，实际速度以记录为准。两销只到本工位基座系 EE Z=43 mm 的上孔松爪位，张开 6 mm 后上退 100 mm，再回 HOME。该 Z 值不是插入深度。保留夹持、接触、定位柱和销帽复核。

出现异常立即按现场规程处理。程序不会自动清错、复跑或强制松爪。遇阻可能保持夹持。向本轮目录创建 STOP 文件可阻止后续动作，当前执行段无法靠该文件中断，现场急停始终由监护人员操作。不要重放旧目录的运动命令。

## 本轮视觉基准

- 只在本次实验的 camera 和对应工序目录内测量。续跑保留已通过仿真校验的初始场景坐标，使用 camera 原图重新计算相对偏移。新实验不需要旧图、历史命令或历史配准文件。
- registration.py 检查拍摄时间、三帧完整性、静止位姿及标定。每个视角分别取三帧中位数，挡板测量用两组四柱估计共同视差偏移，双销帽独立校验，再核对孔距、双目高度、左右孔缘平面和柱孔刚体拟合。密集深度由 burst_depth.py 对每视角的三对原图分别推理后取中位数。
- 近景无法直接拿高位照片匹配。near.py 在挡板和一号销抓取之前，先沿预检的转运路径空爪到悬停位，静止拍三帧，原路回 HOME。参考图用于检测相对于本轮目标的偏差，不能证明初始场景的绝对定位精度。销杆用本次夹持后的高位照片检查转运过程中是否变化。缺失或不一致即停止，无历史模板回退。
- 追加 `--review-near` 可在空爪回位后暂停检查各阶段 empty_hover 下的照片和 check.json。确认后将终端显示的一次性字符串写入该工序目录的 review.txt。180 秒超时后本次流程结束。仅用于本次人工复核，勿预置确认文件。

## 挡板接触后的离线复核

`python3 review_stop.py runs/live01 --board-mm 1 --observed-side outer` 仅从本轮数字孪生、夹持与回抬记录、static_inspection/unloaded 静止测量计算候选偏移的四角水平净距。outer 表示现场观察到远离木板的一侧受阻。单位为毫米，geometric_mm 为名义几何间隙，with_station_reserve_mm 还扣除工位预留量。负数表示预计干涉或余量不足。模型假设刚性夹持，柱高沿用工位的 11 毫米。观察侧只作记录，不能据此推断精确偏移或接触已解除。该命令不连接设备，不生成运动命令。

## 记录与复现

本轮 live01 的挡板续跑检查点已经用过。续跑期间通过高位和近景检查，随后下放触发接触保护，执行回抬后中断。请勿重放。只读检查可用 `python3 diagnose.py runs/live01 --idle`。续跑目录 resume_stop 下的 run.json、feedback.json、stop_hover.json 和 stop_landing.json 记录末次状态。工位库打印的“相对成功图”是原有文字，本流程实际使用同轮 stop/empty_hover 的三帧中位图。

以后仅在滑块已释放、返回空爪 HOME、首次挡板空爪巡拍中断的情况下，才可用 `python3 execute.py runs/实验目录 --resume-stop` 预览尚未用过的检查点。现场保持原状、人工确认滑块状态和监护条件、仍在本轮一小时有效期内且通过启动检查，才可追加 `--review-near --execute` 从挡板重新巡拍。开始续跑后该检查点失效。不要在滑块仍在导轨上时启动全新装配。若需更换标定应先复位并重新建模。

在 901 可用 `MUJOCO_GL=egl ~/twinsift_repair_20261103/venv/bin/python preview.py runs/实验目录` 导出独立场景。初态保存在 scene.xml 的 recorded_start 关键帧，预览目录只允许新建。

每轮 `runs/<时间>/` 独立保存 camera、scene.json、layout.json、deepseek.json、catalog.json、request.json、screen.json、stages.jsonl、trials、selected.json、mapping.json。仅到达对应阶段才生成文件。stages.jsonl 的 active 是正在检查的方案，remaining 是等待队列，repair 中包含修改、恢复位置和分数。branches 下独立记录并行队列。robot 下包含程序状态 run.json、commands.json、反馈、原始双目照片、progress.json 和轨迹。程序状态只表示命令流程，实物结果留给操作员。

公开仓库只含框架。901 已部署的 runtime 含旧工位代码、硬件驱动、仿真资产和 MLP。重新在原 901 环境克隆时可用 `python3 bundle.py` 从原目录构建 runtime。依赖系统 python3、原 twinsift_repair_20261103/venv、miniconda3/envs/ffs、Fast-FoundationStereo-master、calibration/code 以及驱动库。更换硬件、基准或相机需重新标定和验证。不要把 runtime、runs、密钥或实拍图片提交到公开仓库。
