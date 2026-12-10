# Revo3 Studio v0.3 审校与改动方案（基于 Host AGY 静态审查 + 12/10 实机排障复核）

- **日期**：2026-12-10
- **目标仓库**：`/home/bingchenzhou/Coding/Revo-Studio`（独立开源仓，不修改 `RevoLab` 源码）
- **状态**：待用户确认（确认前不改动任何业务源码，不重启在运 `v0.2.0` 服务）

---

## 一、对 Host AGY 审查意见的客观甄别

经逐行核验 `Revo-Studio` 源码、`deploy/revo3` 契约与 `12/04`、`12/10` 实机 JSONL，Host AGY 指出的 **全部 P0/P1 代码缺陷均属实**，但有 **2 处关键修正 / 边界约束**：

1. **修正 `M16 +10.0°` 零偏口径（不可硬编码）**：Host AGY 依据 `revo3_right_yjl_low_torque_v1.yaml` 提到 M16 零偏 `+10.0°`，但 12/10 单变量真机消融已证实该偏移导致 7–14 s 速掉；`revo3_right_yjl.yaml` 零偏为全 0。**改动原则**：接入可选 Profile YAML 加载器，默认仅保留 `sim2real_joint_scale`（4 个非拇指 MPR 取 `-1`）与全 0 零偏，绝不硬编码试验性偏移。
2. **安全边界守卫（拒绝将电机驱动 / 机械臂控制塞入 Web UI）**：Host AGY 建议在工作台增加“预抓验证、策略启停/急停、UR5e 对齐控制”。为守住 `Revo-Studio` 独立轻量、只读诊断定位与真机安全权责边界，**只接入只读硬件体检与离线关节标定拟合**，不向 Studio 引入任何运动控制/力矩下发接口（策略执行与 UR5e 仍由 `deploy/revo3` 终端脚本独占）。

---

## 二、分阶段实施清单（按投入产出比排序）

### Phase A（P0：堵住真机契约与标定闭环的 3 处硬缺陷）

1. **硬件接入层对齐 `Revo3Profile` 与 `bc_revo3_sdk` 契约**（`live_source.py`, `server.py`, `index.html`, `app.js`）
   - 支持选择/加载 `revo3_right*.yaml` Profile（默认四指 MPR `scale=-1`、零偏 `0`，默认后端 `revo3` / `slave_id=127` / `baudrate=5000000`）；前端补齐 `baudrate` 与 Profile 下拉框。
   - `bc_revo3_sdk` 连接时只读校验 `TouchVendor.Pressure` 与 `TouchModuleValueType.Force`（不满足给出明确告警，不静默写寄存器）。
   - 用独立轻量的滑窗线性回归速度估计器（`CausalPositionVelocityEstimator` 同算法，无 `deploy/revo3` 硬依赖）替代已损坏的 SDK 原始速度寄存器；在表格与录制 JSONL 中补齐 `temp_c`。
2. **修复标定状态通道污染并落地持久化**（`live_source.py`, `server.py`, `tactile_calibration.py`, `app.js`）
   - `_recent_raw_115` 与 `baseline_mean_115` 严格保持**未置换的原始 SDK 通道顺序**，仅在扣零之后的显示/二值化输出层应用 `sensor_perm_by_finger`；彻底消除重排后扣零错位与二次重标“置换的置换”。
   - `switch_mode()` 清空 `_recent_raw_115` 并将旧基线标脏。
   - 将 `live_calib_sessions` 与 `calib_results` 原子持久化至 `<data_dir>/calibration_state.json`，启动与刷新自动恢复五指进度；导出 `sensor_map.yaml` 时若不足 5 指强制拦截提示（需显式确认导出部分映射且 `verified: false`）。
3. **修正电流参考滞回阈值标定并打通导出闭环**（`server.py`, `tactile_calibration.py`, `app.js`）
   - 优先从日志 `initialization[stage="touch_baseline"].details.raw_unloaded_policy_order` 读取真实 40 帧空载基线（无该字段的手动录制包才回退前 `1.0 s` 并明示来源）。
   - 改为**分指关联关节电流**（每指仅看本指 MCP/PIP/DIP/CM 电机电流，不再用 21 关节全局 max 互相污染）。
   - 支持直接下载对齐 `deploy/revo3/config/tactile_thresholds_template.yaml` 的 `tactile_thresholds.yaml`，并加“一键回填实时监控阈值”按钮。

### Phase B（P1：补齐闭环实机监控与排障证据链）

4. **新增 Live-Tail 实时跟踪运行中 JSONL 模式**（`live_source.py`, `server.py`, `index.html`, `app.js`）
   - 在“模拟演示 / 真机串口”旁新增 `Live Tail（跟踪运行中策略日志）` 模式：自动追踪目录最新 `.jsonl` 或指定路径增量行，彻底绕开 RS485 串口独占冲突，让闭环运行期可实时查看 `实测 q vs 策略目标 target`、跟踪偏差、电机电流与触觉状态。
5. **补齐回放解析、掌心/指腹遥测与 AI 故障切片**（`trial_loader.py`, `fault_slice.py`, `server.py`, `app.js`）
   - `_extract_sensor_channel_perm` 补支持 `initialization[stage="touch_baseline"].details.sdk_channel_ids_by_module`。
   - 解析并展示：`runtime_config.mit`（实际 `kp/kd` 与 profile 名称）、`all_touch_modules_sdk_order`（掌心 M0 + 五指指腹 M2/4/6/8/10 激活告警）、`motor_error_code` / `collision_active`、`diagnostics.anti_windup_clamped_joints`、`events` 时间轴标记。
   - AI 故障切片（`slice_data.npz` + `slice_summary.md`）追加配对仿真数组（`sim_q_rad`, `sim_touch_bits`, `sim_obj_speed_rad_s`, `sim_obj_tilt_deg`）与 `sim_parity_summary`（含 CoP 误差 mm 与每指 AFR gap）。
   - 波形第 1 轨增加 21 关节自由下拉切换；电流与触觉独立显示不再互相覆盖；右侧异常列表改为按类型分组/可展开（取消 `.slice(0, 6)` 截断）。
6. **只读硬件体检 & 修正 PhysX 桥接探测**（`live_source.py`, `revolab_replay_bridge.py`, `server.py`）
   - 硬件连接后提供只读“设备健康快照”弹窗（限位、温度、保护电流、故障码、触觉模组/模式状态）。
   - 支持 `REVOLAB_PYTHON` 环境变量并在 `check_revolab_runtime` 实测该解释器可导入 `torch` / `BrainCo_DexHand`；遇到非内置物体显式告警而非静默回退 `cylinder`。

### Phase C（P2：降低上手门槛与单人实操体验）

7. **标定页改造为 4 步向导（Wizard）与单人免手点捕获**（`index.html`, `app.js`, `styles.css`）
   - 移除 `boot()` 自动运行 `runCalibSim()` 覆写主视口；将“8mm 过扩散 vs PSF 合成敏感度试算”移入独立折叠区，并在有配对仿真时开放真实 `evaluate_binary_tactile_parity` 4 指验收按钮。
   - 切换 `#calib-finger` 同步重绘 CAD 点阵，实时高亮当前目标点、已采/未采状态与当前通道柱状读数。
   - 补齐**空格键捕获** + **自动稳态锁存模式**（超过阈值稳态保持 `0.3 s` 自动捕获并 WebAudio 蜂鸣提示、自动递增下一个 ID），解决单手按 2.57 mm 间距探针腾不出手点鼠标的问题。
8. **离线关节标定工具与基础体验补齐**（`server.py`, `index.html`, `app.js`, `styles.css`）
   - 增加轻量离线“关节零偏/速度源审计”卡片（上传空载扫频 JSONL → 复用 `calibrate_revo3_joints.py` 同款仿射拟合与速度 RMSE 报告 → 导出 Profile YAML）。
   - 补齐：`#btn-th-apply` 错误提示、顶栏真实采样率、拖放打开 `.jsonl`、停录后“打开刚录制日志”快捷按钮、顶部 `?` 内嵌中文速查抽屉、窄屏（`<=1366px`）可折叠左右侧栏。

---

## 三、验证与验收门禁

1. `pytest /home/bingchenzhou/Coding/Revo-Studio/tests/test_revo3_studio.py -v` 全绿（为 P0 通道防污染、状态持久化、分指电流阈值、Live-Tail、新日志字段解析新增专项单测）。
2. 使用真实 `12/04`（`1796390285112100904.jsonl`）与 `12/10`（`1796899628471157050.jsonl` 等）闭环日志验证：MIT `kp/kd`、掌心/指腹状态、`anti_windup`、真实空载阈值标定与配对仿真故障切片导出。
3. 单独在 `/home/bingchenzhou/Coding/Revo-Studio` 提交 `v0.3.0` 并推送至 `origin/main`；经确认后再重启本地 `127.0.0.1:8765` 服务。
