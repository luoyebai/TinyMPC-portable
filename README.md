# TinyMPC Portable

**简体中文** · [English](README.en.md) · [完整测试报告](PORTABLE.md) · [数学推导](benchmarks/portable/NOTES.md) · [17 组数据](benchmarks/portable/results/default_1e-3.csv)

这是基于 [TinyMPC 7adecb8](https://github.com/TinyMPC/TinyMPC/tree/7adecb8b184b71a1eb293c5ad1320249fa527782) 的独立优化版本。针对滚动时域模型预测控制（MPC），v2 复用相邻控制周期的矩阵分解和活跃约束，直接求出 ADMM 的候选固定点，再用原求解器的停止条件验算。现有的 `tiny_setup`、`tiny_set_x0`、`tiny_solve` 和解结构均可沿用。

**默认公差 `1e-3` 下，17 组测试的加速比中位数为 11.36×。** 只统计双方都成功的调用时，中位数为 **8.43×**。与上游相比，各组堆内存峰值增量的中位数为 **+11,324 B**。

| 统计口径 | 加速比中位数 | 达到 10× 的组数 |
|---|---:|---:|
| 全部调用，含达到迭代上限的调用 | **11.36×** | 9 / 17 |
| 同一批中双方均返回成功的调用 | **8.43×** | 8 / 17 |
| 双方都关闭向量化，计入全部调用 | **10.19×** | 9 / 17 |

使用 C++17 和仓库自带的 Eigen，维度 `nx`、`nu`、`N` 在运行时确定。沿用 `double`、原始残差和对偶残差公差，无需特定指令集或按模型生成代码。使用时请从源码编译，`binaries/` 中的上游预编译文件不含本次优化。

## 算法为什么能更快

在一次 MPC 求解里，标准 ADMM 需要多轮反向 Riccati 递推、前向动力学展开、投影和对偶更新。相邻控制周期常常只改变初值和参考轨迹。如果能预测哪些约束会生效，就可以先求解迭代收敛时满足的方程。

1. **消去一致性变量。** 固定 ρ 时，从上游实际使用的 Riccati 缓存出发，保留终端项和仿射项。反向消元得到各阶段的反馈增益与控制块的 Schur 补因子。模型和增广权重不变时复用这些结果，从新测量值前推无约束轨迹。对只有盒约束且参考窗口逐步平移的问题，还会尝试低秩前馈插值，并用完整参考轨迹验算。

2. **缩小约束系统。** 沿用或移位上一次的活跃集，加入违反量最大的约束，移除乘子符号错误的约束。令 `z₀` 为无约束轨迹，`J` 把线性代价的扰动映射到轨迹变化，`Ez = b` 表示当前假设生效的 `k` 条约束。求乘子时，只需解一个 `k × k` 线性系统。

   ```math
   z=z_0+JE^\top\lambda,\qquad (-EJE^\top)\lambda=Ez_0-b.
   ```

   响应列按需生成。增删一条约束时，用秩一更新维护小矩阵的逆，这一步约为 `O(k²)`。仅有输入约束激活时，先缓存控制响应，再通过动力学恢复状态。

3. **验算候选解。** 纯盒约束未激活且数值条件允许时，反解前一轮的松弛量，直接检查原单位下的残差。其他情况显式执行一次递推、投影和对偶更新，检查实际约束及原停止条件。若数值检查失败或活跃集超出预算，则回到上游 ADMM。直接路径的 `iter = 1` 表示一次固定点验算，消元、工作集调整和回退耗时都计入基准。

4. **单独处理自适应 ρ。** 保留上游迭代与 ρ 更新时序，逐阶段累积归一化残差，省去跨整个时域的稠密矩阵。这个分支的主要收益是降低内存。

实现入口见 [`portable_solver.hpp`](src/tinympc/portable_solver.hpp) 和 [`admm.cpp`](src/tinympc/admm.cpp)。[推导笔记](benchmarks/portable/NOTES.md)列出了消元公式、验算条件、复杂度及回退策略。

## 性能与适用范围

以四旋翼悬停 `hover` 为例，12 个状态、4 个输入、预测时域 10、迭代上限 100。平均每次调用耗时从 **19.403 µs 降至 1.705 µs**。v2 首次调用耗时 35.2 µs，后续 99 次平均 1.376 µs，体现了重复求解带来的收益。

![17 组测试按全部调用加速比排序，蓝色为相对上游的加速比，绿色为 v2 求解期间的堆内存峰值，单位 KiB](docs/portable-benchmarks.svg)

图中虚线标出 10×。`hover` 按 100 轮与 1,000 轮两种预算分别统计，合计 16 个场景、17 组配置。[逐组时间与成功数](PORTABLE.md) · [原始汇总表](benchmarks/portable/results/summary.csv) · [关闭向量化](benchmarks/portable/results/scalar.csv) · [MSVC](benchmarks/portable/results/msvc.csv)

- **为什么有两种加速比？** 两组 `hover` 的上游求解分别有 6 次、4 次耗尽迭代预算，v2 均成功。上限 1,000 轮时，计入全部调用为 46.62×，只看双方成功为 10.81×。`affine20` 的 40 次调用双方都成功，两种口径均为 14.90×。
- **哪些场景收益有限？** 接近稳态时上游本就只需少量迭代，`steady` 为 2.27×。带二阶锥约束的 `rocket_soc` 为 1.11×，P99 从 505.5 µs 增至 534.5 µs。部署前应在目标硬件上检查首次调用、尾延迟和回退频率。
- **怎样计时？** Windows x64、Ryzen 5 9600X、clang-cl 20.1.8、Release。同一可执行文件回放相同测量、参考和约束，各自延续热启动。计时覆盖 `tiny_solve` 内的分配、首次分解、验算和回退，排除 `tiny_setup`、仿真和日志。预热 2 批后交替顺序测 15 批，两侧各取批均耗时的中位数，再用上游除以 v2。每组取 3 个进程的比值中位数，最后对 17 组等权取中位数。尚无 ARM 或 MCU 实测数据。

### 精度与可行性

1,914 次调用中，上游成功 1,853 次，v2 成功 1,863 次。上游成功的调用在 v2 中也全部成功，v2 的 51 次失败均来自 `rocket_soc`。对直接验算通过的 1,802 次调用，我们用公差 `1e-10` 的上游求解器逐一复核，完整轨迹上状态和输入的最大绝对差分别小于 `6.81e-9` 和 `7.50e-9`。

**相同停止公差仍可能产生不同的控制量。** 双方默认公差下，首个控制量的最大绝对差为 `0.128261`。上游停止条件只检查盒松弛量，返回成功后仍需检查其他约束。逐条检查发现，违反量超过 `1e-3` 的成功调用从 89 次降到 24 次，其中 22 次初始测量已越界，2 次涉及锥约束。详见[精度分析](PORTABLE.md#精度和状态)和 [2,000 个随机模型的差分检查](benchmarks/portable/results/checks_release.txt)。

## 内存开销

用[独立分配探针](benchmarks/portable/memory.cpp)记录每组回放期间尚未释放的堆内存请求峰值，包括先前调用留下的缓存。表中内存单位均为字节。v1 是本项目上一版优化，速度基线始终为上游 TinyMPC。

| 场景 | 上游 | v1 | v2 | v2 相对 v1 |
|---|---:|---:|---:|---:|
| 17 组峰值的中位数 | 1,312 | 23,976 | **12,444** | −48.1% |
| `hover`，上限 100 轮 | 1,312 | 83,376 | **32,096** | −61.5% |
| `affine20`，v2 峰值最高 | 8,040 | 152,336 | **63,688** | −58.2% |
| `adaptive` | 151,264 | 944 | **944** | 持平 |

- **缓存成本。** 先对每组计算 `v2 峰值 − 上游峰值` 再取中位数，得到 **+11,324 B**。直接将表中两列的中位数相减会得到不同结果。返回后仍保留的堆内存按组取最大值，其中位数为 11,880 B。
- **节省方式。** 控制因子和活跃集逆矩阵只存一个三角区，复用分解工作区，按需扩展响应列。`hover` 的 100 次调用中，堆分配从 v1 的 2,093 次降至 45 次，全部发生在首次求解。
- **部署预算。** x64 下每线程还需另计 1,080 B 的预测器对象。探针不含 `tiny_setup` 预分配、栈和分配器开销。程序仍会动态分配。要估算 MCU 总 RAM 还需测量这些部分。默认最多 32 条活跃约束。将上限降到 4 并启用单线程共享缓存后，回退增多，实测中位数降到 2.25×。

[v2 分配记录](benchmarks/portable/results/memory.csv) · [v1 同探针回测](benchmarks/portable/results/memory_v1.csv) · [受限配置](benchmarks/portable/results/limited.csv) · [全部 CMake 选项](PORTABLE.md#使用与复现)

## 编译与复现

以下可执行文件路径适用于 Ninja 等单配置生成器。Windows 下加 `.exe`，Visual Studio 等多配置生成器还需进入对应的 `Release` 子目录。

```sh
git clone https://github.com/luoyebai/TinyMPC-portable.git
cd TinyMPC-portable
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release --output-on-failure
./build/examples/quadrotor_hovering
```

<details>
<summary>构建和运行代码生成示例</summary>

```sh
cmake --build build --config Release --target generated_cartpole generated_random
./build/examples/generated_cartpole
./build/examples/generated_random
```

生成器将模型数据和示例写入 `build/tinympc_generated_code_*_example/`，并使用父工程的库和头文件。

</details>

<details>
<summary>运行随机差分检查、内存探针和一轮 A/B 回放</summary>

```sh
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release -DTINYMPC_BUILD_PORTABLE_BENCH=ON -DTINYMPC_MEMORY_PROBE=ON
cmake --build build-bench --config Release --parallel 4
./build-bench/benchmarks/portable/portable_checks 2000
./build-bench/benchmarks/portable/portable_memory
./build-bench/benchmarks/portable/portable_bench 15 ref
```

`portable_bench 15 ref` 运行一个进程，执行 15 批计时和独立的高精度比对。要从仓库随附数据重新生成汇总表，可运行 `python benchmarks/portable/report.py`。

</details>

<details>
<summary>Windows 下复现三轮主测与关闭向量化的对照</summary>

安装 Visual Studio x64 C++ 工具、Clang、CMake 和 Ninja 后，在 PowerShell 中运行以下命令。安装 Python 3 后脚本会自动生成汇总表。

```powershell
.\benchmarks\portable\replay.ps1
.\benchmarks\portable\replay.ps1 -Scalar
```

</details>

## 上游与引用

感谢 [TinyMPC](https://github.com/TinyMPC/TinyMPC) 开发者。请参阅[原项目文档](https://tinympc.org/)、[论文与资助声明](README.en.md#upstream-and-citations)和 [MIT 许可证](LICENSE)。本优化版本的问题请提交到[本仓库 Issues](https://github.com/luoyebai/TinyMPC-portable/issues)。
