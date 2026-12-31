# TinyMPC Portable

[简体中文](README.md) · **English** · [Full report (Chinese)](PORTABLE.md) · [Derivation (Chinese)](benchmarks/portable/NOTES.md) · [17-case dataset](benchmarks/portable/results/default_1e-3.csv)

This independent variant of [TinyMPC 7adecb8](https://github.com/TinyMPC/TinyMPC/tree/7adecb8b184b71a1eb293c5ad1320249fa527782) accelerates repeated model predictive control (MPC) solves. It reuses matrix factors and active constraints across control cycles, solves for a candidate ADMM fixed point and verifies it against the original stopping criteria. Applications can keep using `tiny_setup`, `tiny_set_x0`, `tiny_solve` and the existing solution layout.

**At the default `1e-3` tolerance, the median speedup across 17 configurations was 11.36×.** Restricting timing to calls where both solvers reported success gives **8.43×**. The median per-case increase in peak heap use over upstream was **+11,324 B**.

| Timing sample | Median speedup | Cases reaching 10× |
|---|---:|---:|
| All calls, including iteration limits | **11.36×** | 9 / 17 |
| Calls where both solvers succeeded in the same replay | **8.43×** | 8 / 17 |
| All calls with vectorization disabled on both sides | **10.19×** | 9 / 17 |

The implementation uses C++17 and the bundled Eigen headers. It keeps `double` precision and the original primal and dual tolerances. Dimensions `nx`, `nu` and `N` are set at runtime. No special instruction set or model-specific code generation is required. Build from source to use v2. The prebuilt files under `binaries/` are from upstream.

## How the solver saves work

Each ADMM iteration normally runs a backward Riccati sweep, a forward rollout, projections and dual updates. In receding-horizon control, the model and most active constraints often survive the shift to the next cycle. This makes it possible to solve the equations at convergence directly.

1. **Eliminate consensus variables.** For fixed ρ, start from the actual upstream Riccati cache, retaining its terminal and affine terms. A backward elimination produces stage feedback gains and control Schur complement factors. Reuse them while the model and augmented weights stay unchanged, then roll out the unconstrained trajectory from the new measurement. For shifting references with box constraints alone, the solver can interpolate feedforward terms in a low-dimensional subspace. Verification reads the entire reference.

2. **Solve a smaller constraint system.** Reuse or shift the previous active set. Add the most violated row and remove rows with a multiplier of the wrong sign. Let `z₀` be the unconstrained trajectory, `J` the response to changes in linear costs, and `Ez = b` the `k` constraints assumed active. The multipliers solve a `k × k` linear system.

   ```math
   z=z_0+JE^\top\lambda,\qquad (-EJE^\top)\lambda=Ez_0-b.
   ```

   The solver forms response columns on demand. A rank-one update to the inverse costs about `O(k²)` per row added or removed. When only inputs are active, it can store just the control responses and recover states from the dynamics.

3. **Verify before accepting.** For an interior box solution under suitable numerical conditions, reconstruct the previous slack and check the residuals in the original units. Otherwise run a sweep, projection and dual update, checking actual constraints and the upstream stopping test. Failed checks or an exhausted active-set budget lead back to upstream ADMM. On the direct path, `iter = 1` counts one verification step. Timings include elimination, active-set updates and any fallback.

4. **Handle adaptive ρ separately.** Preserve the upstream iteration and penalty update schedule. Accumulating normalized residuals stage by stage eliminates dense horizon-wide matrices. Memory is the main saving here.

See [`portable_solver.hpp`](src/tinympc/portable_solver.hpp), [`admm.cpp`](src/tinympc/admm.cpp) and the [equations and complexity analysis](benchmarks/portable/NOTES.md).

## Performance and limits

In the quadrotor `hover` case with 12 states, 4 inputs, horizon 10 and a 100-iteration limit, mean time per solve fell from **19.403 µs to 1.705 µs**. The first v2 call took 35.2 µs. The next 99 averaged 1.376 µs.

![All 17 configurations ranked by speedup across all calls. Blue shows speedup against upstream. Teal shows v2 peak requested heap in KiB.](docs/portable-benchmarks.svg)

The dashed line marks 10×. The 16 scenarios yield 17 configurations because `hover` was tested with both 100 and 1,000 iterations. [Per-case timings and success counts](benchmarks/portable/results/default_1e-3.csv) · [Latency and accuracy](benchmarks/portable/results/summary.csv) · [Vectorization disabled](benchmarks/portable/results/scalar.csv) · [MSVC](benchmarks/portable/results/msvc.csv)

- **Why two speedups?** Upstream hit the iteration limit on six and four calls in the two `hover` configurations. v2 solved all ten. At the 1,000-iteration limit, including every call gives 46.62×, while joint successes give 10.81×. Both solvers succeeded on all 40 `affine20` calls, yielding 14.90× in both comparisons.
- **Where is the gain smaller?** Upstream already takes few iterations near steady state, giving 2.27× for `steady`. The second-order cone case `rocket_soc` reached 1.11×, with P99 increasing from 505.5 µs to 534.5 µs. Check first-call cost, tail latency and fallback frequency on the target hardware.
- **What was measured?** Windows x64, Ryzen 5 9600X, clang-cl 20.1.8, Release. Both paths in one binary replayed identical measurements, references and constraints, keeping independent warm starts. Timing covered `tiny_solve` including allocation, first factorization, verification and fallback. It excluded `tiny_setup`, simulation and logging. After two warm-up batches, 15 timed batches alternated run order. Each process divided the upstream median batch mean by the v2 median batch mean. Each case took the median ratio from three processes. The overall median gives all 17 cases equal weight. ARM and MCU timings remain unmeasured.

### Accuracy and feasibility

Upstream reported success on 1,853 of 1,914 calls. v2 retained all of those successes and solved 10 more, for 1,863 total. All 51 remaining failures came from `rocket_soc`. For the 1,802 directly accepted solutions, independent upstream solves at `1e-10` tolerance gave maximum absolute differences below `6.81e-9` for states and `7.50e-9` for inputs across the full horizon.

**The same stopping tolerances can still produce different control inputs.** At default settings, the largest difference in the first control input was `0.128261`. The upstream stopping test only checks box slacks. Independent checks found 89 upstream successes and 24 v2 successes with a constraint violation above `1e-3`. Of the latter, 22 already had an out-of-bounds initial measurement and two involved cone constraints. See the [accuracy report](PORTABLE.md#精度和状态) and [differential checks on 2,000 random models](benchmarks/portable/results/checks_release.txt).

## Memory costs

A [separate allocation probe](benchmarks/portable/memory.cpp) tracked peak live heap bytes requested during each replay, including caches retained across solves. v1 is the previous optimization. All speedups use upstream TinyMPC as their baseline.

| Case | Upstream (B) | v1 (B) | v2 (B) | v2 vs. v1 |
|---|---:|---:|---:|---:|
| Median of 17 peaks | 1,312 | 23,976 | **12,444** | −48.1% |
| `hover`, 100 iterations | 1,312 | 83,376 | **32,096** | −61.5% |
| `affine20`, largest v2 peak | 8,040 | 152,336 | **63,688** | −58.2% |
| `adaptive` | 151,264 | 944 | **944** | Unchanged |

- **Cost of caching.** Compute `v2 peak − upstream peak` separately for each case, then take the median to get **+11,324 B**. Subtracting the two column medians gives a different quantity. The median of the per-case maximum retained heap after return was 11,880 B.
- **How v2 uses less memory than v1.** Pack one triangle of the control factors and active-set inverse, reuse factorization buffers and expand response columns only when needed. Across 100 `hover` calls, allocation count fell from 2,093 to 45, all on the first solve.
- **Sizing a deployment.** Add 1,080 B per thread for the predictor object on this x64 build. The probe excludes `tiny_setup` storage, stack and allocator overhead. Dynamic allocations remain possible. Include these costs when sizing MCU RAM. The default active-set limit is 32 rows. Reducing it to 4 with a single shared cache increased fallback frequency and brought the measured median speedup down to 2.25×.

[v2 allocations](benchmarks/portable/results/memory.csv) · [v1 with the same probe](benchmarks/portable/results/memory_v1.csv) · [Restricted configuration](benchmarks/portable/results/limited.csv) · [CMake options](CMakeLists.txt)

## Build and reproduce

Executable paths below assume a single-configuration generator such as Ninja. On Windows, add `.exe`. Multi-configuration generators such as Visual Studio also place executables under the corresponding `Release` subdirectory.

```sh
git clone https://github.com/luoyebai/TinyMPC-portable.git
cd TinyMPC-portable
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release --output-on-failure
./build/examples/quadrotor_hovering
```

<details>
<summary>Build and run the generated examples</summary>

```sh
cmake --build build --config Release --target generated_cartpole generated_random
./build/examples/generated_cartpole
./build/examples/generated_random
```

The generator writes model data and examples to `build/tinympc_generated_code_*_example/`. The parent project supplies the library and headers.

</details>

<details>
<summary>Run differential checks, the memory probe and one A/B process</summary>

```sh
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release -DTINYMPC_BUILD_PORTABLE_BENCH=ON -DTINYMPC_MEMORY_PROBE=ON
cmake --build build-bench --config Release --parallel 4
./build-bench/benchmarks/portable/portable_checks 2000
./build-bench/benchmarks/portable/portable_memory
./build-bench/benchmarks/portable/portable_bench 15 ref
```

`portable_bench 15 ref` measures 15 batches and runs independent high-precision checks. To rebuild summary tables from the included data, run `python benchmarks/portable/report.py`.

</details>

<details>
<summary>Reproduce the three-process Windows runs with and without vectorization</summary>

Install Visual Studio x64 C++ tools, Clang, CMake and Ninja. Run the following in PowerShell. The script writes summaries automatically when Python 3 is available.

```powershell
.\benchmarks\portable\replay.ps1
.\benchmarks\portable\replay.ps1 -Scalar
```

</details>

## Upstream and citations

Thanks to the [TinyMPC project](https://github.com/TinyMPC/TinyMPC) and its contributors. Please use [this repository's issue tracker](https://github.com/luoyebai/TinyMPC-portable/issues) for the portable changes. The source is distributed under the [MIT license](LICENSE).

- [Upstream documentation](https://tinympc.org/) and [discussions](https://github.com/orgs/TinyMPC/discussions)
- Upstream interfaces for [Python](https://github.com/TinyMPC/tinympc-python), [Julia](https://github.com/TinyMPC/tinympc-julia) and [MATLAB](https://github.com/TinyMPC/tinympc-matlab)
- [Upstream MCU benchmarks](https://github.com/RoboticExplorationLab/mcu-solver-benchmarks), [Crazyflie controller](https://github.com/TinyMPC/tinympc-crazyflie) and [ICRA 2024 firmware](https://github.com/RoboticExplorationLab/tinympc-crazyflie-firmware)
- [TinyMPC-AL](https://github.com/RoboticExplorationLab/TinyMPC-AL) for nonlinear dynamics

<details>
<summary>BibTeX for the original TinyMPC papers</summary>

```bibtex
@inproceedings{tinympc,
      title={TinyMPC: Model-Predictive Control on Resource-Constrained Microcontrollers},
      author={Khai Nguyen and Sam Schoedel and Anoushka Alavilli and Brian Plancher and Zachary Manchester},
      booktitle={IEEE International Conference on Robotics and Automation (ICRA)},
      year={2024},
}

@inproceedings{tinympc-adaptive,
      title={Robust and Efficient Embedded Convex Optimization through First-Order Adaptive Caching},
      author={Ishaan Mahajan and Brian Plancher},
      booktitle={IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
      year={2025},
}

@inproceedings{conic-tinympc,
      title={Code Generation and Conic Constraints for Model-Predictive Control on Microcontrollers with Conic-TinyMPC},
      author={Ishaan Mahajan and Khai Nguyen and Sam Schoedel and Elakhya Nedumaran and Moises Mata and Brian Plancher and Zachary Manchester},
      booktitle={IEEE International Conference on Robotics and Automation (ICRA)},
      year={2026},
}

@inproceedings{tinysdp,
      title={{TinySDP}: Real Time Semidefinite Optimization for Certifiable and Agile Edge Robotics},
      author={Ishaan Mahajan and Jon Arrizabalaga and Andrea Grillo and Fausto Vega and James Anderson and Zachary Manchester and Brian Plancher},
      booktitle={Robotics: Science and Systems (RSS)},
      year={2026},
}
```

</details>

### Upstream funding acknowledgement

> This material is based upon work supported by the National Science Foundation (under Award [2411369](https://www.nsf.gov/awardsearch/show-award/?AWD_ID=2411369)). Any opinions, findings, conclusions, or recommendations expressed in this material are those of the authors and do not necessarily reflect those of the funding organizations.
