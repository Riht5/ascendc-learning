# 静态 Tensor 编程

> cann-learning-hub 中只介绍了基于 TPipe 和 TQue 的编程范式，并没有介绍基于 SetFlag 和 WaitFlag 的静态 Tensor 编程范式。本章以 03.02 节介绍的 AddCustom 算子为蓝本，使用静态 Tensor 编程范式，对其进行了重写与优化，以供参考学习。
>
> 文档：[Ascend C 算子开发 - 静态 Tensor 编程](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/opdevg/Ascendcopdevg/atlas_ascendc_10_00019.html)

### 版本说明

`src` 文件夹中有若干版本的 AddCustom 代码实现。它们 `op_host` 中的代码一致，但 `op_kernel` 的实现不同。

- `add_custom`：基于 TPipe 和 TQue 的编程范式，实现了双缓冲，作为实现参考。
- `add_custom_v1`：基于静态 Tensor 编程范式，实现了基础的单缓冲逻辑。
- `add_custom_v2`：基于静态 Tensor 编程范式，优化了 `v1` 的单缓冲逻辑，减少了循环中的分支判断。
- `add_custom_v3`：基于静态 Tensor 编程范式，实现了基础的双缓冲逻辑。
- `add_custom_v4`：基于静态 Tensor 编程范式，简化了 `v3` 的双缓冲逻辑，方便代码编写。
- `add_custom_v5`：基于静态 Tensor 编程范式，优化了 `v4` 的内存分配逻辑，避免 Bank Conflict。

**更细致的说明，详见代码注释。**

### 关键文件

`src/run.sh`：编译运行脚本

### 性能数据

| 版本 | `Task Duration(us)` | 相对 `add_custom` | 平均 `aiv_time(us)` | 平均 `aiv_total_cycles` |
| --- | ---: | ---: | ---: | ---: |
| `add_custom` | 6.020121 | 0.00% | 5.057348 | 8344.6 |
| `add_custom_v1` | 2.980060 | -50.50% | 2.018940 | 3331.2 |
| `add_custom_v2` | 2.740055 | -54.49% | 1.929545 | 3183.8 |
| `add_custom_v3` | 2.300046 | -61.79% | 1.434621 | 2367.1 |
| `add_custom_v4` | 2.460049 | -59.14% | 1.626970 | 2684.5 |
| `add_custom_v5` | 2.260045 | -62.46% | 1.427727 | 2355.8 |

从总耗时看，`v1` 相比双缓冲的基线已经减少一半以上，`v3` 通过双缓冲进一步减少了耗时，`v4` 的耗时稍有增加，`v5` 消除 Bank Conflict 后达到最优。

| 版本 | 平均 `aiv_vec_wait_ratio` | 平均 `aiv_mte2_wait_ratio` | 平均 `aiv_mte3_wait_ratio` | 平均 `aiv_vec_total_cflt_ratio` |
| --- | ---: | ---: | ---: | ---: |
| `add_custom` | 0.321064 | 0.005556 | 0.142311 | 0.001920 |
| `add_custom_v1` | 0.583860 | 0.440468 | 0.553682 | 0.004827 |
| `add_custom_v2` | 0.652061 | 0.585977 | 0.584985 | 0.005066 |
| `add_custom_v3` | 0.433907 | 0.201418 | 0.423666 | 0.006834 |
| `add_custom_v4` | 0.490060 | 0.578516 | 0.450848 | 0.006018 |
| `add_custom_v5` | 0.475990 | 0.576920 | 0.571800 | 0.000000 |

从瓶颈指标看，`v1` 和 `v2` 的等待占比较高，说明基础单缓冲仍然存在较明显的流水线等待；`v3` 通过双缓冲明显降低了 `MTE2` 等待；`v4` 的等待又抬升，因此总耗时回退；`v5` 的总冲突比率降为 0，说明它针对内存分配和 Bank Conflict 的优化是有效的。
