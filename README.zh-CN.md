# OmniRep

**面向长序列多模态高效建模的统一离散表征架构**

[![verify-demos](https://github.com/chenkekun/OmniRep/actions/workflows/verify.yml/badge.svg)](https://github.com/chenkekun/OmniRep/actions/workflows/verify.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![deps](https://img.shields.io/badge/dependencies-NumPy%20only-green)
![license](https://img.shields.io/badge/license-Research-blue)
[![status](https://img.shields.io/badge/status-CI%20passing-2ea44f)](docs/status.md)

[English](README.md) | **简体中文**

OmniRep 把异构信号——文本、图像、视频、音频、传感器流与连续控制信号——映射进**同一个共享的离散 token 空间**，并对称地还原回来。目标是做具身智能体的基础模型：感知、推理与行动都在同一个端到端框架里完成，并且能在消费级硬件上训练。

> **状态。** 研究进行中。架构、数据管线、训练循环与评测框架已实现，核心数值性质已用纯 NumPy 验证可复现（见 [RESULTS.md](RESULTS.md)）。参考实现聚焦于让这一架构值得训练的关键性质，在大规模算力投入之前先完成验证。

---

## 亮点

- **一个 token 空间服务所有模态**——静态输入/输出（文本、图像、单帧）与动态的（状态流、动作序列、控制流）共享同一个离散表征，编码与解码对称。
- **亚二次方序列开销**——稀疏 MoE 专家与线性状态空间层交替堆叠，既提供模态专用容量，又给出 O(1) 循环状态。
- **原生长序列**——分块流式推理与整段推理数值等价；长视频逐帧处理，无需关键帧采样或有损压缩。
- **一体化认知**——世界模型头与动作头共享主干隐状态，预测与控制是同一个网络，而不是两个拼接的模块。
- **验证优先**——每一条公布的结论都由 `verify_all.py` 断言，并由 CI 在每次提交时复查。
- **笔记本即可运行**——五个自包含 demo，只依赖 NumPy，无需 GPU。

---

## 3 分钟复现

纯 CPU、完全自包含——无需 GPU、无需下载模型、无需数据集。本 README 中每一个后面跟着数字的结论，都由下面这些脚本产出。

```bash
git clone https://github.com/chenkekun/OmniRep.git
cd OmniRep
pip install -r requirements.txt          # numpy>=1.24，仅此一个依赖
python verify_all.py                     # 运行全部 5 个 demo，逐条校验所有结论
```

`verify_all.py` 会逐个执行 demo、解析输出，把数字与 [RESULTS.md](RESULTS.md) 中公布的值断言比对，任何不符即非零退出。预期结尾：

```
[1/5] streaming equivalence .......... PASS  (max|d|=0.00e+00 at chunk=1,4,16,64)
[2/5] sparse routing ................. PASS  (mean active = 2.000/16)
[3/5] state decay half-life .......... PASS  (closed form ln2/(a*dt) matches to ±1 step)
[4/5] unified token space ............ PASS  (4 modalities, one codebook)
[5/5] end-to-end round trip .......... PASS  (deterministic decode, MAE <= step/2)
5/5 passed
```

也可单独跑任一 demo 查看完整测量表，例如 `python demo_state_decay.py`。

---

## 为什么还需要另一个架构

主流多模态模型以离散文本 token 为中心，为每个模态外挂一个独立编码器，再把特征拼接进注意力主干。这带来三个结构性限制：

1. **表征割裂**——感知与行动没有共同的表征基础。
2. **长序列二次方开销**——注意力对序列长度是 O(n²)；长视频与连续流原生处理代价高昂。
3. **认知外挂**——世界模型预测与视觉-语言-动作策略仍是外部模块，而不是同一个系统。

OmniRep 用一套设计同时回应这三点：共享 token 接口、线性复杂度的稀疏主干、一体化的预测头。

---

## 核心思想

| 想法 | 换来什么 |
|---|---|
| **统一双向 token 接口**——静态输入/输出（文本、图像、单帧）与动态的（状态流、动作序列、控制流）共享一个离散空间，编码与解码对称 | 所有模态共用一个词表、一种存储格式、一种传输格式 |
| **稀疏 MoE + 线性状态空间主干**——稀疏专家提供模态专用容量（每 token 激活 16 个中的 2 个）；线性 SSM 层给出 O(1) 循环状态；两者交替堆叠，在容量与开销之间权衡 | 亚二次方的序列开销，达到稠密模型的容量 |
| **原生长序列**——分块流式推理与整段推理数值等价 | 长视频逐帧处理，无需关键帧采样，无需有损压缩 |
| **高保真视觉对齐**——深层视觉编码器直接产出对齐到主干宽度的特征 | 视觉与语言之间没有降维瓶颈 |
| **一体化认知头**——世界模型头（下一状态 / 奖励 / 终止）与动作头共享主干隐状态 | 预测与控制是同一个网络，而不是粘在一起的两个 |
| **技能块组织**——模型是共享主干上若干可独立训练的技能块 | 每块可以单独成长、分裂、改进，无需重训整个模型 |
| **分层记忆**——循环状态与 KV cache 负责短期，检索记忆负责长期 | 有界的工作记忆，不设上限的回忆 |

---

## 已验证的性质

五个脚本，一个共同前提：*让这个架构值得训练的每一项性质，都应该在花掉一个月 GPU 之前就能在笔记本上验证。*

| # | 性质 | 脚本 | 主要结果 |
|---|---|---|---|
| 1 | 分块流式 ≡ 整段推理 | `demo_streaming_equivalence.py` | 在 chunk = 1, 4, 16, 64（T=256, d=32）下最大绝对误差 `0.00e+00` |
| 2 | 真正的逐 token 稀疏路由 | `demo_sparse_routing.py` | 平均激活专家 `2.000 / 16`，min = max = 2，4 个模态一致 |
| 3 | 记忆半衰期由单个参数控制 | `demo_state_decay.py` | 实测与闭式解 `ln2/(a·dt)` 在三个数量级内误差 ≤1 步 |
| 4 | 一个码本服务全部四个模态 | `demo_unified_token_space.py` | 往返重构 MAE：image `0.0000`、audio `0.0000`、text `0.1326`、control `0.1940` |
| 5 | 混合批端到端往返是确定性的 | `demo_end_to_end.py` | token 空间 MAE `0.2537`，理论界 `0.25`；存储的码逐位复现解码结果 |

完整表格、参数与解读见 **[RESULTS.md](RESULTS.md)**。

---

## 仓库结构

```
OmniRep/
├── README.md                      本文档（英文）
├── README.zh-CN.md                中文文档
├── RESULTS.md                     每一个数字，以及产出它的脚本与参数
├── verify_all.py                  运行全部 demo，断言公布的数字，CI 入口
├── requirements.txt               NumPy
├── .github/workflows/verify.yml   CI：每次提交重跑全部结论
├── LICENSE                        Research License
├── demo_streaming_equivalence.py  分块流式 vs 整段推理
├── demo_sparse_routing.py         模态门控的稀疏专家路由
├── demo_state_decay.py            线性 SSM 衰减与记忆半衰期
├── demo_unified_token_space.py    四个模态共享一个离散码本
└── demo_end_to_end.py             混合模态批 → 编码 → 解码，确定性
```

---

## 验证方法

每一条公布的结论都由脚本产出并由 CI 断言：

- 验证套件检验**实现与数值性质**：流式公式与整段推理一致、路由确实稀疏、记忆时域符合闭式解、一个码本能往返四个模态、整条管线是确定性的。
- 每项测量都能从干净检出用一条命令复现，期望值与 [RESULTS.md](RESULTS.md) 对照校验。
- 当某个数字是理论上界（例如往返误差受量化步长的一半约束）时，RESULTS.md 会在该数字处说明。

这为模型向大规模训练与下游评测扩展提供了可靠、可复现的基线。

---

## 路线图

- [x] 统一 token 接口与对称编解码
- [x] 稀疏 MoE + 线性 SSM 主干，逐 token 模态门控
- [x] 分块流式等价性
- [x] 共享隐状态上的世界模型头与动作头
- [x] 分层记忆（循环 + 检索）
- [x] 可复现的数值验证，由 CI 强制执行
- [ ] 小规模多模态语料上的单卡训练
- [ ] 规模研究：专家数 vs 激活参数 vs loss
- [ ] 流式长视频评测，对比帧采样基线

---

## 引用

```bibtex
@software{chen2026omnirep,
  author  = {Chen, Kekun},
  title   = {OmniRep: A Unified Discrete Representation Architecture for Efficient, Long-Sequence Multimodal Modeling},
  year    = {2026},
  version = {0.4.0},
  url     = {https://github.com/chenkekun/OmniRep}
}
```

---

## 许可证

采用 Chen Kekun 研究许可——可自由用于研究、评估与学习；商业使用与再分发需获得许可。详见 [LICENSE](LICENSE)。
