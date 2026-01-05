# Ablation Study Plan for sa2va_1b_phase3

基于 `sa2va_1b_phase3` 的优异结果，为了验证各个模块的有效性（Ablation Study），建议进行以下消融实验。每个实验旨在移除或修改一个特定组件，观察性能变化。

## 1. 核心模块消融 (Component-wise Ablation)

这一组实验旨在验证 Mask-Biased Attention, Phrase Routing, FiLM, TMC, Boundary Loss 等核心模块的独立贡献。

| 实验 ID | 实验名称 | 修改配置 (相对于 sa2va_1b_phase3) | 目的 |
| :--- | :--- | :--- | :--- |
| **Base** | **Baseline (Phase 3)** | (保持不变) | 作为比较基准 |
| **Exp-1** | **w/o Mask Bias** | `grounding_encoder.enable_mask_bias = False` | 验证掩码偏置（空间门控）的作用 |
| **Exp-2** | **w/o Phrase Routing** | `grounding_encoder.cma_use_phrase_routing = False` | 验证短语级路由相对于 Token 级路由/全量的优势 |
| **Exp-3** | **w/o FiLM** | `grounding_encoder.cma_use_film = False` | 验证并行 FiLM 分支（通道调制）的作用 |
| **Exp-4** | **w/o TMC Loss** | `model.loss_tmc_weight = 0.0` | 验证文本-掩码对比损失的作用 |
| **Exp-5** | **w/o Boundary Loss** | `model.loss_boundary_weight = 0.0` | 验证边界一致性损失的作用 |

## 2. 路由策略消融 (Routing Strategy Ablation)

深入探究路由机制的影响。

| 实验 ID | 实验名称 | 修改配置 | 目的 |
| :--- | :--- | :--- | :--- |
| **Exp-2a** | **Token Routing (No Phrase)** | `grounding_encoder.cma_use_phrase_routing = False`<br>`grounding_encoder.cma_topk_tokens = 2` | 对比“短语路由”与“Token 路由” |
| **Exp-2b** | **Global Avg (No Routing)** | `grounding_encoder.cma_use_phrase_routing = False`<br>`grounding_encoder.cma_topk_tokens = 0`<br>`grounding_encoder.cma_use_multi_token = False` | 对比“路由机制”与“全局平均池化” |

## 3. TMC 损失细节消融 (TMC Loss Details)

验证 TMC 损失的具体设计选择。

| 实验 ID | 实验名称 | 修改配置 | 目的 |
| :--- | :--- | :--- | :--- |
| **Exp-4a** | **TMC w/o Detach** | `model.tmc_detach_visual = False` | 验证是否应该阻断视觉梯度回传 |
| **Exp-4b** | **TMC Post-CMA Feat** | `model.tmc_use_pre_cma_feat = False` | 验证对比特征应取自 CMA 前还是后 |
| **Exp-4c** | **TMC w/ Pred Mask** | `model.tmc_use_gt_mask = False` | 验证使用 GT 掩码 vs 预测掩码的效果 |

## 4. 训练稳定性消融 (Training Stability / Warmup)

验证 Warmup 策略对训练稳定性和最终性能的影响。

| 实验 ID | 实验名称 | 修改配置 | 目的 |
| :--- | :--- | :--- | :--- |
| **Exp-6a** | **w/o CMA Warmup** | 移除 `custom_imports` 中的 `CMAWarmupHook`<br>或在 Hook 配置中禁用 | 验证 CMA 残差渐进注入的必要性 |
| **Exp-6b** | **w/o Aux Loss Warmup** | `model.aux_loss_warmup_ratio = 0.0` | 验证辅助损失（TMC/Boundary）渐进权重的必要性 |

## 5. 掩码偏置变体 (Mask Bias Variants)

验证掩码偏置的具体实现方式。

| 实验 ID | 实验名称 | 修改配置 | 目的 |
| :--- | :--- | :--- | :--- |
| **Exp-7a** | **Bias Mode (vs Gate)** | `grounding_encoder.mask_bias_mode = "bias"` | 对比“加性偏置”与“乘性门控” (需确保代码已实现 bias 模式) |
| **Exp-7b** | **Stronger/Weaker Bias** | `grounding_encoder.mask_bias_strength = 0.5` 或 `2.0` | 探究掩码偏置强度的敏感度 |

## 建议执行顺序

1.  **优先执行 Exp-1, Exp-2, Exp-3, Exp-4, Exp-5**。这 5 个实验构成了论文中最核心的 "Main Ablation Study" 表格，证明你提出的每个模块都是有效的。
2.  **其次执行 Exp-2b**。证明你的路由机制比简单的全局平均要好。
3.  **最后根据需要执行 Exp-4a/b/c 和 Exp-6a/b**。这些可以放在附录或作为详细分析，展示你对模型设计的深入理解。

## 快速生成配置脚本

你可以复制 `sa2va_1b_phase3.py` 为 `sa2va_1b_phase3_ablation_xxx.py`，然后修改对应行。
