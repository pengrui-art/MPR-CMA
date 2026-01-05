# Sa2VA-MaskCMA 阅读笔记（阶段 1 & 2）

> 目标：从配置入口出发，建立“配置 → 组件 → 前向路径”的心智模型；明确语言/视觉/grounding 三路如何组装，并定位跨模态注入（CMA）的插入点，为后续阶段（CMA细节、损失、数据管线等）做铺垫。

---

## 阶段 1：配置入口总览（`projects/llava_sam2/configs/sa2va_1b.py`）

本配置是训练/微调的单点入口，包含：模型装配、损失权重、优化与调度、数据集与采样、Hooks（包含 CMA/aux warmup）、分布式与 checkpoint 策略。

### 1.1 模型结构（model 字典）
- `type`: `VideoLLaVASAMModel_zero3`（或 `VideoLLaVASAMModel`）
- `mllm`: 大语言-视觉模型封装（本配置为 `InternVL_Slowfast`），通常冻结；LoRA 配置存在但训练期默认 `freeze_llm=True`。
- `tokenizer`: `AutoTokenizer`，`special_tokens = ["[SEG]", "<p>", "</p>", "<vp>", "</vp>"]`
- `grounding_encoder`: `SAM2TrainRunner`（核心：负责与 SAM2 对接，并在训练态注入语言特征）
  - 关键 CMA 配置：
    - `enable_cma=True`：启用跨模态注意力
    - `cma_num_heads=8`：注意力头数
    - `cma_use_multi_token=True`：使用多 token（避免强制均值）
    - `cma_topk_tokens=2`：按路由得分选前 K 文本 token
    - `cma_use_film=True`：并行 FiLM 通道调制
    - `cma_dropout=0.1` / `cma_film_dropout=0.1`
    - 多尺度：`cma_apply_on_highres=False`，`cma_highres_levels=(-1,)`（默认关闭）
- 主损失：
  - `loss_mask`: BCE with sigmoid（`loss_weight=2.0`）
  - `loss_dice`: Dice（`loss_weight=0.5`）
- 可选辅助损失（默认关闭）：
  - `loss_tmc_weight=0.0`：文本—掩码对比损失（TMC）
  - `loss_boundary_weight=0.0`：边界一致性损失
  - TMC 细节：`tmc_temperature=0.15`，`tmc_use_gt_mask=True`（早期更稳），`tmc_detach_visual=True`（稳定梯度），`tmc_use_pre_cma_feat=True`（在注入前的 backbone 低分辨率特征上做对齐）
  - `aux_loss_warmup_ratio=0.2`（若启用 `AuxLossWarmupHook`）

### 1.2 数据与采样（train_dataset, train_dataloader）
- `ConcatDataset` 汇合多源数据（RefCOCO/+/g 图像分割、视频 REVOS/MeViS/Ref-YTVOS、Chat/LLAVA/GCG 等）。
- `LengthGroupedSampler` 按样本长度组批，结合 `accumulative_counts` 控制有效 batch size。
- `video_lisa_collate_fn`：对变长视频/文本样本进行整理，提供 `frames_per_batch`、`masks` 等字段供 forward 使用。

### 1.3 优化与调度（optim_wrapper, param_scheduler）
- `AmpOptimWrapper` + bfloat16 混合精度；梯度裁剪 `max_norm=1`；梯度累积 `accumulative_counts=4`。
- 学习率策略：`LinearLR` warmup（`warmup_ratio=0.05`）→ `CosineAnnealingLR` 收敛。

### 1.4 Hooks 与运行时（custom_hooks, default_hooks, env_cfg）
- `CMAWarmupHook(warmup_ratio=0.1)`：训练早期线性提高 CMA 残差强度（γ scale）。
- 可选 `AuxLossWarmupHook`：辅助损失的 warmup（当前注释，按需开启）。
- `ResumeProgressHook`：恢复训练时打印 fast-forwarding 进度；`CheckpointHook`：按 `save_steps` 定期保存并保留最新。
- `env_cfg`: 分布式 backend=nccl；`mp_start_method=spawn`；关闭 OpenCV 线程。

### 1.5 关键信号流（从配置到前向）
- 配置 → `VideoLLaVASAMModel(_zero3)` → 构造 `mllm` & `SAM2TrainRunner`
- `forward(data)`：文本特征 → 投影 →（视频帧展开）→ 调用 `SAM2TrainRunner.inject_language_embd`（若 `enable_cma` 则在 backbone 特征上注入）→ SAM2 解码头 → 主/辅损失

---

## 阶段 2：模型构成映射

目标：明确“语言（LLM/Tokenizer）—视觉（Vision Encoder/Multi-image Preprocess）—Grounding（SAM2 + CMA）”的结构关系、forward 关键步骤、以及权重保存策略。

### 2.1 顶层模型：`VideoLLaVASAMModel`（`projects/llava_sam2/models/llava_sam2.py`）
- 组件：
  - `self.mllm`: `InternVL_Slowfast`（或其他架构）
  - `self.tokenizer`: `AutoTokenizer`，并注册 `special_tokens`（含 `[SEG]` 与短语标记 `<p> </p>` 等）
  - `self.grounding_encoder`: `SAM2TrainRunner`（训练态可插 CMA）
  - 文本投影层：`text_hidden_fcs: in_dim → out_dim(hidden_dim)` 与可选 `text_exist_fcs`
- forward 主流程（简化）：
  1) 通过 `mllm` 得到 `hidden_states` → 线性投影到 `out_dim`（与 SAM2 hidden_dim 对齐）
  2) 解析 `[SEG]` 位置的 token 嵌入，按 batch 与帧展开成 `pred_embeddings_list_video`（每帧每对象一条）
  3) 组装 `language_embeddings = concat(pred_embeddings_list_video)[:, None]`
  4) `SAM2TrainRunner.get_sam2_embeddings` 提取当前批次图像的 backbone 特征与位置编码
  5) 关键注入：`SAM2TrainRunner.inject_language_embd(sam_states, language_embeddings, ...)`
     - 若 `loss_tmc_weight > 0` 则同时返回 `lowres_feat` 用于 TMC
  6) 计算主损失（`loss_mask`/`loss_dice`），若启用则计算辅助 `loss_tmc`/`loss_boundary`
- 权重保存（`state_dict()`）：
  - 过滤保存 LLM 或视觉部件的 LoRA/非冻结参数
  - 重要：将 `grounding_encoder.cma.*` 一并纳入 checkpoint（便于单独调参/复现）

### 2.2 Grounding 编码器：`SAM2TrainRunner`（`projects/llava_sam2/models/sam2_train.py`）
- 初始化：
  - 通过 Hydra `compose` 加载 SAM2 配置与权重（`BASE_DIR`），可按需过滤高分辨率权重
  - 注册 `self.hidden_dim`、图像归一化均值方差
  - 若 `enable_cma`：实例化 `CrossModalAttention2D`（参数来自配置）
- 关键方法 `inject_language_embd(...)`：
  - 整理多尺度 backbone 特征（低分辨率与 high-res 列表）
  - 构造 `pix_feat_with_mem`（无记忆 embedding 加成或后续扩展）
  - 若启用 CMA：用语言特征对 `(B,C,H,W)` 做跨模态注意力注入；可选对若干 high-res 特征同样注入
  - 调用 SAM2 解码头：输出 `low_res_masks` / `high_res_masks` / 指针等
  - 训练态：若上层请求，回传 `pre_cma_feat` 或 `post_cma_feat`（由 `tmc_use_pre_cma_feat` 控制）供 TMC 使用
- Warmup 接口：
  - `set_cma_warmup_scale(scale)`：被 `CMAWarmupHook` 调用，动态放大/缩小 CMA 残差强度（γ）

### 2.3 跨模态注意（CMA）：`CrossModalAttention2D`（`projects/llava_sam2/models/cma.py`）
- 路由与投影：
  - 文本输入支持 `(B,C)` 或 `(B,N,C)`；若 `use_multi_token=True` 则按 `token_gate` 打分选 `topk_tokens`
  - 视觉特征 `(B,C,H,W)` → flatten+LN → 作为 Query；文本 tokens 作为 K/V
- 并行分支：
  - 注意力残差：`x += (γ_attn·warmup_scale)·proj(attn_out)`
  - 可选 FiLM：`[γ_c,β_c] = MLP(mean(text_tokens))`，`x += (γ_film·warmup_scale)·(LN(x)*γ_c + β_c)`
- 说明：目前还未加入“mask-biased attention”（基于 mask logits 的注意力偏置），后续会在此处对 attn logits 加偏置项。

---

## 结论与后续建议
- 从 `sa2va_1b.py` 出发已能完整追踪：配置 → 模型装配 → 语言/视觉对齐 → CMA 注入 → SAM2 解码 → 主/辅损失。
- 若接下来要实现 MPR-CMA 的两个核心增强：
  1) Mask-Biased Attention：在 `CrossModalAttention2D.forward` 中新增 `mask_logits` 输入并加入注意力偏置；在 `SAM2TrainRunner.inject_language_embd` 中准备并传入该 mask（训练初期可用 GT）。
  2) Phrase-Level Routing：在 `VideoLLaVASAMModel` 文本侧构建短语分组（基于 `<p>...</p>` 或 heuristic），将 phrase 向量送入 CMA 的 K/V，并改造 FiLM 汇聚方式。

> 下一篇（阶段 3/4）将记录：CMA 前向细节/ warmup 机制源码走查，以及 `llava_sam2.py` 的损失计算路径（TMC/Boundary）的所有边界条件与异常回退。
