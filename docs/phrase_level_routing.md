# Phrase-Level Routing（短语级路由）简单说明

本文用通俗易懂的方式解释你项目中的 Phrase-Level Routing：当文本很长、包含组合表达或多实体时，如何自动“挑出最相关的少数短语”，既稳又省算力。

## 1. 我们要解决什么问题？
- 直接用全部 token 做跨模态注意力，容易：
  - 把注意力分散到无关词上（噪声大，定位不稳）；
  - 成本高（注意力的 K/V 太长）。
- 我们希望：自动聚合成“短语单元”，再从中挑选少数最相关的短语参与注意力。

## 2. 基本思路
- 将文本 token 按固定大小分块（chunk），每个块平均池化得到“短语向量”；
- 用一个共享的轻量 MLP 评分，选出 top-k 个短语作为注意力的 Key/Value；
- 如果关闭短语路由，则回退为“按 token 路由”（同一个打分网络）。

## 3. 公式与直觉
- 记：原始 token 序列 T ∈ R^{N×C}；
- 固定块长 c（实现采用“自适应启发式”：N≥6 用 c=3，否则 c=2），把 T 按顺序分块并对每块做平均：
  - P_j = mean(T_{j*c : (j+1)*c})，得到短语集合 P ∈ R^{M×C}（M≈⌈N/c⌉）；
- 路由打分（共享两层 MLP）：s_j = MLP(P_j) → 标量；
- 选出得分最高的 top-k 个短语，组成 S ∈ R^{k×C}，作为注意力的 K/V 输入；
- 直觉：
  - 先“压缩”到短语级别，减少无关细节噪声；
  - 再“筛选”最相关的少数，聚焦跨模态对齐。

## 4. 和项目代码怎么对应？
- 文件：`projects/llava_sam2/models/cma.py` 内 `CrossModalAttention2D._select_text_tokens()`
  - 当 `use_phrase_routing=True` 且有 `token_gate` 时：
    - 根据 N 选择 `chunk = 3 if N>=6 else 2`；
    - 不足整块时，尾部用最后一个 token 复制 padding 后再分块；
    - 计算 `phrases = mean(chunk)`；用 `self.token_gate(phrases)` 打分并取 top-k；
    - 返回形状 (B, k, C) 的短语集合参与注意力；
  - 如果 `use_phrase_routing=False`：
    - 若有打分器，则对原始 token 打分 top-k；
    - 否则直接返回全部 token（或者均值 1 个 token，取决于 `use_multi_token`）。
- 这个 `token_gate` 在“短语路由”和“token 路由”之间共享，参数量小、实现简单稳定。

## 5. 文字版流程图
1) 文本编码 → 得到 token 序列 T；
2) 若启用短语路由：分块（c=3/2）→ 平均池化成短语 P；否则保持 token 级；
3) 用共享 MLP 打分 → 选 top-k（k 通常很小，如 2）；
4) 选中的短语/Token 组成 K/V，参与跨模态注意力；
5) 后续结合 Mask-Biased Attention 门控与 FiLM 完成融合。

## 6. 示例
- 示例A：长句 + 组合表达
  - 句子：“the small red mug on the left behind the laptop, not the glass cup”
  - 分块平均后，短语可能对应局部语义单元（small red mug / on the left / behind the laptop / not the glass cup）。
  - 打分选择前两个（例如 small red mug、on the left），注意力对定位更稳、成本更低。
- 示例B：多实体
  - 句子：“two people and a dog on the beach, select the dog”
  - 路由倾向选择（dog / on the beach / select），减少对“two people”的干扰。

## 7. 参数与调参建议
- `use_phrase_routing`: 是否启用短语路由（推荐开启）。
- `topk_tokens (k)`: 选几个短语（或 token）。常用 1~4，默认 2 较稳。
- `phrase_chunk_size`: 块长 c，默认 0 表示自动（N≥6→3，否则→2）。如果文本特别长且结构规整，可手动设 3 或 4。
- `use_multi_token`: 若关闭则会把文本均值成一个向量，等价“无路由”。要感受路由收益，应配合开启。

## 8. 优势与局限
- 优势：
  - 稳：聚合成短语后对“长文本/组合表达”更鲁棒。
  - 省：K/V 长度从 N 压到 k 或 k×c，注意力成本显著下降。
  - 简：共享 MLP，参数少、实现简单、易训练。
- 局限：
  - 固定分块是启发式，不能保证与语言学短语完美一致；
  - 极端长句或自由语序时，平均池化的短语表达能力有限。

## 9. FAQ
- Q：为什么不是学习式分块？
  - A：学习式分块需要额外标签或更复杂的训练策略，工程成本高、稳定性未必更好。固定分块 + 学习式打分在成本/稳定性上更均衡。
- Q：短语路由和 token 路由有什么区别？
  - A：短语路由先压缩、再选择；token 路由直接在 token 上选择。前者对长文本更稳，后者更细粒度。代码里两者共用一个打分器，方便切换比较。
- Q：k 设多大会更好？
  - A：通常 1~4。k 大会更全面但成本上升；k 小更聚焦但可能漏掉辅助手信息。经验上 2 是很好的平衡点。

## 10. 配置与代码位置速查
- 入口参数（在 `SAM2TrainRunner` 初始化里传入 CMA）：
  - `cma_use_phrase_routing`, `cma_phrase_chunk_size`, `cma_topk_tokens`, `cma_use_multi_token`；
- 路由实现：`projects/llava_sam2/models/cma.py` 的 `_select_text_tokens()`；
- 与 Mask 门控/FiLM 的结合：同文件的 `forward()`，在注意力与残差阶段一起使用。

---

如需，我可以再补一个小脚本：对同一条文本在“短语路由开/关、k=1/2/4”情况下可视化注意力热图的差异，方便直观体会。