  MPR -CMA: A Cross -Modal Adaptation Framework for Dense Grounded  
Understanding of Images and Videos  
AAAI  Press  (This is the Author Name style)  
Association  for the Advancement  of Artificial  Intelligence  (This is the Affiliation and Address style)  
proceedings -questions @aaai.org  (This is also the Affiliation and Address style)  
 
 
Abstract  (This Is the Abstract Head Style)  
Language -guided segmentation connects natural language in-
structions with pixel -level visual regions. Existing multi-
modal models often fuse text and vision through global cross -
attention, which diffuses language cues over irrelevant areas 
and fails to maint ain stability for long or compositional ex-
pressions.  We propose Mask -Biased Phrase -Routed Cross -
Modal Adaptation (MPR -CMA) , a lightweight module that 
explicitly injects linguistic information into visual features. 
MPR -CMA employs mask -biased spatial gating  to focus at-
tention on candidate regions and phrase -level routing  to ag-
gregate and select semantically coherent phrases. A parallel 
Residual FiLM  branch refines channel -wise modulation, 
while a Text–Mask Contrastive  objective and gradual 
warm -up schedule improve alignment and training stability.  
MPR -CMA is architecture -agnostic and can be seamlessly 
integrated into existing segmentation backbones. Experi-
ments on both image and video benchmarks show consistent 
gains in segmentation accuracy, boundary precision, and 
temporal coherence with minimal c omputational overhead.  

Note (scope of reported results). All core experiments adopt the multiplicative mask gate with predicted low-resolution mask priors (“mask_source=pred”). The additive attention-bias variant and ground-truth mask priors are implemented as extensions but not enabled in reported metrics. Multi-scale CMA is also treated as an optional extension and kept disabled for the main tables.  
Code  — https://aaai.org/example/code  
Datasets  — https://aaai.org/example/datasets  
Extended version  — https://aaai.org/example/extended -
version  
1. Introduction  
Language -guided segmentation seeks to align free -form nat-
ural language with fine -grained visual regions in images and 
videos. Although large multimodal models (LMMs) provide 
rich linguistic embeddings, injecting these signals into seg-
mentation backbones re mains non -trivial. In practice, two 
factors often degrade performance: (i) naï ve global cross -at-
tention diffuses language influence across background pix-
els, weakening focus on the target; (ii) token -wise alignment 
is brittle for long, compositional prompts and multi -entity 
expressions, introducing noisy supervision and unstable 
convergence. These issues are exacerbated by early 
over-conditioning when strong language residuals are ap-
plied from t he outset.  
We propose Mask -Biased Phrase -Routed Cross -Modal 
Adaptation (MPR -CMA) , a plug -and-play module that ex-
plicitly injects language into the pixel pathway between a vision encoder and a segmentation head. MPR -CMA com-
bines mask -biased spatial gating  with phrase -level rout-
ing to concentrate attention on plausible regions and the 
most relevant linguistic units; a parallel Residual FiLM  
path provides complementary channel -wise modulation. 
Training stability and alignment are further improved by a 
Text–Mask Contrastive (TMC)  objective and a gradual 
warm -up schedule that increases conditioning strength over 
time. The design is backbone - and text -encoder -agnostic 
(e.g., ViT/ResNet; LLaMA/Qwen/InternVL), and is in-
tended to better handle small objects, thin structures, and 
temporally consistent video segmentation.  
Contributions : 
• Mask -Biased Attention.  We reweight cross -modal atten-
tion with a spatial gate derived from current mask logits, 
suppressing global background noise and sharpening focus 
on relevant structures . 
• Phrase -Level Routing.  Tokens are aggregated into phrase 
units; a lightweight scorer selects a small subset for 
key/value construction, improving robustness to long, com-
positional prompts and multi -entity references while reduc-
ing computation . 
• Residual FiLM in Parallel.  A channel -wise affine modu-
lation branch runs alongside attention and is combined via 
gated residuals, complementing semantic guidance with lo-
cal detail control . 
• Text–Mask Contrastive Objective.  A symmetric In-
foNCE loss aligns masked pooled visual features with 
routed text embeddings, promoting spatially consistent lan-
guage –pixel correspondence . 
• Gradual Warm -Up for Stability.  The strength of 
cross -modal residuals increases smoothly during early train-
ing, mitigating over -conditioning and facilitating stable con-
vergence . 
MPR -CMA is simple to insert, computationally lightweight 
due to phrase routing (scaling with the number of routed 
phrases rather than the full token set), and compatible with 
standard inference interfaces. Empirical studies (Section 4) 
evaluate its effecti veness across image and video settings 
and analyze its behavior on small objects and boundary -sen-
sitive cases.  3. Method  
3.1 Unified Task and Overall Framework  
Inputs and goals.  Let 𝑥∈ℝ𝐻×𝑊×3denote an image, and let 
𝑢 denote a natural -language instruction. A text encoder 
maps 𝑢 to a sequence of token embeddings 𝑇tok∈ℝ𝑁×𝐷𝑡. A 
visual encoder produces feature maps 𝑉∈ℝ𝐶×𝐻′×𝑊′. Our 
objective is to predict a segmentation mask 𝑀 consistent 
with the textual instruction.  
Decoupled reasoning and pixel inference.  We follow the 
Sa2VA principle of decoupling  high-level language reason-
ing from low -level pixel inference. The large -language com-
ponent parses 𝑢 and yields semantic cues (e.g., a segmenta-
tion intent token and related hidden states), while the seg-
mentation backbone converts visual features into pixel -level 
masks. Crucially, we bridge the two with an explicit cross -
modal injection  operator 𝐴 placed between  the visual en-
coder and the mask decoder. Formally, for each image or 
frame,  
𝑉̃=𝐴 (𝑉, 𝑇tok; 𝜃𝐴),𝑀=𝑔(𝑉̃), 
where 𝑔 denotes the decoder and 𝑉̃the language -condi-
tioned visual features. In the video case, the decoder may 
also consume a temporal memory ℳ𝑡−1, while the injection 
leaves the temporal modeling pathway intact:  
𝑉̃𝑡=𝐴(𝑉𝑡, 𝑇tok;𝜃𝐴),𝑀𝑡=𝑔(𝑉̃𝑡, ℳ𝑡−1), 
ℳ𝑡=Φ(ℳ𝑡−1, 𝑉̃𝑡, 𝑀𝑡). 
Design tenets.  (i) Modularity.  The injection 𝐴 is plug -and-
play: it alters neither the external prompting interface nor 
the decoder architecture, enabling fair comparisons and 
straightforward ablations.  (ii) Controllability.  A learnable 
gate together with an external warm -up schedule (detailed 
in § 3.4) ensures that the network behaves nearly like the 
baseline during early training and gradually admits stronger 
language conditioning thereafter.  (iii) Task unification.  Be-
cause language remains the universal interface, the same 
formulation covers text -driven segmentation, referring ex-
pressions, interactive prompts, and vide  o object segmenta-
tion, with the only difference being the linguistic content of 
𝑢and the temporal extent of 𝑥. 
Why explicit injection?  Implicit conditioning —e.g., rely-
ing solely on a special “segmentation” token to steer the de-
coder —may be insufficient when fine -grained, phrase -level 
constraints must be projected onto localized feature activa-
tions. By injecting language within  the pixel stream ( 𝑉̃), we 
enforce a tighter coupling between semantics and spatial ev-
idence, which later enables the auxiliary objectives in § 3.3 
(TMC and boundary regularization) to act on features that 
are already semantically aligned.  
3.2 Cross-Modal Attention Injection (Mask CMA)  
We instantiate 𝐴(⋅) as a cross-modal attention block comprising: (i) attention-based residual modulation gated by a predicted mask prior, (ii) a parallel channel-wise FiLM branch, (iii) phrase-level routing selecting a compact phrase set, and (iv) a learnable residual gate with warm-up scaling.  
Phrase routing & projections. Flatten spatial features: 𝑋∈ℝ^{L×C}, L=H′W′. Project tokens to 𝑇∈ℝ^{N×C}. Tokens are grouped into fixed-size chunks (phrase length c=3 if N≥6 else 2), average-pooled to phrase embeddings; a shared 2-layer MLP scores phrases; top-k (k small, e.g. 2) are selected to form 𝑆∈ℝ^{P×C} (P=k). Multi-head projections yield 𝑄=𝑋W_Q, 𝐾=𝑆W_K, 𝑉_s=𝑆W_V and attention 𝐴_attn = Softmax(𝑄𝐾^⊤/√d) 𝑉_s. If phrase routing is disabled, the same scorer operates on tokens directly.  
Mask-biased spatial gate (gate variant). A visual-only forward predicts a low-resolution mask prior M; after interpolation we compute G = σ(M/τ)^α (τ = mask_bias_tau, α = mask_bias_strength). We apply multiplicative gating: 𝐴̂ = �_attn ⊙ G_flat. Only this gate variant is used in reported results; an additive bias form is implemented but not activated.  
Residual blending with warm-up. The projected response is added: 𝑋′ = 𝑋 + (ω·γ_attn)·Proj(𝐴̂), with learnable γ_attn initialized to 0 and external scale ω∈[0,1] ramped early in training (CMA warm-up).  
Parallel FiLM branch & order. After the attention residual we renormalize 𝑋′; a global phrase mean produces (γ_c, β_c) via an MLP; FiLM response 𝐹_film = LN(𝑋′) ⊙ γ_c + β_c; final output 𝑋″ = 𝑋′ + (ω·γ_film)·𝐹_film (γ_film initialized to 0).  
Complementarity. Attention provides spatially selective semantic injection; FiLM supplies smooth channel emphasis. Shared routing MLP reduces parameters while preserving flexibility.  
ter adjusts channel statistics to emphasize concept -specific 
filters (beneficial for thin structures and small objects).  
Numerical robustness and resolution alignment.  All 
cross -modal projections operate in a common channel space. 
When feature resolutions differ, spatial alignment is per-
formed by interpolation; normalization and affine transfor-
mations are implemented in a manner compatible with 
mixed -precision training. These choices eliminate type mis-
matches and stabilize optimization in high -resolution or 
long-sequence settings.  
Multi-scale variant (optional; disabled in main results). While the default injection occurs at the main encoder output, the same mechanism can be applied to selected higher-resolution feature maps with independent gates. We keep this deactivated in core experiments; it is an engineering extension for small-object emphasis.  
Relation to implicit prompting.  Compared with concate-
nating text tokens only at the language side, the proposed 
injection intervenes directly in the pixel pathway , ensuring 
that semantically relevant words attend to and modulate the 
exact spatial locations used by the decoder. In practice this 
yields stronger language –pixel alignment (exploited by TMC in § 3.3) and reduces reliance on brittle, purely implicit 
cues.  
Output.  After reshaping 𝑋′′⁡back to 𝑉̃∈ℝ𝐶×𝐻′×𝑊′, the de-
coder 𝑔 proceeds unchanged. Section § 3.4 analyzes training 
protocol, stability, and complexity, and § 3.3 defines the aux-
iliary objectives that further consolidate alignment and 
boundary fidelity.  
3.3 Learning Objectives and Optimization Strategy  
Primary segmentation objective.  Let the decoder output a 
pixel -wise probability map 𝑀∈[0,1]𝐻×𝑊(or a multi -class 
distribution per pixel).  Given the ground -truth mask 𝑌, we 
employ a hybrid of cross -entropy and Dice loss to balance 
region consistency and class discrimination:  
ℒseg=ℒCE(𝑀,𝑌)+(1−2⟨𝑀,𝑌⟩+𝜖
∥𝑀∥1+∥𝑌∥1+𝜖), 
where 𝜖 is a small constant for numerical stability.  
This combination is particularly effective for imbalanced 
targets or elongated object shapes, where pure cross -entropy 
tends to over -penalize small regions.  
Text–Mask Contrastive (TMC) alignment.  We align routed text phrase embeddings with pooled visual region features using a symmetric InfoNCE. Let V_pre and V_post be features before and after CMA; core experiments use V_pre (tmc_use_pre_cma_feat=True) so that contrastive regularization shapes the unconditioned visual space. Given a (ground-truth) binary mask M̂ and feature map F (chosen from {V_pre, V_post}), region feature v̄ = (Σ_i M̂_i F_i)/(Σ_i M̂_i + ε). Phrase embeddings (after routing) are mean-pooled to t̄. After ℓ2 normalization, logits L = (v̄ t̄^⊤)/T (temperature T) define ℒ_tmc = 0.5[CE(L, diag) + CE(L^⊤, diag)]. We detach visual gradients (tmc_detach_visual=True) in main results to prevent auxiliary loss from dominating segmentation; ablative settings using predicted masks or post-CMA features are treated as optional extensions. Intuitively this encourages the language anchor t̄ and its visual region v̄ to occupy nearby points while repelling mismatches, refining semantic–geometric alignment with minimal overhead.  
their corresponding visual regions.  
Denote the visual features before and after the cross -modal injection as 𝑉pre⁡and 𝑉post∈ℝ𝐶×𝐻′×𝑊′. During training, one of them is selected as the visual representation source —using the pre -injection feature emphasizes prior alignment , while the post -injection feature emphasizes conditioned alignment . 
sentation source —using the pre -injection feature empha-
sizes prior alignment , while the post -injection feature em-
phasizes conditioned alignment . 
Given a binary or soft mask 𝑀̂(either predicted or ground -
truth), a masked average pooling  operation extracts the re-
gion representation:  
𝑣ˉ=∑𝑚̂𝑖 𝑣𝑖𝑖
∑𝑚̂𝑖+𝜖 𝑖,𝑣𝑖∈ℝ𝐶 being the feature at location 𝑖. 
For the text branch, the most relevant tokens (selected by a learned attention routing mechanism) are aggregated into a single vector 𝑡ˉ∈ℝ𝐶. The two modalities are then trained with a symmetric InfoNCE/CLIP -style contrastive loss:  
The two modalities are then trained with a symmetric In-
foNCE/CLIP -style contrastive loss:  
ℒtmc=1
2 [CE (sim(𝑣ˉ,𝑡ˉ)
𝑇,𝑦pos)+CE (sim(𝑡ˉ,𝑣ˉ)
𝑇,𝑦pos)], 
where 𝑇 is the temperature parameter.  
Intuitively, this encourages the language anchor 𝑡ˉ and its corresponding visual region 𝑣ˉ to occupy neighboring points in embedding space while remaining well separated from mismatched pairs.  
mismatched pairs.  
In practice, stability can be improved by (1) using ground-truth masks in early epochs to mitigate noise from immature predictions, or (2) optionally detaching the visual feature gradient so that TMC mainly regularizes the text projection and the attention injection strength without over-constraining the segmentation branch.  
gradient so that TMC mainly regularizes the text projection 
and the attention  injection strength without over -constrain-
ing the segmentation branch.  Boundary regularization.  To refine structural precision, 
we introduce a boundary loss  that measures gradient simi-
larity between prediction and ground truth.  
Let 𝑆𝑥 and 𝑆𝑦 denote Sobel filters.  
The gradient magnitude of a mask 𝑍 is defined as  
𝐺(𝑍)=√(𝑆𝑥\*𝑍)2+(𝑆𝑦\*𝑍)2. 
The boundary loss then becomes  
ℒbnd=1
𝐻𝑊∑|𝐺(𝑀)𝑖⁡−⁡𝐺(𝑌)𝑖|
𝑖. 
This term directly supervises high -frequency regions, com-
plementing region -based objectives and mitigating over -
smoothed edges.  
Joint objective and weighting.  The complete training loss 
combines the above components:  
ℒ=ℒseg+𝜆tmcℒtmc+𝜆bndℒbnd. 
The coefficients 𝜆tmc and 𝜆bnd balance alignment and 
boundary precision.  
During early training, when the cross -modal attention is still 
warming up, smaller auxiliary weights stabilize optimiza-
tion. 
As the attention gate gradually opens, larger weights allow 
the model to learn sharper boundaries and stronger seman-
tic–geometric alignment.  
The two alternative feature sources for TMC (“pre -CMA” 
vs. “post -CMA”) correspond respectively to learning the 
alignment prior  and alignment outcome , and are analyzed in 
the ablation studies.  
3.4 Training and Inference Protocol, Stability, and Com-
plexity  
Injection scheduling and warm -up. The cross -modal at-
tention module is inserted between the visual encoder and 
the mask decoder.  To prevent excessive conditioning at the 
start of training, its residual coefficient is governed by a 
monotonic linear schedule . At the beginning, the coeffi-
cient is near zero, effectively disabling language modulation; 
as training proceeds, it increases gradually, allowing the lin-
guistic cues to influence the pixel stream progressively.  
This “conditional warm -up” operates independently of the 
usual learning -rate warm -up: the former controls condition-
ing intensity , while the latter controls optimization step size . 
Throughout training, the token -selection mechanism (a 
lightweight relevance -based routing) remains active, ensur-
ing that attention computation focuses on the most semanti-
cally informative words, which improves efficiency and re-
duces noise from irrelevant t ext. 
Inference and unified interface.  At inference time, the 
framework follows the same unified paradigm as Sa2VA.  
Textual and visual inputs are jointly encoded through a con-
versational interface that produces high -level semantic 
prompts such as [SEG].  
The language prompts guide the decoder both implicitly 
through the LLM and explicitly through the cross -modal at-
tention injection within the visual backbone.  For video sequences, the injected features operate seam-
lessly with the existing memory and tracking components of 
SAM2, requiring no modification to temporal modeling or 
additional state storage.  
Thus, the inference procedure and task interface remain 
fully compatible with the baseline framework.  
Stability and mismatch suppression.  The gradual activa-
tion of the attention gate ensures that, at early stages, the 
network behaves almost like the baseline without language 
conditioning, allowing segmentation supervision to stabilize 
first. 
As the injection strength increases, the model learns to pro-
ject fine -grained textual constraints onto spatial activations 
without disrupting already learned discriminative cues.  
TMC contributes dual benefits: when using ground -truth 
masks it enforces clean geometric correspondence; when us-
ing predicted masks it promotes self -consistent refinement 
in uncertain regions.  
An optional gradient -blocking variant prevents over -fitting 
of the visual pathway.  
Meanwhile, the boundary term regularizes high -frequency 
variations, counteracting edge blurring introduced by inter-
polation or up -sampling.  
Together, these mechanisms yield smoother convergence 
and alleviate both “early over -conditioning” and “late se-
mantic –pixel mismatch.”  
Multi -scale compatibility.  By default, language injection 
occurs at the main encoder output.  
For cases emphasizing small objects or fine contours, an ad-
ditional injection can be applied at higher -resolution feature 
maps using the same textual conditioning but independent 
gating parameters.  
Channel dimensions are projected to a unified space, and 
spatial resolutions are matched through interpolation when 
necessary.  
All normalization and affine transformations are imple-
mented in a numerically stable form compatible with mixed -
precision training, avoiding overflow or rounding errors.  
Computational characteristics.  Let the encoder feature 
map contain 𝐿=𝐻′𝑊′ spatial positions and the routed text 
contain 𝑃 tokens, with 𝑃≪𝑁. The cross -modal attention 
requires 𝑂(𝐿⋅𝑃⋅𝑑)operations, where 𝑑is the per -head di-
mension —considerably lighter than the 𝑂(𝐿2)cost of self -
attention at the same scale.  
The FiLM branch introduces only 𝑂(𝐿⋅𝐶)linear modula-
tion. 
Parameter growth is minimal, consisting of a few projection 
matrices and a small scoring network.  
Memory usage is dominated by the 𝑄𝐾⊤attention matrix 
and intermediate projections, both scaling linearly with 𝑃. 
Hence, the top-k routing  not only improves robustness but 
also guarantees linear -time and linear -memory scalability.  Empirically, the total overhead in runtime and GPU memory 
remains within the same order as the baseline, even for long -
video or high -resolution scenarios.  
Compatibility with the unified task interface.  Because the 
cross -modal injection is confined to the bridge between en-
coder and decoder, the external task interface —including 
the input prompts, dialogue structure, and evaluation proto-
col—remains identical to the original Sa2VA framework.  
This modular design allows the proposed MaskCMA mod-
ule to be inserted or removed without affecting higher -level 
applications, facilitating fair comparison and straightfor-
ward ablation analysis.  

3.5 Implementation Hyperparameters (for Reproducibility)  
Defaults for main reported results (see config `sa2va_1b_phase3`):  
• Routing: topk_tokens k=2; phrase chunk size c=3 if N≥6 else 2; shared 2-layer scorer for tokens/phrases.  
• Mask gate: enable_mask_bias=True (gate only), mask_bias_tau τ=1.0, mask_bias_strength α=1.0, mask_source="pred".  
• FiLM: enabled; attention dropout=0.1; film dropout=0.1.  
• Multi-scale: disabled (cma_apply_on_highres=False).  
• TMC: tmc_temperature=0.15; tmc_use_gt_mask=True; tmc_use_pre_cma_feat=True; tmc_detach_visual=True.  
• Warm-up: CMA residual warm-up≈5% total iters; auxiliary-loss warm-up ratio=0.2.  
• Boundary: Sobel edge L1 with per-sample min–max normalization.  
Extensions implemented but excluded from core tables: additive attention-bias variant, ground-truth mask prior for CMA, and multi-scale CMA.  