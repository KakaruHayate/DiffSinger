# DiT 声学模型：推理、注意力行为与全局感受野分析

日期：2026-12-05 ｜ 分支：`feat/dit-backbone` ｜ 模型：`1205_dit_acoustic` step 36000

## 0. 摘要（TL;DR）

1. **权重与链路已就绪**：云端最新 DiT acoustic 权重（step 36000，268 MB state_dict）已下载到本地；缺失的 pitch/variance 曲线用 1115_variance（LYNXNet2, step 44000）预测；4 个真实数据集样例（Yousa_Normal / Yousa_Whisper / Xiayezi / Liliko_Default）已用 DiT 与 1115_acoustic（LYNXNet2 baseline, step 80000）分别渲染并完成数值对比。
2. **DiT 确实发挥了全局感受野**：单帧扰动实验显示 DiT 的输出响应在 200+ 帧外仍有 ~1e-2（相对自身峰值）量级；LYNXNet2 在同一实验里于 ~73–84 帧处响应精确为 0。注意力统计也显示 45–48% 的注意力质量落在 64 帧之外。
3. **注意力有清晰的层分工**：L0–L3 偏局部（更关注同音素帧，average attention distance 65–97 帧），L4–L7 偏全局（64 帧外质量 0.40–0.57，L7 在 128–255 帧处出现最强峰）。看似"局部 + 乐句级长程"双峰结构。
4. **去噪轨迹是"先全局后局部"**：t=0.4 → 0.98，注意力熵 0.76 → 0.51、平均距离 104 → 56 帧、远距质量 0.455 → 0.211；即早期步骤建立全局结构，后期步骤收敛到局部细节。
5. **渲染质量与 LYNXNet2 基本持平**：对原始音频的 log-mel L1 为 DiT 1.45–2.02 / LYNXNet2 1.44–2.04，两模型互差 0.80–0.99，相关系数 0.81–0.90。
6. **因果干预**：屏蔽深层（L5–L7）64–256 帧远距注意力（54% keys、约 33% 注意力质量）只让 mel 平均变化 0.038–0.045（corr 0.9997），与**同数量随机屏蔽**（0.033–0.035）几乎相同；但把同样的注意力质量**重定向到对角线**（当前帧）会带来 0.29–0.37 的变化（corr 0.981–0.986，8–10×）。结论：全局注意力确实在被使用，但信息高度分散、存在冗余；"全局上下文放在哪里"比"是否保留"更关键。近邻注意力在单位质量上更关键（仅 2–3% keys 就造成 0.17 变化）。
7. **长音频（>10 s）**：序列从 471 帧扩到 1386 帧时，平均注意力距离 104 → 262 帧，距离分布的深层峰从 **128–255 帧迁移到 256–511 帧**；干预实验也同步迁移（[64,256) 带影响降到 0.021，≥256 帧带升到 0.042）。→ 长程注意力会随序列长度扩展到更远的"乐句级"尺度，而不是固定时间窗。
8. **逐层探针**（5 speaker、15 段、leave-one-speaker-out + 同说话人 block CV）：f0 高度在浅层线性可解码（cross R² 0.99@L0 → 0.24–0.32@L7），voicing/breathiness 全程保留（≈0.97–1.0），tension 衰减最快（1.0 → 0.69 within / 0.47 cross）；音素身份准确率 0.57–0.60（L0）→ 0.40–0.43（L7）；speaker 1.0 → 0.94。→ **浅层保留音素/音高/条件曲线，深层把它们变换成声学细节**。
9. **注意力与音乐结构**：注意力与 note onset / rest / 乐句边界几乎无关（onset enrichment 0.76–1.14 ≈ chance），但与**内容自相似**强相关：同音素身份（元音/辅音类别）2.5–9.5× chance、同音高（±0.5 半音）2.0–6.4× chance；长音频中"同乐句"富集升到 2.3×。→ 全局注意力是**内容驱动的自相似检索**，不是节拍/音符对齐。

---

## 1. 资产与复现

### 权重 / 数据

| 资产 | 路径 | 说明 |
| --- | --- | --- |
| DiT acoustic (step 36000) | `checkpoints/1205_dit_acoustic/model_ckpt_steps_36000.ckpt` | 从云端 `/DiffSinger-feat-dit-backbone/checkpoints/` 下载（state_dict 268 MB） |
| pitch/variance 曲线 | `checkpoints/1115_variance/`（junction） | 1115_variance step 44000，LYNXNet2；预测 f0 + breathiness/voicing/tension |
| 对照 acoustic | `checkpoints/1115_acoustic/`（junction） | 1115_acoustic step 80000，LYNXNet2 baseline（同数据、同条件） |
| 声码器 | `checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/` | NSF-HiFiGAN |
| 测试样例 | `_artifacts/ds/*.ds` → `_artifacts/var/*/*.ds` → `_artifacts/ac/{dit,lynx}/*/*.wav` | 由数据集 `transcriptions.csv` 构造，模型词典内音素，无需映射 |

DiT 模型规模：backbone 41.78 M（8×512），完整模型 70.0 M（含 FastSpeech2 编码器与 shallow-diffusion 的 ConvNeXt aux decoder）。

### 复现命令（本地，`conda run -n diffsinger`）

```powershell
python _local_test/build_ds_from_csv.py --csv <dataset>/transcriptions.csv --names <utt> --out _artifacts/ds/x.ds
python scripts/infer.py variance _artifacts/ds/x.ds --exp 1115_variance --spk <spk> --lang zh --out _artifacts/var/x
python scripts/infer.py acoustic _artifacts/var/x/x.ds --exp 1205_dit_acoustic --spk <spk> --lang zh --out _artifacts/ac/dit/x
python scripts/infer.py acoustic _artifacts/var/x/x.ds --exp 1115_acoustic     --spk <spk> --lang zh --out _artifacts/ac/lynx/x
python _local_test/analyze_dit_attention.py --ds _artifacts/var/yousa_norm/yousa_norm.ds --out _artifacts/analysis/yousa_norm
python _local_test/analyze_receptive_field.py --ds _artifacts/var/yousa_norm/yousa_norm.ds --out _artifacts/analysis/receptive_field
python _local_test/analyze_render.py
```

---

## 2. 推理样例与音质数值

| 样例 | speaker | 时长 | melL1 DiT↔原音 | melL1 LYNX↔原音 | melL1 DiT↔LYNX | corr(原音, DiT/LYNX) | HF 能量比 DiT/LYNX/原音 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vox_3_06 | Yousa_Normal | 5.47 s | 1.69 | 1.64 | 0.89 | 0.894 / 0.900 | 0.176 / 0.163 / 0.129 |
| CODEY_Vox_3_13 | Yousa_Whisper | 6.25 s | 1.84 | 1.87 | 0.88 | 0.852 / 0.851 | 0.225 / 0.233 / 0.262 |
| XYZ381 | Xiayezi | 7.86 s | 2.02 | 2.04 | 0.99 | 0.810 / 0.806 | 0.155 / 0.159 / 0.145 |
| hanser_197_0 | Liliko_Default | 7.03 s | 1.45 | 1.44 | 0.80 | 0.880 / 0.880 | 0.127 / 0.129 / 0.138 |

解读：
- 两个模型都在忠实复现同一条 curve/pitch 条件下的渲染，互差（0.8–1.0 dB 级 log-mel）小于它们与真实录音的差（1.45–2.04），符合"都是同一 TTS 管线的重合成"预期；
- DiT 与 LYNXNet2 与原音的相关性、频带能量基本一致，DiT 没有出现高频塌陷或过平滑（Yousa_Normal 的高频比甚至略高）。

![spectrogram](render/spectrogram_yousa_norm.png)
![render fidelity](render/render_fidelity.png)

渲染音频可试听：`_artifacts/ac/dit/<tag>/<tag>.wav` 与 `_artifacts/ac/lynx/<tag>/<tag>.wav`。

---

## 3. 注意力分析

统计方法：对真实推理输入（`aux_mel` 归一化后的 straight-path 上取 t = 0.4…0.98），手动实现每层 attention（fp32 softmax），统计每个 query 的注意力熵、平均注意力距离 `Σ p·|i-j|`、|i-j|≤1 质量、>64/>128 帧质量、同音素质量（由 `mel2ph` 得到帧级音素 id）。两个样例、8 层、7 个 t 值。

### 3.1 层分工：L0–L3 局部，L4–L7 全局

`yousa_norm`（471 帧）与 `xiayezi`（677 帧）结果高度一致：

| 指标（t 平均） | yousa_norm L0–3 | yousa_norm L4–7 | xiayezi L0–3 | xiayezi L4–7 |
| --- | ---: | ---: | ---: | ---: |
| 归一化注意力熵 | 0.623 | **0.752** | 0.593 | **0.727** |
| 平均注意力距离（帧） | 71.6 | **100.7** | 81.7 | **131.4** |
| diag1 质量（|i-j|≤1） | 0.251 | 0.170 | 0.264 | 0.181 |
| 远距质量（>64 帧） | 0.288 | **0.440** | 0.298 | **0.479** |
| 远距质量（>128 帧） | 0.211 | **0.315** | 0.223 | **0.367** |
| 同音素质量 | **0.536** | 0.371 | **0.532** | 0.355 |

其实 L3 尤其局部（diag1 = 0.342，同音素 0.590）；L7 最全局（64 帧外 0.507，同音素仅 0.283）。adalN 门控幅度也随层数增大（`gate_msa` L0 0.199 → L7 0.233；`gate_mlp` 0.166 → 0.289），说明深层被更"用力"地激活，与深层承担全局建模的方向一致。

![attention stats vs layer](yousa_norm/attention_stats_vs_layer.png)
![attention stats heatmaps](yousa_norm/attention_stats_heatmaps.png)

### 3.2 相对距离分布：局部峰 + 128–255 帧的"乐句级"长程峰

按 |i-j| 分桶的平均注意力质量（两个样例一致）：

| 层 | 0 | 1 | 2–3 | 8–15 | 32–63 | 64–127 | 128–255 | ≥256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L0 (yousa) | 0.077 | 0.145 | 0.145 | 0.094 | 0.067 | 0.086 | 0.109 | 0.084 |
| L3 (yousa) | 0.102 | **0.240** | 0.162 | 0.053 | 0.052 | 0.070 | 0.103 | 0.092 |
| L5 (yousa) | 0.055 | 0.116 | 0.089 | 0.075 | 0.083 | 0.114 | **0.165** | 0.149 |
| L7 (yousa) | 0.061 | 0.072 | 0.054 | 0.060 | 0.110 | 0.157 | **0.216** | 0.134 |
| L7 (xiayezi) | 0.058 | 0.072 | 0.055 | 0.049 | 0.084 | 0.138 | **0.184** | 0.250 |

在 44.1 kHz / hop 512 下，128–255 帧 ≈ 1.5–3.0 s，正好是"乐句 / 长音 / 换气"尺度。也就是说深层注意力不是均匀全局，而是**同时保留了很强的局部峰（d=1）和乐句级长程峰**。

![distance profile](yousa_norm/attention_distance_profile.png)

### 3.3 去噪轨迹：先全局、后局部

| flow t | 熵 | 平均距离 | >64 帧质量 |
| --- | ---: | ---: | ---: |
| 0.40（shallow 起点） | 0.756 | 103.9 | 0.455 |
| 0.60 | 0.738 | 95.8 | 0.414 |
| 0.80 | 0.697 | 83.9 | 0.352 |
| 0.90 | 0.641 | 73.1 | 0.295 |
| 0.98 | 0.507 | 55.9 | 0.211 |

`xiayezi` 同一趋势（熵 0.732 → 0.483，距离 132 → 62，远距 0.484 → 0.219）。这符合扩散模型"由粗到细"的生成直觉：t 小（噪声大）时用全局注意力确定音高/节奏/音色的大结构，t 大（接近干净 mel）时注意力收缩到局部做细节修正。L0–L3 在 t=0.98 尤其尖锐（diag1 ≈ 0.5）。

### 3.4 单头平均 attention map

![L7 t=0.40](yousa_norm/attn_map_L7_t0.40.png)
![L0 t=0.40](yousa_norm/attn_map_L0_t0.40.png)

L7 @ t=0.40：对角线带 + 明显的横/竖条纹（对特定远帧的整体关注）。条纹对应的是长时结构（乐句/响度峰/音高转折），不是噪声。L0 @ t=0.40 更接近对角带 → 局部音素邻域。

### 3.5 adaLN 门控

![adaln gates](yousa_norm/adaln_gates.png)

深层（L5–L7）的 `gate_mlp`/`gate_msa` 明显大于浅层，随层递增，且早期 t 的门控比 t=0.98 更大（深层在早期步骤更活跃），与"深层在粗阶段做全局建模"一致。

---

## 4. 全局感受野验证（单帧扰动实验）

做法：在 straight-path 上取 x_t = t·x_end + (1-t)·noise，固定条件与噪声，只给中心帧 j0 = T/2 的 128 维 mel 加 δ=1.0，比较 velocity 输出的逐帧变化，归一化到 j0 处响应。

| 模型 | t | 1帧 | 8帧 | 32帧 | 64帧 | 128帧 | 200帧 | 非零响应最远 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **DiT** | 0.40 | 4.2e-2 | 1.1e-2 | 8.9e-3 | 6.3e-3 | **2.2e-2** | 4.5e-3 | 200+ 帧（全序列） |
| DiT | 0.98 | 3.4e-1 | 3.1e-2 | 2.8e-2 | 3.4e-3 | 5.7e-3 | 3.2e-3 | 200+ 帧 |
| **LYNXNet2** | 0.40 | 4.5e-2 | 1.2e-2 | 3.4e-3 | 7.9e-5 | **0** | **0** | ~84 帧 |
| LYNXNet2 | 0.98 | 3.1e-1 | 1.9e-2 | 6.5e-4 | 1.8e-5 | **0** | **0** | ~73 帧 |

结论：
- **DiT 的全局感受野是真实可测的**：远距（128–200 帧）响应比 LYNXNet2 高出 4–6 个数量级，且在全序列上非零；LYNXNet2 的有效感受野约 73–84 帧（≈0.9–1.0 s），与 6 层 k=31 深度可分离卷积的理论范围吻合。
- DiT 在 128 帧附近的响应出现**局部凸起**（t=0.4 时 2.2e-2，甚至高于 64 帧的 6.3e-3），这与 3.2 节注意力在 128–255 帧的最强峰对应：模型确实在用"乐句级"长程依赖，而不是均匀地"看全图"。

![receptive field](receptive_field/receptive_field.png)

---

## 5. 注意力因果干预

前几节是相关性观察；这一节直接干预注意力概率，检验"远距注意力质量是否真的影响输出"。

做法（`_local_test/intervene_attention.py`）：

- 用与生产路径数学等价的手写 attention 替换每层 `Attention.forward`（对参考输出 `manual vs SDPA` 的 `max|Δ| = 2.9e-6`，无干预时基本无损）；
- 在**完整 20 步 reflow 采样**中，对指定层 / 指定距离带 / 指定采样步范围修改 softmax 后的注意力矩阵，然后重新归一化，比较最终渲染 mel 与参考的差异；
- 距离带定义在帧级 `|i - j|`：`far` = [64, 256) 帧（≈1.5–3.0 s，正是 3.2 节的长程峰）；`near` = [0, 8) 帧（局部音素邻域）；
- 对照：**同数量随机屏蔽**（每个 query 屏蔽相同数量的随机 key，用于分离"丢质量"与"丢特定长程连接"）、近邻带、极远带、**重定向**（把远距质量移到对角线，保持总质量不变）、全层叠加、only-self（正对照）。

### 5.1 整带屏蔽 / 重定向（yousa_norm 471 帧，xiayezi 677 帧）

| 干预（L5–L7，全 20 步） | 屏蔽 keys 比例 | 移除注意力质量 | mean\|Δmel\| yousa / xiayezi | corr yousa / xiayezi |
| --- | ---: | ---: | ---: | ---: |
| far 带屏蔽 | 0.539 / 0.434 | 0.331 / 0.281 | **0.0450 / 0.0382** | 0.99968 / 0.99971 |
| far 带屏蔽（仅前 5 步） | 0.539 / 0.434 | 0.407 / 0.335 | 0.0087 / 0.0072 | 0.99999 / 0.99999 |
| far 带屏蔽（仅后 5 步） | 0.539 / 0.434 | 0.225 / 0.201 | 0.0155 / 0.0140 | 0.99996 / 0.99996 |
| near 带屏蔽 | 0.032 / 0.022 | 0.275 / 0.291 | **0.1665 / 0.1713** | 0.99605 / 0.99514 |
| far 带**随机**屏蔽（同数量） | 0.468 / 0.395 | 0.286 / 0.254 | 0.0346 / 0.0330 | 0.99983 / 0.99979 |
| 极远带 [256,∞) 屏蔽 | 0.209 / 0.388 | 0.137 / 0.225 | 0.0151 / 0.0291 | 0.99996 / 0.99982 |
| far 带**重定向到对角线** | 0 / 0 | 0.366 / 0.302 | **0.3673 / 0.2874** | 0.98119 / 0.98604 |
| 浅层（L0–L2）far 带屏蔽 | 0.539 / 0.434 | 0.200 / 0.190 | 0.0403 / 0.0354 | 0.99974 / 0.99977 |
| 全层 far 带屏蔽 | 0.539 / 0.434 | 0.257 / 0.231 | 0.0938 / 0.0726 | 0.99871 / 0.99901 |
| 全层 only-self（正对照） | 0.998 / 0.999 | 0.863 / 0.855 | 1.8323 / 1.9281 | 0.69106 / 0.62595 |

### 5.2 精确命中"注意力真正选择的远距 key"（top-k）

| 干预（L5–L7，全 20 步，64–256 帧带内取 top-k） | 屏蔽 keys | 移除质量 | mean\|Δmel\| yousa / xiayezi | max\|Δmel\| yousa / xiayezi |
| --- | ---: | ---: | ---: | ---: |
| top-3 远距 key | 0.004 / 0.001 | 0.003 / 0.001 | **0.0008 / 0.0003** | 0.025 / 0.013 |
| top-10 远距 key | 0.012 / 0.004 | 0.009 / 0.003 | 0.0020 / 0.0007 | 0.089 / 0.018 |
| top-3 远距 key（随机对照） | 0.004 / 0.001 | 0.002 / 0.001 | 0.0003 / 0.0001 | 0.004 / 0.003 |
| top-3 近邻 key（0–8 帧） | ~0 / ~0 | 0.001 / 0.001 | 0.0007 / 0.0006 | **0.168 / 0.284** |
| 浅层 top-3 远距 key | 0.004 / 0.001 | 0.002 / 0.001 | 0.0008 / 0.0005 | 0.017 / 0.008 |
| 全层 top-3 远距 key | 0.004 / 0.001 | 0.002 / 0.001 | 0.0015 / 0.0007 | 0.047 / 0.016 |

![intervention ranking](intervention_band_combined.png)
![topk intervention](intervention_topk_combined.png)
![meldiff deep far](intervention/meldiff_deep_far_allsteps.png)
![intervention frame profile](intervention/intervention_frame_profile.png)

### 5.3 解读

1. **远距注意力"有功能但高度冗余"**：把 64–256 帧的远距 key 全部删掉（移除 1/3 注意力质量），mel 平均只变 0.04 左右、corr 0.9997；与**同数量随机屏蔽**（0.033–0.035）几乎一样。说明单独删除远距 key 不会灾难性崩坏——残差、FFN、近邻 attention 提供了多路径冗余。
2. **"上下文放在哪"比"有没有"更关键**：把同样 1/3 的质量**重定向到对角线**（总质量不变、位置错误），变化升到 0.29–0.37（8–10×，corr 掉到 0.98）。这强烈说明远距注意力承载的是**内容/位置关系**，不是简单的质量分配。
3. **近邻注意力单位质量更关键**：near 带只需屏蔽 2–3% 的 key 就移除 27–29% 质量，却造成 0.17 的 mel 变化（约 4× far 带）；top-3 近邻 key 甚至造成局部 0.28 的单点误差。细节/音素级信息确实集中在局部。
4. **远距信息是分散的**：精确屏蔽 attention 自己选择的 top-3/top-10 远距 key（只占 0.1–1.2%）比同数量随机 key 有效 2.7–3×，但绝对幅度很小 → 远距信息分布在很多 key 上，不像局部 attention 那样集中在少数 key。
5. **时间敏感性**：只在早期 5 步干预 → 0.007–0.009；只在后期 5 步干预 → 0.014–0.016。后期步骤没有"纠错机会"，所以更敏感；这不等于早期步骤不重要（早期扰动会被后续 15 步部分修正）。
6. **深层 vs 浅层**：深层和浅层的 far 带屏蔽效果接近（0.038–0.045 vs 0.035–0.040），全层叠加才到 0.073–0.094 → 再次说明冗余是跨层分布的。

**对"LYNXNet2 也能持平"的解释**：在 5–8 s 样例上，全局远距依赖不是质量瓶颈——模型有大量冗余路径，删掉远距连接也只造成温和退化；DiT 的优势更可能体现在更长（>10 s）的乐句、长音一致性或训练数据量效应上，这需要下一步用长音频验证。

**干预实验的局限**：单 seed、每个样例一次；干预强度较大（整带屏蔽会改变注意力分布形状）；"重定向到对角线"本身引入了位置偏置（模型可能不适应把长程质量放到 self 上），所以 8–10× 的差异部分来自分布外行为；未做音频/主观层面的验证，也未对 pitch/condition 做干预。

## 6. 长音频（>10 s）扩展：长程注意力随序列长度迁移

样例：`nibiewang_034`（Yousa_Normal，13.89 s，1197 帧）、`XYZ565`（Xiayezi，16.09 s，1386 帧）；同样经 1115_variance → DiT 渲染。注意力统计与短样例（471/677 帧）对比：

| 指标（层/时间平均） | yousa 5.5 s | xiayezi 7.9 s | long_yousa 13.9 s | long_xiayezi 16.1 s |
| --- | ---: | ---: | ---: | ---: |
| 平均注意力距离 @t=0.4 | 104 帧 | 132 帧 | **192 帧** | **262 帧** |
| 平均注意力距离 @t=0.98 | 56 帧 | 62 帧 | 99 帧 | 149 帧 |
| >64 帧注意力质量 @t=0.4 | 0.455 | 0.484 | 0.468 | **0.551** |
| 距离分布峰（L5/L7） | 128–255 帧 | 128–255 帧 | **256–511 帧** | **256–511 帧** |

![long vs short distance profile](long_vs_short_distance_profile.png)
![long vs short stats](long_vs_short_stats.png)

长音频上的因果干预（long_xiayezi，L5–L7，全 20 步）：

| 干预 | 屏蔽 keys | 移除质量 | mean\|Δmel\| |
| --- | ---: | ---: | ---: |
| far [64,256) 屏蔽 | 0.245 | 0.181 | 0.0210（短样例 0.038–0.045） |
| near [0,8) 屏蔽 | 0.011 | 0.238 | 0.1373 |
| far [64,256) 随机对照 | 0.236 | 0.172 | 0.0199 |
| **≥256 帧带屏蔽** | 0.665 | 0.399 | **0.0422** |
| far 重定向到对角线 | 0 | 0.188 | 0.1547 |
| 全层 only-self | 0.999 | 0.880 | 1.9014 |

解读：长音频里注意力质量确实迁移到更远尺度（≥256 帧带移除 40% 质量造成 0.042，而 64–256 带即使和随机对照几乎无差别）。"删除远距 → 冗余、重定向 → 伤害大"的结论不变（0.155 vs 0.021，约 7×）。这支持"长程依赖在长序列上更重"的假设，但还需要更长（>20 s）或整曲级别验证。

---

## 7. 逐层线性探针：各层编码了什么

设置：5 个 speaker（Yousa_Normal / Yousa_Whisper / Xiayezi / Liliko_Default / Yousa_Classic）× 3 段 = 15 段（3.5–6 s），帧级特征取每个 DiT block 的输出（[T,512]），对目标做 ridge 回归/分类。两种评估：

- **cross-speaker**：leave-one-speaker-out（严格，衡量说话人无关的线性可解码性）；
- **within-speaker**：同说话人块的 5-fold 连续块 CV（衡量信息是否"存在"于表示中，避免帧级泄漏）。

| 目标（R² / acc） | 指标 | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| f0（半音） | within | 1.00 | 0.99 | 0.96 | 0.94 | 0.92 | 0.86 | 0.82 | 0.77 |
| f0（半音） | cross | 0.99 | 0.98 | 0.87 | 0.76 | 0.70 | 0.56 | 0.47 | 0.32 |
| voicing | within | 0.999 | 0.998 | 0.996 | 0.993 | 0.990 | 0.982 | 0.976 | 0.966 |
| breathiness | within | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 | 0.99 | 0.99 |
| tension | within | 1.00 | 0.97 | 0.95 | 0.93 | 0.90 | 0.87 | 0.77 | 0.69 |
| phoneme 身份 | acc within | 0.57 | 0.50 | 0.48 | 0.46 | 0.46 | 0.44 | 0.43 | 0.43 |
| phoneme 身份 | acc cross | 0.31 | 0.30 | 0.32 | 0.31 | 0.32 | 0.28 | 0.28 | 0.25 |
| speaker | acc | 1.00 | 0.99 | 0.99 | 0.99 | 0.99 | 0.97 | 0.96 | 0.96 |

（t=0.4 的数字；t=0.7/0.98 趋势一致，见 `probe_results.json`。）

![probe curves](probing/probe_curves.png)

解读：

1. **音高高度强烈编码在浅层**：cross-speaker R² 从 0.99 单调降到 0.32；within 也有同样的衰减。说明浅层（L0–L2）几乎线性包含 f0，深层则把音高与内容/音素纠缠在一起（线性探针不可直接读出，但信息仍在，within 0.77）。
2. **条件曲线（voicing/breathiness）几乎全程可解码**（0.97–1.0），因为它们是逐帧残差注入的加性条件，深层也保留；**tension 衰减最快**（→0.69 within / →0.47 cross），说明 tension 更多被"用掉"而不是原样传递。
3. **音素身份在浅层最强**（0.57–0.60），深层降到 0.40 左右：与注意力分析一致（浅层局部/同音素，深层全局/声学）。
4. **speaker 身份全程 0.94–1.0**：speaker embedding 是逐帧加性的，贯穿始终。
5. 附注：**"偏离乐谱的相对音高"（delta pitch）在时间块 CV 下不可线性解码**（R²<0），而绝对音高高度可解码——相对音高更像是以非线性方式与音符/相位信息纠缠，而不是一个线性可读方向。

---

## 8. 注意力与音乐结构：note/乐句边界 vs 内容自相似

在 yousa_norm（471 帧，16 个 note onsets、137 个休止帧）与 long_xiayezi（1386 帧，39 个 onsets）上，把注意力质量与"音符起点/休止/乐句"以及"内容相似性"（同 phoneme 身份、同音高 <0.5 半音、同乐句）对照，报告富集倍数 = 注意力质量 / 随机 chance：

| 指标（层平均） | yousa_norm | long_xiayezi |
| --- | ---: | ---: |
| 同音素身份富集（同元音/辅音类别） | **2.5–9.5×** | **1.9–3.2×** |
| 同音高（±0.5 半音）富集 | **2.0–6.4×** | **1.7–2.6×** |
| 同乐句富集 | 1.0–1.3× | **1.1–2.3×** |
| note onset 富集 | 0.76–1.14×（≈chance） | 0.80–1.13×（≈chance） |
| 休止帧富集 | 0.79–1.32× | ≈1.0× |
| 同 note 注意力质量（L0→L7） | 0.75 → 0.22 | — |

![boundary alignment](boundaries/yousa_norm/boundary_alignment.png)
![same note/phoneme](boundaries/yousa_norm/same_note_phoneme.png)

解读：

1. **注意力与节拍/音符起点基本无关**：onset enrichment 在 chance 附近，attention map 上的长程条纹与 onset 网格线不对齐（见 `boundaries/yousa_norm/attn_onsets_L7_t0.40.png`）。
2. **长程注意力是内容驱动的自相似检索**：同 phoneme 身份（元音/辅音类别）和同音高帧获得显著超额注意力；这与"歌声里相似元音/音高的重复片段互相参考"的直觉一致。
3. **乐句级偏好随上下文变长而出现**：短样例同乐句富集仅 1.0–1.3×，长样例（39 个 onset、多乐句）升到 2.3×——与第 6 节"长程峰随长度迁移到 256–511 帧"呼应。
4. 深层（L7）的 same-phoneme attention 下降但仍有 2.5–3.4×，说明深层不是简单丢弃局部信息，而是把局部/全局信息混合。

---

## 9. 解释性讨论

- **功能分工成立**：浅层（L0–L3）处理音素内/相邻帧的局部细节（同音素注意力 0.53–0.59），深层（L4–L7）处理跨音素、跨音节、乐句级依赖（同音素注意力降到 0.28–0.39），且深层门控更强。这是一个可解释的层次结构，和语音/歌声 Transformer 的普遍规律一致。
- **全局感受野的"用途"**：128–255 帧的注意力峰 + 单帧扰动的远距响应，共同指向长时结构建模（乐句内音高/能量一致性、长音与换气位置、风格一致性）。相比之下 LYNXNet2 只能用 ~80 帧的局部卷积堆叠间接传远，这可能是 DiT 在长句/长音上潜在的优势来源。
- **去噪阶段与注意力的耦合**：t 小 → 全局；t 大 → 局部。这给"分阶段解释"提供了抓手：想研究全局语义（音高轮廓、乐句）就 probe 早期步骤的深层；想研究发音细节（音素边界、辅音）就 probe 后期步骤的浅层。
- **与渲染质量对照**：DiT 在 36k 步时的重合成质量已与 80k 步的 LYNXNet2 相当（mel L1/corr/HF 一致），说明 DiT backbone 至少不弱于原 backbone；训练还在继续，后续 ckpt 可复跑本报告。

## 10. 局限

- 只分析了 step 36000 的 DiT（云端训练仍在进行），未做训练过程演化对比；
- 注意力统计只覆盖 2 个样例（都是 zh、时长 5.5–7.9 s），长音频（>10 s）与更多 speaker 尚需补齐；
- pitch/variance 曲线来自 LYNXNet2 的 1115_variance，不是 DiT 自己的曲线模型（DiT pitch/variance 尚未训练）；
- 注意力统计走 fp32 手动路径（与 SDPA 数学等价但更慢），未在 fp16 下复核；
- 单帧扰动实验只扰动 mel 输入，没有扰动 condition/pitch 曲线；也没有做主观听感评测。

## 11. 下一步建议

1. **逐层线性探针**：从中间层表示回归 f0（delta pitch）、voicing/breathiness/tension、speaker id，量化"哪一层编码了什么"；
2. **因果干预**：把特定帧/特定距离的注意力强制 mask 或重定向，观察 mel 变化，验证"128–255 帧长程峰"是否真的承载乐句信息；
3. **音频尺度扩展**：>10 s 长句 + 多 speaker（含男声、ja/en）重跑注意力距离分布，检验 128–255 帧峰是否随语句结构移动；
4. **训练动态**：等云端训练到 80k 步，对比 attention 熵/距离随训练步数的变化（是否变得更局部/更结构化）；
5. **同条件对拍**：固定 seed/curve，让 DiT 与 LYNXNet2 做同一输入的逐帧 mel 差异热图，定位两者分歧最大的语音区域（辅音 vs 长音 vs 换气）；
6. **ONNX 侧复验**：用已导出的 ONNX 模型复现第 4 节扰动实验，确认部署图与 PyTorch 行为一致。

## 12. 文件索引

| 内容 | 文件 |
| --- | --- |
| 本报告 | `_artifacts/analysis/REPORT.md` |
| 注意力统计（yousa_norm / xiayezi） | `_artifacts/analysis/<tag>/{attention_stats.npz, gate_stats.npz, dist_profile.npy}` |
| 注意力图 / 距离分布 / 门控 | `_artifacts/analysis/<tag>/*.png` |
| 感受野对比 | `_artifacts/analysis/receptive_field/{receptive_field.png, rf_curves.npz}` |
| 渲染对比 | `_artifacts/analysis/render/` |
| 因果干预 | `_artifacts/analysis/{intervention,intervention_topk,intervention_xiayezi,intervention_topk_xiayezi,intervention_long_xiayezi}/` |
| 干预脚本 | `_local_test/intervene_attention.py` |
| 长音频分析 | `_artifacts/analysis/{long_yousa,long_xiayezi}/`、`long_vs_short_*.png` |
| 逐层探针 | `_artifacts/analysis/probing/{probe_results.json, probes_curves.png, features_cache.npz}`；脚本 `_local_test/probe_layers.py` |
| 边界/内容相似性 | `_artifacts/analysis/boundaries/{yousa_norm,long_xiayezi}/`；脚本 `_local_test/analyze_attention_boundaries.py` |
| 渲染音频 | `_artifacts/ac/{dit,lynx}/<tag>/<tag>.wav` |
| 分析脚本 | `_local_test/{build_ds_from_csv,analyze_dit_attention,analyze_receptive_field,analyze_render}.py` |
