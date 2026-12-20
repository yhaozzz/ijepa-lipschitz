# I-JEPA + 切向 JVP 双 Lipschitz 正则化：风险深度审计、数学改进与验证方案

> **适用项目**：`D:\Project\ijepa-main`（单卡 RTX 5060，`ViT-Small/16`，CIFAR-10 30 epochs）  
> **参考基线**：原版 I-JEPA 30 epochs Linear Probing Top-1 = **52.52%**（`logs/vits16_rtx5060/jepa-latest.pth.tar`）  
> **本文档状态**：基于对 `src/train.py`、`src/models/vision_transformer.py`、`src/helper.py`、`eval_linear.py` 及实时训练日志 `logs/vits16_rtx5060_jvp/jepa_r0.csv`（Ep 1–17）的交叉审计整理，**未改动正在运行的训练代码**。

---

## 一、核心结论（Executive Summary）

对当前运行中的 JVP 实验日志（`vits16_rtx5060_jvp/jepa_r0.csv`）进行取证分析后，发现**原版实现存在两处“实锤级”失效现象**：

1. **`jvp_sq` 长期死钉在 0 附近（尺度失配 + 零死区）**：
   - 第 2–17 轮中，70%–86% 的 JVP 步（`itr % 4 == 0`）相对普通步的增量恒定在 `+0.039 ~ +0.0406`（`jvp_lam = 0.04`，即原始 `jvp_loss ≈ 1.0` 持续不降）。
   - 说明在 $150{,}528$ 维像素空间归一化后，`||Jv||_2^2 ≪ 1`，正则项一直在撞一堵永远够不到的墙。
2. **四次方惩罚引发极端梯度爆炸，直接冲坏主分支 `L_JEPA`**：
   - 所有极端毛刺全部出现在 `itr % 4 == 0`：
     - `Ep 8, itr 720`: `loss = 2.592`（`jvp_loss ≈ 62.7`）
     - `Ep 11, itr 576`: `loss = 0.856`（`jvp_loss ≈ 19.6`）
     - **`Ep 12, itr 688`: `loss = 286.27`**（`jvp_loss ≈ 7,156`，意味着单批出现 `jvp_sq ≈ 85.6`）
   - 第 8 轮和第 12 轮爆炸之后，纯预测损失 `L_JEPA`（非 JVP 步）在 Ep 17 恶化到 **`0.0642`**，比原版基线同期（`0.0399`）**高出 +61%**。

---

## 二、问题审计：三大理论风险 + 六个代码级隐患

### 2.1 三大理论风险在当前代码中的实锤证据

| 风险 | 代码位置 | 实际问题与实锤证据 |
| :--- | :--- | :--- |
| **风险 1：缺乏全局单射性** | `src/train.py:330-348` | 每 4 步仅对 8 个样本各抽 **1 个**方向 $v_i \in \mathbb{R}^{150528}$，连局部浸入（Immersion）都不充分；且 `raw_encoder(x_in).mean(dim=1)` 将 196 个 patch 压成 1 个 384 维向量，patch 级特征仍可折叠或互相抵消。 |
| **风险 2：与语义不变性的梯度冲突（严重）** | `src/train.py:330-338`<br>`configs/rtx5060_vits16_jvp.yaml:35` | 仅在 `jvp_bs = 8` 张随机图里用 $150{,}528$ 维像素 L2 距离找 1-NN，找到的几乎都是“背景颜色相近但语义无关”的图；差分 $v$ 是流形外的噪声割线，下界约束强迫编码器对背景纹理敏感，直接与 I-JEPA 的语义不变性对抗。 |
| **风险 3：LayerNorm 尺度竞争与捷径（严重）** | `src/models/vision_transformer.py:422-423,461`<br>`src/helper.py:129-133` | 1) `VisionTransformer.forward` 末尾包含 `self.norm = LayerNorm(384)`，JVP 直接穿过了它；<br>2) `helper.py` 对所有 1D 参数（含 `encoder.norm.weight` $\gamma$）设 **`weight_decay = 0`**，优化器可通过缩放 $\gamma$ 轻松“作弊”满足尺度目标；<br>3) `jvp_sq = (jvp_out ** 2).sum(dim=-1)` 对 $D=384$ 求和却与 `kappa=1.0` 对齐，强迫单维 RMS 导数等于 $1/\sqrt{384} \approx 0.051$。 |

### 2.2 额外排查出的 6 个代码级隐藏 Bug

1. **[严重] `jvp_kappa = 1.0` 彻底消灭了双 Lipschitz 缓冲带**：
   - 当 $\kappa = 1.0$ 时，$[1/\kappa^2, \kappa^2] = [1.0, 1.0]$，死区宽度为 **0**，损失退化为严格等距 `(jvp_sq - 1.0) ** 2`；且对范数呈 **4 次方**增长 $O(\|Jv\|_2^4)$，直接导致了 Ep 12 的 `286.27` 爆炸。
2. **[严重] 绕过 DDP 违反 `static_graph=True`（多卡隐患）**：
   - `train.py:229` 启用了 `DDP(encoder, static_graph=True)`，而 `raw_encoder = encoder.module` 绕开了 DDP hooks，且 `jvp_loss` 未做 `AllReduce`。单卡 RTX 5060 可运行，但多卡扩展会崩溃或梯度不同步。
3. **[高] `bfloat16` autocast 内做混合模式自动微分（JVP + 反向）**：
   - `v` 在 15 万维归一化后单像素幅值仅 $\sim 2.58 \times 10^{-3}$，而 `bfloat16` 只有 7 位尾数（$\epsilon \approx 7.8 \times 10^{-3}$），经过 12 层 Transformer 的 softmax/LayerNorm/GELU 后存在严重截断噪声；同时 `helper.py:155` 对 bf16 仍启用了 `GradScaler`（$2^{16}$ 缩放），叠加四次方毛刺极易触发梯度溢出跳步。
4. **[中高] 掩码输入 vs 整图输入分布错位**：
   - `forward_context()` 只看被 mask 后的稀疏 patch，而 JVP 跑在 `masks=None` 的 196 个完整 patch 上，两者注意力分布与序列长度不一致。
5. **[中] `jvp_every = 4` 扭曲 AdamW 二阶矩 & 日志混杂不可观测**：
   - 每 4 步注入一次大梯度会拉高 AdamW 的 $v_t$（$\beta_2 = 0.999$），压小其余 3 步 I-JEPA 的有效步长；且 `jepa_r0.csv` 将两项混为单个 `loss`，无法监控 `jvp_sq` 分位数。
6. **[低中] `eval_linear.py` 存在尺度混淆**：
   - 当前线性评估直接将未标准化的 `z.mean(dim=1)` 送入固定 `lr=1e-2` 的 `nn.Linear`，若 JVP 改变了特征整体尺度，可能把“尺度变化”误判为“表征质量变化”。

---

## 三、针对性数学与代码改造方案（单卡 RTX 5060 友好）

### 3.1 解决风险 1（全局防塌缩）：非对比 Batch 级 VICReg 方差-协方差正则
- **思路**：直接复用 `forward_context()` 已经算出的 `z_enc`（零额外前向传播，显存 $<0.6\text{ MB}$，耗时 $<0.05\text{ ms}$），在 batch 维度施加去耦后的方差与协方差正则，保持 I-JEPA 的**纯非对比**特性，不制造假负样本。
- **细节**：先对特征做无参 `F.layer_norm(..., (D,))` 脱钩 $\gamma$ 尺度，再设铰链目标 `gamma = 0.85`（安全低于单位球理论上限 `1.0`）。

### 3.2 解决风险 2（消除像素噪声冲突）：利用 `target_encoder` 特征空间全 Batch 语义 k-NN
- **方案 A（推荐即插即用，零额外开销）**：
  - 直接复用 `forward_target()` 里已经算好的整图特征 `h_pool = target_encoder(imgs).mean(dim=1)`（**全 batch $B=64$**，候选池扩大 8 倍），按**余弦相似度**找语义最近邻 `nn_idx`，再用 `imgs[nn_idx] - x_sub` 构造切向量。
- **方案 B（进阶最优几何：Patch-Embedding 空间 JVP）**：
  - 若像素级空间未对齐仍有噪声，将切向量移到 `u = patch_embed(x) + pos_embed` 空间构造 `v_u = u[nn_idx] - u[:bs_j]`，仅对 `raw_encoder.blocks` 做 JVP——直接绕开像素高频噪声，且显存更小。
- **重要避坑**：若使用同图弱数据增强差分 $v_{\text{aug}} = x' - x$，由于它是**不变性方向**，**绝对不能加下界**，只能施加平滑上界 $\|Jv_{\text{aug}}\| \le \kappa_{\text{smooth}}$。

### 3.3 解决风险 3（根治 LayerNorm 冲突 + 尺度失配 + 四次方爆炸）：Pre-LN + 对数相对条件数损失
1. **在 `self.norm` 之前截断做 JVP**（`forward_encoder_pre_norm`），彻底杜绝通过 `norm.weight` 作弊。
2. **维度归一化 + 对数相对条件数损失（Log-Relative Condition-Number Loss）**：
   - 取单维均方导数 $r_i = \frac{1}{D}\|J_{f_\theta}(x_i)v_i\|_2^2$（消除 $D=384$ 依赖）；
   - 在 log 空间以 batch 均值居中（**不 detach 均值**，保证净尺度漂移严格为 0，且增长率从四次方降为对数二次方，彻底根治 `286.27` 爆炸）：
     $$\mathcal{L}_{\text{JVP-rel}} = \frac{1}{B_j}\sum_{i=1}^{B_j} \operatorname{ReLU}\!\Big(\big|\log(r_i + \epsilon) - \overline{\log r}\big| - 2\log\kappa\Big)^2$$
   - 设 `jvp_kappa = 2.0`（对应 $[0.25\times, 4.0\times]$ 合理条件数死区）；全局防塌缩交给 3.1 的 VICReg 方差项，分工彻底解耦。

### 3.4 可直接落地的核心代码片段（适配 `src/train.py`）

```python
import math

def forward_encoder_pre_norm(raw_enc, x_in):
    """运行 ViT 到 blocks 结束，在最终 self.norm 之前输出池化表征。"""
    x = raw_enc.patch_embed(x_in)
    pos_embed = raw_enc.interpolate_pos_encoding(x, raw_enc.pos_embed)
    x = x + pos_embed
    for blk in raw_enc.blocks:
        x = blk(x)
    return x.mean(dim=1)  # [B, D]


def vicreg_var_cov_loss(z_pool, gamma=0.85, cov_weight=0.04):
    """非对比全局防塌缩正则（解决风险 1，零额外前向传播）。"""
    B, D = z_pool.shape
    z = F.layer_norm(z_pool.float(), (D,))
    z = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(gamma - std).mean()

    cov = (z.T @ z) / max(B - 1, 1)
    off_diag_sq = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
    cov_loss = off_diag_sq / D
    return var_loss + cov_weight * cov_loss
```

在 `train_step()` 中替换原 JVP 分支：
```python
# --- 风险 1：全局非对比防塌缩（每步执行，~0.05 ms）---
if use_vicreg:
    z_pool = z_enc[:imgs.size(0)].mean(dim=1)
    vic_loss = vicreg_var_cov_loss(z_pool, gamma=0.85, cov_weight=0.04)
    loss = loss + vicreg_lam * vic_loss

# --- 风险 2 & 3：全 Batch 语义 k-NN + Pre-LN 对数相对 JVP ---
if use_jvp and (itr % jvp_every == 0):
    bs_j = min(jvp_bs, imgs.size(0))
    x_sub = imgs[:bs_j]
    with torch.no_grad():
        h_norm = F.normalize(h_pool.float(), p=2, dim=-1)      # [64, 384]
        sim = h_norm[:bs_j] @ h_norm.T                         # [bs_j, 64]
        sim[torch.arange(bs_j, device=sim.device),
            torch.arange(bs_j, device=sim.device)] = float('-inf')
        nn_idx = sim.argmax(dim=1)
        v = imgs[nn_idx] - x_sub
        v = F.normalize(v.reshape(bs_j, -1).float(), p=2, dim=-1).reshape_as(x_sub).to(x_sub.dtype)

    raw_encoder = encoder.module if hasattr(encoder, 'module') else encoder
    _, jvp_out = torch.func.jvp(
        lambda x_in: forward_encoder_pre_norm(raw_encoder, x_in),
        (x_sub,), (v,)
    )
    jvp_rms_sq = (jvp_out.float() ** 2).mean(dim=-1)
    log_j = torch.log(jvp_rms_sq + 1e-6)
    log_rel = log_j - log_j.mean()
    log_bound = 2.0 * math.log(max(jvp_kappa, 1.01))
    jvp_loss = F.relu(log_rel.abs() - log_bound).pow(2).mean()
    loss = loss + jvp_lam * jvp_loss
```

**推荐初始超参**：`jvp_kappa: 2.0`、`jvp_lam: 0.02 ~ 0.05`、`vicreg_lam: 0.02`、`jvp_bs: 8`、`jvp_every: 4`、`jvp_warmup: 5`（前 5 轮先让 `target_encoder` 建立初步语义再开 JVP）。

---

## 四、验证与诊断计划（适配单卡 RTX 5060）

### 4.1 三个轻量诊断探针（验证风险是否真正消除）

1. **D1 — 解耦日志监控（验证尺度与稳定性）**：
   - 将 `jepa_r0.csv` 拆分为 `pred_loss`、`jvp_loss`、`jvp_rms_p50`、`jvp_rms_max`、`frac_in_band`，不再混打单一 `loss`。
2. **D2 — 梯度余弦相似度与范数比（直接检测风险 2 梯度冲突）**：
   - 每 100 个 JVP 步（每轮约 2 次，开销可忽略）分别算 $g_{\text{JEPA}}$ 和 $g_{\text{JVP}}$ 对 `encoder` 的梯度，记录：
     - 梯度夹角 $\cos(g_{\text{JEPA}}, g_{\text{JVP}})$（若持续 $<-0.1$ 说明存在梯度对抗）；
     - 范数比 $r_g = \|g_{\text{JVP}}\|_2 / \|g_{\text{JEPA}}\|_2$（健康区间 `[0.05, 0.30]`）。
3. **D3 — 离线表征健康度与双协议评估（直接检测风险 1 与下游收益）**：
   - **有效秩（Effective Rank, eRank）**：对 CIFAR-10 测试集特征 $Z \in \mathbb{R}^{10000 \times 384}$ 做中心化 SVD，计算奇异值熵指数 $\text{eRank} \in [1, 384]$ 及死维度数（$\text{std} < 10^{-3}$）。
   - **尺度无关 k-NN Top-1**（$L_2$ 归一化 + 余弦 $k=20, T=0.07$，零训练、完全不受尺度影响）。
   - **双 Linear Probe（固定随机种子）**：同时报告原始 `eval_linear.py`（直接对齐 `52.52%`）和 **Z-score 标准化 Linear Probe**（消除尺度混淆）。

### 4.2 精简消融实验表（最多 3 轮，含第 10 轮早停止损）

| 实验 | 核心改动 | 预计耗时 (RTX 5060) | 重点验证 |
| :--- | :--- | :---: | :--- |
| **R0（已完成）** | 原版 I-JEPA 30 ep | 已完成（**52.52%**） | 基线参考（补测 `eRank_0`、`kNN_0`） |
| **R1（当前在跑）** | 旧版 JVP（像素 8-NN + `kappa=1.0` + Post-LN） | 正在跑 | 负面对照（验证审计发现的爆炸/尺度问题） |
| **R2（核心修复）** | 全 Batch 语义 k-NN + Pre-LN 对数相对 JVP（`kappa=2.0`, `jvp_warmup=5`）+ D1/D2 诊断 | ~85 min (30 ep) | 验证**风险 2 & 3** 是否彻底解决 |
| **R3（完整版）** | R2 + 轻量 VICReg Var-Cov（`vicreg_lam=0.02`） | ~85 min (30 ep) | 验证**风险 1 + 2 + 3** 联合收益 |

> **早停止损规则**：R2/R3 跑到 **Epoch 10（约 28 分钟）** 时检查 D1/D2：若 `L_JEPA` 高出基线 >20% 或 $\cos(g_{\text{JEPA}}, g_{\text{JVP}}) < -0.15$，立即终止调参，不必等满 85 分钟。

### 4.3 验收门槛（4 道硬指标，全部通过才算有效）

1. **稳定性门禁（D1）**：30 轮全程零极端毛刺（`max(jvp_loss) < 5.0`，对比当前 `7,156`）；纯 `pred_loss` 维持在基线 **±10%** 以内。
2. **无冲突门禁（D2）**：warmup 后均值 $\cos(g_{\text{JEPA}}, g_{\text{JVP}}) \ge -0.05$，中位范数比 $r_g \in [0.05, 0.35]$。
3. **防塌缩门禁（D3）**：`eRank(JVP) >= eRank(Baseline)`，`dead_dims == 0`。
4. **下游收益门禁（D3）**：Raw Linear Probe **超过 52.52%**，且标准化 Linear Probe 与 k-NN Top-1 同步提升 **≥ +1.0%**，同时 RTX 5060 单步耗时增量 $\le 25\%$。
