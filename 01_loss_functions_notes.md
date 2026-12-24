# Agentic RL 学习笔记 01：强化学习损失函数（Importance Sampling、PPO 与 CISPO）

> 参考资料：[Agentic RL Lab - 01 Loss Functions](https://datawhalechina.github.io/agentic-rl-lab/experiments/loss-functions/)

## 1. 本章定位：为什么先学这三个损失函数？

在进入具体的大模型强化学习算法之前，需要先把最底层的策略损失函数（Policy Loss / Surrogate Loss）搞清楚。本章讨论的三个核心对象构成一条清晰的演化链：

$$
\text{Importance Sampling（无约束起点）} \longrightarrow \text{PPO（截断目标值）} \longrightarrow \text{CISPO（截断权重，保留梯度）}
$$

> **疑点批注：这三件事都是损失函数吗？为什么要在学 GRPO、DAPO、GSPO 等算法之前先讲它们？**
>
> 是的，它们都是策略梯度类 RL 算法的损失函数，属于同一演进脉络的三个版本。
> 拆解任意一个现代 LLM/Agent RL 算法（如 GRPO、DAPO、GSPO、ReTool、Search-R1），核心都只包含三块：
>
> 1. **怎么采样（Rollout）**：单轮生成回复，还是多轮调用工具与环境交互；
>
> 2. **怎么算优势** $A$**（Advantage）**：用 Critic 网络估计 GAE，还是像 GRPO 那样同组样本做均值方差归一化；
>
> 3. **怎么用优势** $A$ **构造 Loss 更新策略权重**：即本章内容。
>
> 许多论文提出的“新算法”，本质上只是替换了第 2 块或第 3 块（例如 GRPO 默认沿用 PPO loss，DAPO 调整了 PPO 的上下界 $\epsilon_{\text{low}} / \epsilon_{\text{high}}$，MiniMax-M1 提出了 CISPO loss）。先把第 3 块底座打透，后续读新算法就能直接定位改动点。

## 2. 策略优化的基本设定：采样模型与当前模型

强化学习里的策略更新本质上在做一件事：如果某些 token 后来被证明对最终结果有帮助（优势为正），就提高模型下次生成它们的概率；如果拖了后腿（优势为负），就压低它们的概率。

拆开来看，训练代码里一定会同时出现三个变量：

* **`advantages`（**$A(x)$**）**：当前 token 或动作相对基线是好还是坏（标量，不参与策略梯度回传）。

* **`sampling_logprobs`（**$\log q(x)$**）**：生成轨迹时，**采样模型** $q$ 当时对这个 token 给出的对数概率（固定常数，无梯度）。

* **`target_logprobs`（**$\log p_\theta(x)$**）**：训练更新时，**当前模型** $p_\theta$ 对同一个 token 给出的对数概率（带计算图，用于反向传播更新参数 $\theta$）。

把这两个模型直接映射到经典强化学习概念：

* **采样模型** $q$ 对应 **行为策略（Behavior Policy，常记作** $\pi_{\theta_{\text{old}}}$**）**，负责在 rollout 阶段自回归生成整条回复（或执行多轮工具调用）并记录 `sampling_logprobs`。

* **当前模型** $p_\theta$ 对应 **目标策略 / 待优化策略（Target Policy，**$\pi_\theta$**）**，负责在训练阶段拿采样好的完整轨迹（`prompt + response`）做一次 teacher-forcing 前向传播，算出当前参数 $\theta$ 下的 `target_logprobs` 并求梯度更新。

> **疑点批注：当前模型在更新过程中，之前的它就是采样模型吗？什么情况下不是？**
>
> **在标准的自采样 RL 训练（PPO、GRPO 等）里，这个理解完全成立**：采样模型就是“本轮更新开始前的自己”的一个权重快照 $\pi_{\theta_k}$。标准时间线如下：
>
> 1. **同步快照**：第 $k$ 轮开始，冻结当前权重 $\theta_k$ 作为采样模型 $q = \pi_{\theta_k}$。
>
> 2. **采样**：用 $\pi_{\theta_k}$ 生成一批轨迹，并记录每个 token 的 `sampling_logprobs`。
>
> 3. **多步更新**：当前模型 $\pi_\theta$ 从 $\theta_k$ 出发，在这批数据上连续做多个 mini-batch 或 epoch 的梯度更新（$\theta_k \to \theta_{k+1} \to \theta_{k+2} \dots$）。这期间 $\pi_\theta$ 在持续变化，但数据对应的采样模型始终是旧快照 $\pi_{\theta_k}$。
>
> 4. **进入下一轮**：将更新后的新权重再次同步给采样模型，开始下一轮采样。
>
> 需要额外注意两个**边界情况**：
>
> * **权重相同但执行引擎不同（LLM 工程现实）**：在训推分离架构中，采样端通常跑在 vLLM/SGLang 上（带特定量化、PagedAttention 或算子融合），训练端跑在 PyTorch/FSDP 上。哪怕刚同步完权重、一步还没更新，两边对同一 token 算出的 `logprob` 也可能存在微小数值偏差，因此工程上永远把 `sampling_logprobs` 单独保存，而不是默认第一步更新时两者完全相等。
>
> * **广义 Off-policy 场景**：如果轨迹不是自己采的，而是来自外部教师模型（如 On-policy Distillation / Teacher）、人类示范或很早期的 Replay Buffer，那么 $q$ 就不再是“刚过去的自己”，而是实际生成这批数据的分布——但数学上的纠偏公式完全不变。

### 2.1 采样模型与当前模型偏离的三个工程来源

在 LLM / Agentic RL 中，$p_\theta$ 与 $q$ 产生分布偏离主要来自三个原因：

1. **同批数据多步更新（Mini-batch / Multi-epoch）**：第 1 次 `optimizer.step()` 之后，$\theta$ 已经改变，后续 mini-batch 仍复用同一批旧数据。

2. **异步训推分离（Stale Policy）**：Agent 多轮工具调用、沙盒执行耗时很长，推理端可能用第 $k$ 步权重跑 rollout，训练端已更新到第 $k+1$ 或 $k+2$ 步。

3. **推理引擎与训练引擎的数值差异**：底层算子与精度实现不同带来的 logprob 偏移。

### 2.2 具体 Tensor 形状与数值走查

假设 1 条样本生成了长度为 $T = 4$ 的 response token 序列 `[t1, t2, t3, t4]`：

* **采样阶段（**$q$**）**：记录 `sampling_logprobs`（shape `[4]`，无梯度）为 `[-0.2, -1.5, -0.8, -0.1]`；算出 `advantages`（shape `[4]`）为 `[+1.0, +1.0, +1.0, +1.0]`。

* **训练阶段（**$p_\theta$**）**：经历一次更新后，当前模型前向算出的 `target_logprobs`（shape `[4]`，带梯度）变为 `[-0.1, -1.0, -0.8, -0.3]`。

* **计算概率比值**：$\text{prob\_ratio} = \exp(\text{target\_logprobs} - \text{sampling\_logprobs})$：

  * `t1`：$\exp(-0.1 - (-0.2)) = \exp(0.1) \approx 1.105$（当前模型更偏好它）

  * `t2`：$\exp(-1.0 - (-1.5)) = \exp(0.5) \approx 1.649$（偏离较大，若 PPO 上界为 $1.2$ 将触发截断）

  * `t3`：$\exp(0) = 1.000$

  * `t4`：$\exp(-0.2) \approx 0.819$

### 2.3 顺带区分：采样模型 $q$ 与参考模型 $\pi_{\text{ref}}$

* **采样模型** $q$**（**$\pi_{\theta_{\text{old}}}$**）**：动态滚动更新，每轮同步较新权重，负责生成数据并充当 Importance Sampling 的分母。

* **参考模型** $\pi_{\text{ref}}$：通常是训练开始前就全程冻结的初始 SFT 模型，用于计算 KL 散度惩罚项（$\beta \cdot D_{\text{KL}}(p_\theta \Vert{} \pi_{\text{ref}})$），防止模型整体语言能力退化。本章基础 loss 公式暂未加入 KL 项。

## 3. 优化方向与负号：从最大化目标到最小化 Loss

在强化学习中，我们真正想**最大化**的目标是当前策略下的期望优势：

$$
J(\theta) = \mathbb{E}_{x \sim p_\theta}[A(x)]
$$

而 PyTorch 等深度学习框架的优化器（`SGD`、`Adam` 等）默认执行的是**最小化**操作（梯度下降）。因此工程上统一给目标函数加一个负号，定义损失函数：

$$
\mathcal{L}(\theta) = -J(\theta)
$$

由于 $\arg\max_\theta J(\theta) = \arg\min_\theta (-J(\theta))$，最小化 $\mathcal{L}(\theta)$ 与最大化 $J(\theta)$ 找到的是完全同一组最优参数。

> **疑点批注 1：Loss 不应该是靠拢 0 吗？如果越来越负，会不会无限掉下去跑飞？**
>
> 这是从监督学习带过来的典型错觉。**优化器从来不是在让 loss 靠拢 0，而是在让 loss 尽可能小（往数轴左边的** $-\infty$ **方向压）。**
>
> * 监督学习的 MSE 和交叉熵天然满足 $\ge 0$，最低只能降到 0，所以“越小越好”碰巧表现成了“逼近 0”。
>
> * 对优化器而言，$-10 < -5 < 2$。当收益 $J(\theta)$ 从 $2 \to 5 \to 10$ 变好时，$\mathcal{L}(\theta) = -J(\theta)$ 就从 $-2 \to -5 \to -10$ 变小，因此 RL 训练里 loss 为负、甚至越训越负是完全正常的。
>
> **关于“会不会无限掉下去跑飞”**：
>
> * **理论上不会**：回到真实目标 $J(\theta) = \mathbb{E}_{x \sim p_\theta}[A(x)]$，由于概率分布满足 $p_\theta(x) \in [0, 1]$ 且总和为 1，期望最大不可能超过最大优势值 $A_{\max}$，所以 $-\mathbb{E}_{x \sim p_\theta}[A(x)]$ 有下界 $-A_{\max}$。
>
> * **但单步采样估计里确实可能掉得过猛**：在 Importance Sampling 项 $-\frac{p_\theta(x)}{q(x)}A(x)$ 中，如果某个正优势 token 采样时概率极低（例如 $q(x) = 0.01$），当前模型把它推到 $p_\theta(x) = 1.0$，比值就会飙到 100，一步把策略改坏。这正是后面 PPO 要引入 `clip` 的直接原因。

> **疑点批注 2：梯度有正负的概念吗？“梯度的正负号”和“正/负梯度方向”是什么关系？**
>
> 这两个概念容易混淆，拆开看非常清晰：
>
> 1. **梯度本身有没有正负**：
>
>    * 多维参数下（神经网络真实情况），梯度 $g = \nabla_\theta L = \left(\frac{\partial L}{\partial \theta_1}, \frac{\partial L}{\partial \theta_2}, \dots\right)$ 是一个**向量**，向量没有整体的“正”或“负”，只有每个分量有正负号。
>
>    * 一维标量下，梯度退化为导数 $g = L'(\theta)$：$g > 0$ 表示 $\theta$ 增大时函数值上升；$g < 0$ 表示 $\theta$ 增大时函数值下降。
>
> 2. **“正/负梯度方向”的含义**：
>
>    * **正梯度方向（**$+g$**）**：函数值**局部上升最快**的方向，用于**最大化**目标（梯度上升：$\theta \leftarrow \theta + \eta g$）。
>
>    * **负梯度方向（**$-g$**）**：把梯度向量整体乘以 $-1$（逐分量取反），是函数值**局部下降最快**的方向，用于**最小化**目标（梯度下降：$\theta \leftarrow \theta - \eta g$）。
>
>    * 平时常说“负梯度是最优方向”，前提是问题已经被统一转化成了**最小化 loss**。
>
> 3. **一维数值对比（彻底区分两者）**：
>    设 $L(\theta) = \theta^2$（最小化目标，谷底在 $\theta = 0$），导数 $g = 2\theta$，学习率 $\eta = 0.1$：
>
>    * **在右侧** $\theta = +3$：梯度符号为**正**（$g = +6$），负梯度 $-g = -6$（向左），更新 $\theta_{\text{new}} = 3 - 0.1 \times 6 = 2.4$，靠近 0。
>
>    * **在左侧** $\theta = -3$：梯度符号为**负**（$g = -6$），负梯度 $-g = -(-6) = +6$（**注意：此时“负梯度”的数值反而是正的**，向右），更新 $\theta_{\text{new}} = -3 - 0.1 \times (-6) = -2.4$，同样靠近 0。

## 4. Importance Sampling（重要性采样损失）

### 4.1 公式与第一性原理推导

Importance Sampling 损失函数的标准形式为：

$$
\mathcal{L}_{\text{IS}}(\theta) = -\mathbb{E}_{x \sim q}\left[\frac{p_\theta(x)}{q(x)} A(x)\right]
$$

PyTorch 中通常在 log 空间计算概率比值：

```
prob_ratio = torch.exp(target_logprobs - sampling_logprobs)
loss = -(prob_ratio * advantages).sum()

```

> **疑点批注 1：期望的下标** $x \sim q$ **表示什么意思？**
>
> 符号 `~` 表示“服从该分布 / 从该分布中采样”。$\mathbb{E}_{x \sim q}[\cdot]$ 表示：**样本** $x$ **是从采样模型（旧策略）**$q$ **的分布里抽出来的，再对这些样本求期望**。写代码时，就是把采样模型 $q$ 生成出来的一批轨迹拿来求平均或求和。

**为什么期望下标是** $q$**，括号里却要乘** $\frac{p_\theta(x)}{q(x)}$**？**

我们原本想优化的是当前模型 $p_\theta$ 下的期望目标 $-\mathbb{E}_{x \sim p_\theta}[A(x)]$，但手头的数据来自旧策略 $q$。通过分子分母同乘 $q(x)$（要求 $q(x) > 0$）做恒等变形：

$$
-\mathbb{E}_{x \sim p_\theta}[A(x)] = -\sum_x p_\theta(x) A(x) = -\sum_x q(x) \cdot \frac{p_\theta(x)}{q(x)} A(x) = -\mathbb{E}_{x \sim q}\left[\frac{p_\theta(x)}{q(x)} A(x)\right]
$$

只要乘上重要性权重 $r(\theta) = \frac{p_\theta(x)}{q(x)}$，就能用 $q$ 采样的样本**无偏地**估计 $p_\theta$ 下的真实期望。

**极简数值验算**：
假设只有两个动作 $x_1$（$A = 10$）和 $x_2$（$A = 0$）：

* 当前模型 $p_\theta$：$p_\theta(x_1) = 0.8,\; p_\theta(x_2) = 0.2$ → 真实期望 $\mathbb{E}_{x \sim p_\theta}[A] = 0.8 \times 10 + 0.2 \times 0 = 8$。

* 采样模型 $q$：$q(x_1) = 0.5,\; q(x_2) = 0.5$ → 直接用 $q$ 的样本求平均只能算出 $0.5 \times 10 + 0.5 \times 0 = 5$（有偏）。

* 乘上重要性权重 $\frac{p_\theta(x)}{q(x)}$ 纠偏：

  * 采到 $x_1$：权重 $\frac{0.8}{0.5} = 1.6$，加权值 $1.6 \times 10 = 16$；

  * 采到 $x_2$：权重 $\frac{0.2}{0.5} = 0.4$，加权值 $0.4 \times 0 = 0$；

  * 按 $q$ 的概率求期望：$0.5 \times 16 + 0.5 \times 0 = 8$，精确还原了 $p_\theta$ 下的期望。

### 4.2 梯度形式与对数导数技巧

对 $\mathcal{L}_{\text{IS}}(\theta)$ 求梯度（$q(x)$ 和 $A(x)$ 与 $\theta$ 无关，视作常数）：

$$
\nabla_\theta \mathcal{L}_{\text{IS}}(\theta) = -\mathbb{E}_{x \sim q}\left[\frac{\nabla_\theta p_\theta(x)}{q(x)} A(x)\right] = -\mathbb{E}_{x \sim q}\left[\frac{p_\theta(x)}{q(x)} \nabla_\theta \log p_\theta(x) \cdot A(x)\right]
$$

当 $p_\theta = q$（刚同步完权重、第一步更新）时，$\frac{p_\theta(x)}{q(x)} = 1$，梯度严格退化为经典的 **REINFORCE 策略梯度** $-\mathbb{E}_{x \sim p_\theta}[\nabla_\theta \log p_\theta(x) \cdot A(x)]$。

> **疑点批注 2：求梯度时为什么会产生 `log`？**
>
> 这不是求导凭空多出来的，而是微积分里的恒等变形，在 RL 里叫 **Log-Derivative Trick（对数导数技巧）**。
>
> **两行链式法则推导**（论文中习惯用 $\log$ 表示自然对数 $\ln$）：
> 
>
> $$
> \nabla_\theta \log p_\theta(x) = \frac{\nabla_\theta p_\theta(x)}{p_\theta(x)} \implies \nabla_\theta p_\theta(x) = p_\theta(x) \cdot \nabla_\theta \log p_\theta(x)
> $$
>
> 
> 代回分子即得：$\frac{\nabla_\theta p_\theta(x)}{q(x)} = \frac{p_\theta(x)}{q(x)} \nabla_\theta \log p_\theta(x)$。
> （验算：设 $p_\theta = \theta^2$，直接求导得 $2\theta$；用右边算得 $\theta^2 \cdot \frac{d}{d\theta}\ln(\theta^2) = \theta^2 \cdot \frac{2}{\theta} = 2\theta$，完全相等。）
>
> **为什么要改写成带 `log` 的形式？**
>
> 1. **结构清晰**：把梯度拆成“重要性权重 $r(\theta)$ × 标准策略梯度 $\nabla_\theta \log p_\theta(x) A(x)$”，直接打通 REINFORCE、PPO 与 CISPO 的数学联系。
>
> 2. **工程数值稳定**：一条长回复的联合概率是数百上千个小于 1 的 token 概率连乘 $\prod_{t=1}^T p_\theta(x_t \mid x_{<t})$，在 BF16/FP32 下极易下溢成 `0.0`；取 $\log$ 后连乘变为连加 $\sum_{t=1}^T \log p_\theta(x_t \mid x_{<t})$，既不溢出，也方便按 token 独立算梯度。

## 5. PPO（近端策略优化损失：截断目标值）

单纯使用 Importance Sampling 时，如果比值 $r(\theta) = \frac{p_\theta(x)}{q(x)}$ 过大或过小，单步更新步幅失控，策略极易训崩。PPO 的做法是给目标函数加一个“限速门”：

$$
\mathcal{L}_{\text{PPO}}(\theta) = -\mathbb{E}_{x \sim q}\left[\min\Big(r(\theta) A(x),\; \text{clip}\big(r(\theta), 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}\big) A(x)\Big)\right]
$$

> **疑点批注：为什么不直接写** $\text{clip}(r) \cdot A$**，非要在外面套一层** $\min(\cdot, \cdot)$**？**
>
> 先不看最外面的负号，看要最大化的部分 $J_{\text{PPO}} = \min(r A,\; \text{clip}(r) A)$。设允许区间为 $[0.8, 1.2]$，把 4 种数值情况全部代入：
>
> * **情况 1a（好动作** $A = +1$**，顺风超速** $r = 1.5 > 1.2$**）**：
>   $\min(1.5 \times 1,\; 1.2 \times 1) = \mathbf{1.2}$（选中截断项，是一个**常数**）→ **梯度 = 0**。
>   含义：好动作概率已经涨超 20%，踩刹车，停止继续猛推。
>
> * **情况 1b（好动作** $A = +1$**，逆风走反** $r = 0.5 < 0.8$**）**：
>   $\min(0.5 \times 1,\; 0.8 \times 1) = \mathbf{0.5}$（选中**未截断项** $r \cdot A$）→ **梯度不为 0**。
>   含义：好动作概率反而掉到了 0.5，走错了方向，**不能踩刹车**，必须保留梯度把它拉回来。
>   *反证*：如果当初没套 $\min$、只写 $\text{clip}(r) \cdot A$，这里也会被截成常数 $0.8$ 导致梯度变 0，模型就会卡死在错误位置拉不回来。
>
> * **情况 2a（坏动作** $A = -1$**，顺风压过头** $r = 0.5 < 0.8$**）**：
>   $\min(0.5 \times (-1),\; 0.8 \times (-1)) = \mathbf{-0.8}$（选中截断项，常数）→ **梯度 = 0**。
>   含义：坏动作概率已经压低超 20%，踩刹车，防止把概率压死导致策略坍缩。
>
> * **情况 2b（坏动作** $A = -1$**，逆风反弹** $r = 1.5 > 1.2$**）**：
>   $\min(1.5 \times (-1),\; 1.2 \times (-1)) = \mathbf{-1.5}$（选中**未截断项**）→ **梯度不为 0**。
>   含义：坏动作概率反而涨高了，必须保留梯度往下压回来。
>
> 一句话总结：PPO 外层的 `min` 实现的是“只刹顺风超速的车（梯度置 0），不刹逆风纠错的车（保留梯度）”。

### PPO 在长推理 / Agentic RL 中的痛点

一旦某个 token 顺风越界，PPO 会把该 token 的梯度**直接清零**。在长思维链或 Agent 轨迹中，许多关键的反思/转折词（如 *"Wait"*、*"However"*）原本采样概率 $q(x)$ 极低（例如 $0.01$），模型刚学一步把 $p_\theta(x)$ 提到 $0.03$，$r$ 就飙到了 $3.0$，立刻触发 PPO 截断、梯度归零，导致这些高价值低频 token 被“一刀切”丢弃，难以充分学习。

## 6. CISPO（截断重要性采样策略优化：截断权重，保留梯度）

CISPO（Clipped Importance Sampling Policy Optimization）针对 PPO“超界即清零梯度”的痛点做了精确修改：不再截断整个目标值，而是**只截断重要性权重** $r(\theta)$**，并用 `stop-gradient`（PyTorch 中的 `.detach()`）将其固定为常数系数，真正参与求导的是** $\log p_\theta(x)$：

$$
\mathcal{L}_{\text{CISPO}}(\theta) = -\mathbb{E}_{x \sim q}\Big[\text{sg}\big(\text{clip}(r(\theta), 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})\big) \cdot \log p_\theta(x) \cdot A(x)\Big]
$$

由于前面被 $\text{sg}(\cdot)$ 阻断了梯度回传，对 $\theta$ 求导时该项直接作为常数提出来：

$$
\nabla_\theta \mathcal{L}_{\text{CISPO}}(\theta) = -\mathbb{E}_{x \sim q}\Big[\underbrace{\text{clip}\big(r(\theta), 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}\big)}_{\text{被封顶的常数权重}} \cdot \nabla_\theta \log p_\theta(x) \cdot A(x)\Big]
$$

> **疑点批注：CISPO 里的 `.detach()`（`sg`）到底有什么意义？不加会怎样？**
>
> `detach` 有两层核心意义，缺一不可：
>
> **意义一（算法动机：给梯度力度封顶，而不是把梯度剪成 0）**
> 沿用 $A = +1,\; r = 1.5$、上界 $1.2$ 的数值对比三种 Loss 的梯度大小：
>
> * **IS**：$-1.5 \cdot \nabla_\theta \log p_\theta(x)$（放任狂飙，容易训崩）
>
> * **PPO**：$\mathbf{0}$（梯度被直接砍死，彻底丢弃该 token 的学习信号）
>
> * **CISPO**：$-1.2 \cdot \nabla_\theta \log p_\theta(x)$（**保留了** $\nabla_\theta \log p_\theta(x)$ **的梯度**，只是把权重系数封顶在 $1.2$，既控步幅又不丢低频关键 token）
>
> **意义二（数学强制要求：不加 `detach` 会导致梯度方向彻底算反）**
> 如果去掉 `detach`，在未触发 clip 的安全区内，对乘积 $r(\theta) \cdot \log p_\theta(x)$ 求导会触发乘法求导法则：
> 
>
> $$
> \nabla_\theta \big(r(\theta) \log p_\theta(x)\big) = \big(\nabla_\theta r(\theta)\big)\log p_\theta(x) + r(\theta)\nabla_\theta \log p_\theta(x) = r(\theta)\big(\mathbf{1 + \log p_\theta(x)}\big)\nabla_\theta \log p_\theta(x)
> $$
>
> 
> 注意多出来的系数 $\mathbf{1 + \log p_\theta(x)}$：由于概率 $p_\theta(x) \in (0, 1)$，只要 $p_\theta(x) < e^{-1} \approx 0.368$（LLM 词表动辄数万，绝大多数 token 概率远低于 0.368），就有 $\log p_\theta(x) < -1$，导致 $1 + \log p_\theta(x) < 0$，**整个梯度方向直接反转**。
> 因此 `detach` 在数学上是必须的：它消除乘法求导产生的冗余项，保证未越界时 CISPO 与 IS/PPO 梯度完全一致，越界时则退化为权重封顶的策略梯度。

## 7. 三种 Loss 横向对比总表

| 算法 / Loss | 最小化目标 $\mathcal{L}(\theta)$ | 安全区内梯度 | 顺风越界时梯度（如 $A=+1, r=1.5 > 1.2$） | 核心设计意图 | 
| ----- | ----- | ----- | ----- | ----- | 
| **Importance Sampling** | $-\mathbb{E}_{x \sim q}[r(\theta) A]$ | $-r(\theta)\nabla_\theta \log p_\theta \cdot A$ | $-1.5 \cdot \nabla_\theta \log p_\theta$（无限制） | 修正 $p_\theta$ 与 $q$ 的分布偏差，无偏估计当前策略目标 | 
| **PPO** | $-\mathbb{E}_{x \sim q}[\min(r A, \text{clip}(r) A)]$ | $-r(\theta)\nabla_\theta \log p_\theta \cdot A$ | $0$**（梯度清零）** | 通过 `min` 只刹顺风超速、不刹逆风纠错，防止单步更新过猛 | 
| **CISPO** | $-\mathbb{E}_{x \sim q}[\text{sg}(\text{clip}(r)) \log p_\theta \cdot A]$ | $-r(\theta)\nabla_\theta \log p_\theta \cdot A$ | $-1.2 \cdot \nabla_\theta \log p_\theta$**（权重封顶）** | 限制更新力度上限，同时保留越界 token（尤其是低频关键 token）的梯度 | 
