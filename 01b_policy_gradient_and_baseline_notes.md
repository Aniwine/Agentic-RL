# Agentic RL 前置补充笔记：策略梯度定理、两种等价写法与 Baseline 降方差

## 1. 学习 Agentic RL 的最小强化学习前提

现代 LLM / Agentic RL（如 GRPO、DAPO、GSPO、ReTool、Search-R1）几乎全部运行在 **Policy Gradient（策略梯度）+ 稀疏结果奖励（Outcome Reward）** 路线上，许多算法甚至直接省去了 Critic 网络。因此在进入具体算法前，按优先级划清前置边界最省时间：

* **必须掌握（最小前提）**：

  1. **MDP 在 LLM / Agent 中的映射**：State $s_t$（当前上下文：Prompt + 已生成 token + 工具返回结果）、Action $a_t$（下一个 token 或工具调用）、Trajectory $\tau$（整条回复或多轮交互轨迹）、Reward $R$（通常只在终局给一次结果奖励）。
  2. **Policy Gradient 与 Baseline 降方差**：理解为什么要减基线以及为什么无偏（直接衔接 GRPO 砍掉 Critic 的核心动机）。
  3. **Advantage（优势函数** $A$**）的含义**：$A(s, a) = Q(s, a) - V(s)$，衡量当前动作比状态平均水平好多少。
  4. **KL 散度惩罚**：$\beta \cdot D_{\text{KL}}(p_\theta \Vert{} \pi_{\text{ref}})$，防止策略偏离初始 SFT 模型过远导致 Reward Hacking 或语言退化。
* **知道轮廓、遇到再补**：Actor-Critic、价值函数 $V(s)$、时序差分（TD）误差与 GAE。传统 PPO 维护与 Actor 等大的 Critic 网络拟合 $V(s)$ 并用 TD/GAE 估优势，显存开销翻倍且稀疏奖励下难训，这正是 GRPO 流行的原因；后续碰到过程奖励（PRM）或带 Critic 变体时再补即可。
* **现阶段可直接跳过**：动态规划（DP）、策略迭代、价值迭代、Bellman 最优方程推导（假设转移概率已知且状态空间有限，LLM 不适用），以及纯 Value-based 算法（Q-Learning、SARSA、DQN）。

> **疑点批注：开启 GRPO 之前，有必要把传统 RL（MDP、价值函数、动态规划、策略迭代、TD、Actor-Critic）从头系统复习一遍吗？**
>
> 不需要。动态规划与纯 Value-based 路线在现代 LLM / Agentic RL 里几乎用不到，投入产出比很低。只要先把上面 4 项最小前提（尤其是策略梯度定理与 Baseline 降方差）彻底打通，就足以顺畅进入 GRPO、DAPO、GSPO 等后续章节。

## 2. 策略梯度定理的完整推导（轨迹视角）

设策略 $\pi_\theta$ 产生一条长度为 $T$ 的轨迹 $\tau = (s_0, a_0, r_0, \dots, s_{T-1}, a_{T-1}, r_{T-1})$，整条轨迹总回报为 $R(\tau) = \sum_{k=0}^{T-1} r_k$（为简洁先设折扣因子 $\gamma = 1$）。策略优化的目标是最大化期望回报：

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]
$$

> **疑点批注 0：策略梯度最开始的目标为什么直接是 $R(\tau)$？它和初始状态价值函数 $\mathbb{E}_{s_0}[V^{\pi_\theta}(s_0)]$ 为什么等价？这里的 $R$ 和教材记号有什么区别？**
>
> **1. 为什么原始目标直接是 $R(\tau)$**
>
> * 监督学习（SFT）每步有标准标签，目标是最小化交叉熵；强化学习没有每步标准动作，环境只给奖励信号 $r_k$，评估整条轨迹好坏的直接指标就是累积总回报 $R(\tau) = \sum_{k=0}^{T-1} \gamma^k r_k$（$\gamma=1$ 时即 $\sum r_k$）。因此**“最大化期望总回报”本身就是 RL 最底层的原始定义**（例如 LLM 数学题里 $R(\tau) \in \{0, 1\}$，$J(\theta)$ 就是期望正确率）。
> * $Q^{\pi_\theta}(s_t, a_t)$ 不是原始目标，而是对 $J(\theta) = \mathbb{E}[R(\tau)]$ 求梯度、消去过去奖励并取条件期望之后才推出来的中间量，不能倒置先后顺序。
>
> **2. 为什么与初始状态价值函数 $\mathbb{E}_{s_0}[V^{\pi_\theta}(s_0)]$ 等价（2 行证明）**
>
> 由状态价值函数定义 $V^{\pi_\theta}(s) := \mathbb{E}_{\tau \sim \pi_\theta}[G_0 \mid s_0 = s]$（其中 $G_0 \equiv R(\tau)$ 为第 $0$ 步起算的总回报），对 $J(\theta)$ 按初始状态 $s_0$ 做一次全期望拆分：
>
> $$
> J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[G_0] = \mathbb{E}_{s_0 \sim P(s_0)}\Big[\underbrace{\mathbb{E}_{\tau \sim \pi_\theta}[G_0 \mid s_0]}_{=\; V^{\pi_\theta}(s_0)}\Big] = \mathbb{E}_{s_0 \sim P(s_0)}\big[V^{\pi_\theta}(s_0)\big]
> $$
>
> * 若 $s_0$ 固定唯一，直接退化为 $J(\theta) = V^{\pi_\theta}(s_0)$；
> * 在 LLM 中，$s_0$ 是从数据集采样的 prompt $x \sim \mathcal{D}$，$V^{\pi_\theta}(x)$ 是模型在题目 $x$ 上的期望得分，$J(\theta) = \mathbb{E}_{x \sim \mathcal{D}}[V^{\pi_\theta}(x)]$ 就是整个题库的平均期望得分。
>
> **3. 符号对照：Sutton & Barto 教材 vs 策略梯度论文 / 本笔记**
>
> | 物理含义                                 | Sutton & Barto 教材                             | 策略梯度论文 / LLM RL（本笔记）              |
> | ---------------------------------------- | ----------------------------------------------- | -------------------------------------------- |
> | 单步奖励（随机变量 / 具体值）            | $R_{t+1}$ / $r$                             | 统一记作 $r_t$                             |
> | 从第 $t$ 步起的未来回报                | $G_t = \sum_{k=t}^{T-1} \gamma^{k-t} R_{k+1}$ | $G_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_k$  |
> | **整条轨迹的总回报（即 $G_0$）** | $G_0$                                         | **$R(\tau)$**（带轨迹参数 $\tau$） |
>
> 因此本笔记里的 $R(\tau)$ 对应的正是教材里的 $G_0$，不是单步奖励。

整条轨迹的发生概率由初始状态分布、策略动作概率和环境状态转移概率连乘构成：

$$
\pi_\theta(\tau) = P(s_0) \prod_{t=0}^{T-1} \pi_\theta(a_t \mid s_t) P(s_{t+1} \mid s_t, a_t)
$$

对其取对数后连乘变连加，因为 $P(s_0)$ 与环境转移 $P(s_{t+1} \mid s_t, a_t)$ 与参数 $\theta$ 无关，求导全为 $0$，于是得到：

$$
\nabla_\theta \log \pi_\theta(\tau) = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)
$$

下面分 4 步把上式严格推进到带动作价值函数 $Q^{\pi_\theta}(s_t, a_t)$ 的策略梯度定理：

**第 1 步：利用对数导数技巧展开目标函数的梯度**

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\big[R(\tau)\nabla_\theta \log \pi_\theta(\tau)\big] = \mathbb{E}_{\tau \sim \pi_\theta}\left[\left(\sum_{k=0}^{T-1} r_k\right)\left(\sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right)\right]
$$

**第 2 步：对每个时间步** $t$**，把总奖励按“过去”和“未来”切成两段**

$$
= \sum_{t=0}^{T-1} \mathbb{E}_{\tau \sim \pi_\theta}\left[\Bigg(\underbrace{\sum_{k=0}^{t-1} r_k}_{\text{第 } t \text{ 步之前的过去奖励}} + \underbrace{\sum_{k=t}^{T-1} r_k}_{G_t\text{：从第 } t \text{ 步起的未来回报}}\Bigg)\nabla_\theta \log \pi_\theta(a_t \mid s_t)\right]
$$

**第 3 步：利用全期望公式证明“过去奖励”这一项严格等于** $0$**（因果性）**
记到第 $t$ 步状态为止的历史为 $h_t = (s_0, a_0, r_0, \dots, s_t)$。在给定 $h_t$ 的条件下，过去的奖励 $\sum_{k=0}^{t-1} r_k$ 已经发生，是与即将选择的动作 $a_t$ 无关的常数，可以提到内层期望外面：

$$
\mathbb{E}_{\tau}\left[\left(\sum_{k=0}^{t-1} r_k\right)\nabla_\theta \log \pi_\theta(a_t \mid s_t)\right] = \mathbb{E}_{h_t}\Bigg[\left(\sum_{k=0}^{t-1} r_k\right) \cdot \underbrace{\mathbb{E}_{a_t \sim \pi_\theta(\cdot \mid s_t)}\big[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\big]}_{= 0 \text{（推导见第 5 节）}}\Bigg] = \mathbf{0}
$$

因此过去奖励项消去，只剩未来回报 $G_t$：

$$
\nabla_\theta J(\theta) = \sum_{t=0}^{T-1} \mathbb{E}_{\tau \sim \pi_\theta}\Big[G_t \cdot \nabla_\theta \log \pi_\theta(a_t \mid s_t)\Big]
$$

**第 4 步：再次使用全期望公式，把随机回报** $G_t$ **变成动作价值函数** $Q^{\pi_\theta}(s_t, a_t)$
把对整条轨迹的期望拆成“外层对 $(s_t, a_t)$ 求期望 + 内层在给定 $(s_t, a_t)$ 下对后续轨迹求期望”。给定 $(s_t, a_t)$ 时，$\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ 是常数，直接提出来：

$$
\mathbb{E}_{\tau \sim \pi_\theta}\Big[G_t \cdot \nabla_\theta \log \pi_\theta(a_t \mid s_t)\Big] = \mathbb{E}_{s_t, a_t}\Big[\underbrace{\mathbb{E}_{\pi_\theta}[G_t \mid s_t, a_t]}_{\text{定义就是 } Q^{\pi_\theta}(s_t, a_t)} \cdot \nabla_\theta \log \pi_\theta(a_t \mid s_t)\Big]
$$

将 $\sum_{t=0}^{T-1}$ 收回期望内部，即得轨迹求和形式的策略梯度定理：

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T-1} Q^{\pi_\theta}(s_t, a_t)\nabla_\theta \log \pi_\theta(a_t \mid s_t)\right]
$$

> **疑点批注 1：上面这个公式是“策略梯度”还是“策略梯度的期望”？**
>
> 必须严格区分两个概念：
>
> * **目标函数的真实策略梯度** $\nabla_\theta J(\theta)$：即上面这个公式。虽然等号右边带有期望符号 $\mathbb{E}[\cdot]$，但整个式子是确定性的理论梯度值，叫**策略梯度**，不叫“策略梯度的期望”。
> * **单次采样的随机梯度估计** $\hat{g}$：实际训练无法遍历所有轨迹算期望，只能采样一条（或一批）轨迹得到随机变量 $\hat{g}$。此时才说：**“随机梯度估计** $\hat{g}$ **的期望等于真实策略梯度** $\nabla_\theta J(\theta)$**”**（即 $\mathbb{E}[\hat{g}] = \nabla_\theta J(\theta)$，这就是“无偏估计”的严格定义）。

> **疑点批注 2：**$\nabla_\theta \log \pi_\theta(\tau) = \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ **到底是怎么和** $Q^{\pi_\theta}(s_t, a_t)$ **联系起来的？**
>
> 核心桥梁就是上面第 3 步和第 4 步两次使用**全期望公式**：第 3 步利用因果性消掉与 $a_t$ 无关的过去奖励，留下从第 $t$ 步起的随机回报 $G_t$；第 4 步对给定 $(s_t, a_t)$ 后的未来轨迹取条件期望，按定义 $\mathbb{E}_{\pi_\theta}[G_t \mid s_t, a_t]$ 恰好就是 $Q^{\pi_\theta}(s_t, a_t)$。

> **疑点批注 3：第 1 步 → 第 2 步是怎么变形的？为什么第 3 步里外层的 $\sum_{t=0}^{T-1}$ 不见了，第 3 步又是怎么严格推出来的？**
>
> **1. 第 1 步 → 第 2 步（3 个代数操作）**
>
> * **乘法分配律**：将括号内的乘积展开为 $\left(\sum_{k=0}^{T-1} r_k\right)\left(\sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right) = \sum_{t=0}^{T-1}\left(\sum_{k=0}^{T-1} r_k\right)\nabla_\theta \log \pi_\theta(a_t \mid s_t)$；
> * **期望的线性性**：将有限和 $\sum_{t=0}^{T-1}$ 提到期望 $\mathbb{E}_{\tau \sim \pi_\theta}$ 外面；
> * **切分总奖励**：对每个时间步 $t$，把总奖励 $\sum_{k=0}^{T-1} r_k$ 按“过去（$k < t$）”和“未来（$k \ge t$）”一分为二，即 $\sum_{k=0}^{t-1} r_k + G_t$。
>
> **2. 为什么第 3 步第一个公式里外层 $\sum_{t=0}^{T-1}$ 不见了？**
>
> 它没有消失。按期望和求和的线性性，第 2 步的总式拆成两部分之和：
>
> $$
> \sum_{t=0}^{T-1} \mathbb{E}_{\tau \sim \pi_\theta}\!\left[\left(\sum_{k=0}^{t-1} r_k\right)\nabla_\theta \log \pi_\theta(a_t \mid s_t)\right] + \sum_{t=0}^{T-1} \mathbb{E}_{\tau \sim \pi_\theta}\!\Big[G_t \cdot \nabla_\theta \log \pi_\theta(a_t \mid s_t)\Big]
> $$
>
> 要证明前一个总和等于 $0$，只需证明**对任意一个固定的时间步 $t$**，求和号里的单一项都等于 $0$。因此第 3 步第一个公式只把固定 $t$ 的这一项单拎出来证；每一项都是 $0$，总和自然为 $0$，于是第 3 步第二个公式里外层的 $\sum_{t=0}^{T-1}$ 又回来了，只剩未来回报项。
>
> **3. 第 3 步的完整推导（固定某一个 $t$）**
>
> * **(a) 拆成两层期望（全期望公式）**：记前缀 $h_t = (s_0, a_0, r_0, \dots, s_t)$（包含 $s_t$，**不含** $a_t$），将外层期望写为 $\mathbb{E}_\tau[X] = \mathbb{E}_{h_t}\big[\mathbb{E}[X \mid h_t]\big]$；
> * **(b) 提取条件常数**：固定 $h_t$ 后，过去奖励 $\sum_{k=0}^{t-1} r_k$ 已经发生，属于 $h_t$，是与 $a_t$ 无关的常数，提到内层条件期望外面，内层剩 $\mathbb{E}\big[\nabla_\theta \log \pi_\theta(a_t \mid s_t) \mid h_t\big]$；
> * **(c) 化简并证明内层期望为 $0$**：内层条件期望可化简为单步期望 $\mathbb{E}_{a_t \sim \pi_\theta(\cdot \mid s_t)}\big[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\big]$（化简推导见下方疑点批注 5），而对任意状态 $s$ 恒有：
>
>   $$
>   \sum_a \pi_\theta(a \mid s)\,\nabla_\theta \log \pi_\theta(a \mid s) = \sum_a \nabla_\theta \pi_\theta(a \mid s) = \nabla_\theta \sum_a \pi_\theta(a \mid s) = \nabla_\theta(1) = \mathbf{0}
>   $$
>
>   （依次用到：反用 $\nabla \pi = \pi \nabla \log \pi$、梯度与有限和可交换、所有动作概率之和恒为 $1$）；
> * **(d) 结论**：$\mathbb{E}_{h_t}\!\left[\left(\sum_{k=0}^{t-1} r_k\right) \cdot 0\right] = 0$。
>
> **4. 数值验算与反例对照**
>
> 设单状态、两动作，softmax 输出 $\pi = (0.7,\; 0.3)$，对 logits 的梯度为 $\nabla_z \log \pi(a) = e_a - \pi$：
>
> * **$a = 1$（概率 $0.7$）**：$e_1 - \pi = (0.3,\; -0.3)$，加权得 $0.7 \times (0.3,\; -0.3) = (0.21,\; -0.21)$；
> * **$a = 2$（概率 $0.3$）**：$e_2 - \pi = (-0.7,\; 0.7)$，加权得 $0.3 \times (-0.7,\; 0.7) = (-0.21,\; 0.21)$；
> * **相加**：$(0.21,\; -0.21) + (-0.21,\; 0.21) = (0,\; 0)$，验证单步对数梯度期望严格为 $0$。
> * **反例（为什么未来奖励不能同样消去）**：如果奖励**依赖 $a_t$**（例如 $r = 1$ 当且仅当 $a = 1$，否则 $r = 0$），则 $\mathbb{E}[r \cdot \nabla_z \log \pi(a)] = 0.7 \times 1 \times (0.3,\; -0.3) + 0.3 \times 0 \times (-0.7,\; 0.7) = (0.21,\; -0.21) \neq 0$。因为未来奖励不再是给定 $h_t$ 后的常数，提不到内层期望外面，且依赖未来环境转移，无法化简为单步对数梯度期望。
>
> **5. 成立的边界条件**
>
> 1. **因果性**：过去奖励 $\sum_{k=0}^{t-1} r_k$ 在 $a_t$ 之前已发生，不依赖 $a_t$；
> 2. **策略马尔可夫性**：给定历史 $h_t$ 后，$a_t$ 的条件分布只由 $\pi_\theta(\cdot \mid s_t)$ 决定（LLM 的状态 $s_t = (x, y_{<t})$ 包含完整前缀，天然满足）。

> **疑点批注 4：期望的下标与括号各自代表什么？$\mathbb{E}_\tau$、$\mathbb{E}_{h_t}$ 这类省略写法和全期望公式怎么展开？为什么展开 $\mathbb{E}_{h_t}$ 后的求和符号没有对 $t$ 求和？**
>
> **1. 期望的完整结构**
>
> $$
> \mathbb{E}_{Z \sim p}\big[f(Z)\big] = \sum_z p(z)\,f(z)
> $$
>
> | 位置              | 内容                        | 作用                                                                      |
> | ----------------- | --------------------------- | ------------------------------------------------------------------------- |
> | 下标 $Z \sim p$ | 随机变量 $Z$ 及分布 $p$ | 提供**遍历范围**与**概率权重** $p(z)$（不是“被平均的值”） |
> | 括号 $[f(Z)]$   | 关于 $Z$ 的量（函数）     | **真正被平均的数值**，每个取值 $z$ 对应一个数 $f(z)$            |
>
> * **计算三步法**：看下标定变量与权重 $\to$ 看括号写每个取值对应的数 $\to$ 求“权重 $\times$ 数”之和。
> * **括号里出现其他变量时的三种情形**：① 下标变量的函数（如 $R(\tau), s_t, a_t$ 由 $\tau$ 决定，照常遍历）；② 外层已固定的条件变量（如固定 $h_t$ 后的过去奖励，视作常数）；③ 下标省略了但同属轨迹分布的随机变量（需按上下文理解为由 $\pi_\theta$ 诱导的同一分布）。
> * **数值例子（公平骰子 $Z \in \{1,\dots,6\}$，概率均 $1/6$）**：下标不变、括号改变时，期望值随之改变：$\mathbb{E}[Z] = 3.5$；$\mathbb{E}[Z^2] = \frac{1}{6}(1+4+9+16+25+36) = \frac{91}{6} \approx 15.17 \neq (\mathbb{E}[Z])^2 = 12.25$（非线性函数不可拆）；$\mathbb{E}[\mathbf{1}[Z \ge 5]] = \frac{2}{6} = \frac{1}{3}$。
>
> **2. 省略写法的完整含义**
>
> * $\mathbb{E}_\tau[X]$：即 $\mathbb{E}_{\tau \sim \pi_\theta}[X]$，按轨迹概率 $\pi_\theta(\tau)$ 遍历所有轨迹加权平均；
> * $\mathbb{E}_{h_t}[f(h_t)]$：对前缀 $h_t$ 的边缘分布求加权平均，其中 $p(h_t)$ 由 $\pi_\theta(\tau)$ 对第 $t$ 步之后的所有部分边缘化得到：
>
>   $$
>   p(h_t) = P(s_0)\prod_{k=0}^{t-1} \pi_\theta(a_k \mid s_k)\,P(s_{k+1} \mid s_k, a_k)
>   $$
> * $\mathbb{E}[X \mid h_t]$：条件期望，**固定** $h_t$ 为某个具体前缀后，对剩余随机性求平均。它是 $h_t$ 的一个**函数**，而不是单个常数。
>
> **3. 全期望公式的严格展开**
>
> 由联合概率分解 $\pi_\theta(\tau) = p(h_t) \cdot p(\tau \mid h_t)$，把对所有轨迹的求和按前缀 $h_t$ 分组：
>
> $$
> \mathbb{E}_\tau[X] = \sum_\tau \pi_\theta(\tau)\,X(\tau) = \sum_{h_t} p(h_t)\underbrace{\sum_{\tau\text{ 以 }h_t\text{ 开头}} p(\tau \mid h_t)\,X(\tau)}_{=\;\mathbb{E}[X \mid h_t]} = \mathbb{E}_{h_t}\big[\,\mathbb{E}[X \mid h_t]\,\big]
> $$
>
> 本质就是“先把轨迹按前缀分组、组内求平均，再按前缀概率求组间平均”。
>
> **4. 为什么 $\mathbb{E}_{h_t}$ 展开后的求和符号里没有对 $t$ 求和？**
>
> 这是两类完全不同的求和，二者是**嵌套关系**而非同一个求和：
>
> | 求和                                                         | 遍历的对象                                 | $t$ 的角色                                                                                                  |
> | ------------------------------------------------------------ | ------------------------------------------ | ------------------------------------------------------------------------------------------------------------- |
> | 外层 $\sum_{t=0}^{T-1}$                                    | 时间步                                     | 求和哑变量，取遍 $0, \dots, T-1$                                                                            |
> | 内层 $\mathbb{E}_{h_t}[f(h_t)] = \sum_{h_t} p(h_t) f(h_t)$ | 固定该 $t$ 时前缀 $h_t$ 的所有可能取值 | **固定常数**，只决定前缀长度、取值空间大小与 $p(h_t)$ 中 $\prod_{k<t}$ 的上界（连乘哑变量是 $k$） |
>
> 完整结构为 $\sum_{t=0}^{T-1}\mathbb{E}_{h_t}[\cdots]$：外层每取定一个 $t$，内层就针对这个固定的 $t$ 遍历该步所有可能的前缀 $h_t$。

> **疑点批注 5：为什么第 3 步内层期望没有写成条件期望 $\mathbb{E}[\cdot \mid h_t]$，而是写成了 $\mathbb{E}_{a_t \sim \pi_\theta(\cdot \mid s_t)}[\cdot]$？**
>
> 严格写法确实是 $\mathbb{E}\big[\nabla_\theta \log \pi_\theta(a_t \mid s_t) \mid h_t\big]$，正文省略了一步边缘化化简：
>
> 1. 固定前缀 $h_t = (s_0, a_0, r_0, \dots, s_t)$ 后，尚未发生的未来轨迹记为 $F_t = (a_t,\; \text{其余})$（“其余”指 $r_t, s_{t+1}, a_{t+1}, \dots$）。
> 2. 由策略马尔可夫性（给定 $h_t$ 时 $a_t$ 的条件分布只由 $s_t$ 决定），未来轨迹的条件概率可分解为：
>
>    $$
>    p(F_t \mid h_t) = \pi_\theta(a_t \mid s_t) \cdot p(\text{其余} \mid h_t, a_t)
>    $$
> 3. 被平均量 $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ 在固定 $s_t \in h_t$ 后**只依赖 $a_t$**、不含“其余”，把“其余”全部边缘化求和（条件概率总和恒为 $1$）：
>
>    $$
>    \mathbb{E}\big[\nabla_\theta \log \pi_\theta(a_t \mid s_t) \mid h_t\big] = \sum_{a_t} \pi_\theta(a_t \mid s_t)\,\nabla_\theta \log \pi_\theta(a_t \mid s_t)\underbrace{\sum_{\text{其余}} p(\text{其余} \mid h_t, a_t)}_{=\;1} = \mathbb{E}_{a_t \sim \pi_\theta(\cdot \mid s_t)}\big[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\big]
>    $$
>
> 条件 $h_t$ 并没有丢：它通过 $s_t$ 出现在权重 $\pi_\theta(\cdot \mid s_t)$ 里，而过去奖励已作为条件常数提到外层。
>
> **对比第 4 步**：第 4 步保留了条件期望 $\mathbb{E}_{\pi_\theta}[G_t \mid s_t, a_t]$，因为 $G_t = \sum_{k=t}^{T-1} r_k$ 依赖整个未来的环境转移和后续动作，“其余”无法边缘化为 $1$，不能继续化简成单步期望。

> **疑点批注 6：第 4 步把外层 $\sum_{t=0}^{T-1}$ 收回期望内部时，为什么期望下标从 $(s_t, a_t)$ 变成了 $\tau$？（完整数学推导）**
>
> **0. 前提**：一条轨迹是长向量 $\tau = (s_0, a_0, s_1, a_1, \dots, s_{T-1}, a_{T-1})$，$(s_t, a_t)$ 是它的第 $t$ 组分量。给定 $\tau$ 后 $(s_t, a_t)$ 即确定，可写成函数 $s_t(\tau), a_t(\tau)$；因此任何只依赖 $(s_t, a_t)$ 的量也都是 $\tau$ 的函数。
>
> **1. 核心引理（边缘化等价）**
>
> 设 $(X, Y)$ 的联合分布为 $p(x, y)$，函数 $f$ **只依赖 $x$**。对内层 $\sum_y$ 而言 $f(x)$ 是常数，直接提出来，再用边缘概率定义 $\sum_y p(x, y) = p(x)$：
>
> $$
> \mathbb{E}_{(X, Y)}[f(X)] = \sum_x \sum_y p(x, y)\,f(x) = \sum_x f(x)\underbrace{\sum_y p(x, y)}_{=\;p(x)} = \sum_x p(x)\,f(x) = \mathbb{E}_X[f(X)]
> $$
>
> 结论：被平均的量只依赖一部分变量时，对全部变量取期望，严格等于对这部分变量的边缘分布取期望。
>
> **2. 应用到轨迹（固定某一个 $t$）**
>
> 令 $f_t(s, a) = Q^{\pi_\theta}(s, a)\,\nabla_\theta \log \pi_\theta(a \mid s)$。把引理中的 $X$ 取为 $(s_t, a_t)$、$Y$ 取为“$\tau$ 的其余所有分量”，记第 $t$ 步的边缘分布为 $P_t(s, a) := \Pr(s_t = s,\; a_t = a)$：
>
> $$
> \mathbb{E}_{\tau \sim \pi_\theta}\big[f_t(s_t, a_t)\big] = \sum_\tau \pi_\theta(\tau)\,f_t\big(s_t(\tau), a_t(\tau)\big) = \sum_{s, a} f_t(s, a)\underbrace{\sum_{\text{其余分量}} \pi_\theta(\tau)\Big|_{s_t = s,\; a_t = a}}_{=\;P_t(s, a)} = \sum_{s, a} P_t(s, a)\,f_t(s, a) = \mathbb{E}_{(s_t, a_t) \sim P_t}\big[f_t(s_t, a_t)\big]
> $$
>
> 第 4 步里的 $\mathbb{E}_{s_t, a_t}$ 严格写出来就是 $\mathbb{E}_{(s_t, a_t) \sim P_t}$，它与 $\mathbb{E}_{\tau \sim \pi_\theta}$ 只是同一个求和的两种分组方式，数值完全相同。
>
> **3. 为什么要换回 $\tau$ 才能合并 $\sum_{t=0}^{T-1}$**
>
> 第 4 步汇总各个时间步时，手里是：
>
> $$
> \nabla_\theta J(\theta) = \sum_{t=0}^{T-1} \mathbb{E}_{(s_t, a_t) \sim P_t}\big[f_t(s_t, a_t)\big] = \sum_{t=0}^{T-1} \sum_{s, a} P_t(s, a)\,f_t(s, a)
> $$
>
> 因为权重 $P_t(s, a)$ **依赖 $t$**（不同时间步的状态分布不同），不存在一个公共权重 $P$ 可以提到 $\sum_t$ 外面，不能直接把 $\sum_t$ 塞进 $\mathbb{E}_{s_t, a_t}$。
> 反向使用第 2 步的等式把每一项改写回对 $\tau$ 的期望后，每一项的权重都统一为**不依赖 $t$** 的 $\pi_\theta(\tau)$。此时交换有限和顺序 $\sum_t \sum_\tau = \sum_\tau \sum_t$ 并提出 $\pi_\theta(\tau)$：
>
> $$
> \sum_{t=0}^{T-1} \sum_\tau \pi_\theta(\tau)\,f_t\big(s_t(\tau), a_t(\tau)\big) = \sum_\tau \pi_\theta(\tau)\sum_{t=0}^{T-1} f_t\big(s_t(\tau), a_t(\tau)\big) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T-1} Q^{\pi_\theta}(s_t, a_t)\nabla_\theta \log \pi_\theta(a_t \mid s_t)\right]
> $$
>
> **4. 与第 3 节的联系**：第 3 节在平稳情形（$f_t = f$）下走的是另一条合并路线——不回到 $\tau$，而是交换 $\sum_t$ 与 $\sum_{s, a}$，把 $\sum_t P_t(s, a)$ 合并为期望访问次数 $\eta$ 再归一化为 $d^{\pi_\theta}$。两条路线都在解决同一个问题：**各项权重 $P_t$ 随 $t$ 不同，必须先统一公共权重才能合并求和**。
>
> **5. 判断期望下标变换是否合法的通用准则**：
>
> 1. 被平均的量只依赖哪些变量？
> 2. 新旧两个下标给出的分布在这些变量上的边缘分布是否一致？一致即可互换（只是重新分组求和），不一致即错。

> **疑点批注 7：$(s_t, a_t)$ 不是在时间步 $t$ 定了之后就确定了吗？为什么还会有随 $t$ 变化的分布 $P_t$？**
>
> 这里必须区分**固定时间步 $t$** 与 **固定一条具体轨迹 $\tau$**：
>
> * **固定一条具体轨迹 $\tau$**（已经采样出具体结果）：此时每个 $t$ 的 $(s_t, a_t)$ 才是确定的具体值；
> * **只固定 $t$、不固定 $\tau$**（求期望时）：$(s_t, a_t)$ 依然是**随机变量**。固定 $t$ 只是指定“看第几步”，并没有指定这一步实际走到了哪里（类比连续抛 $T$ 次硬币：固定 $t = 3$ 只是指“看第 3 次的结果”，第 3 次依然可能是正也可能是反）。
>
> **为什么 $P_t(s, a) := \Pr(s_t = s,\; a_t = a)$ 会随 $t$ 改变：**
>
> * **$t = 0$ 时**：只由初始状态分布与策略决定：
>
>   $$
>   P_0(s, a) = P(s_0 = s)\,\pi_\theta(a \mid s)
>   $$
> * **$t = 1$ 时**：$s_1$ 是从 $(s_0, a_0)$ 经过一步环境转移得到的，边缘状态分布更新为：
>
>   $$
>   P(s_1 = s) = \sum_{s_0, a_0} P(s_0)\,\pi_\theta(a_0 \mid s_0)\,P(s \mid s_0, a_0), \qquad P_1(s, a) = P(s_1 = s)\,\pi_\theta(a \mid s)
>   $$
>
> 通常 $P(s_1 = s) \neq P(s_0 = s)$，往后每走一步状态分布都经转移更新，因此 $P_0, P_1, \dots, P_{T-1}$ 一般是 $T$ 个不同的分布。
>
> **LLM 里的直观对照**：$t = 0$ 时 $s_0$ 是长度为 $L$ 的原始 prompt $x$，$a_0$ 是生成的第 1 个 token；$t = 1$ 时 $s_1 = (x, y_1)$ 是长度为 $L + 1$ 的前缀，$a_1$ 是生成的第 2 个 token。$P_0$ 与 $P_1$ 分布在长度不同的序列集合上，支撑集甚至完全不重叠，自然是不同的分布。

## 3. 策略梯度定理的两种等价写法：轨迹求和 vs 状态访问分布

教科书（如 Sutton & Barto）中常见另一种“按状态和动作取期望”的写法，它与第 2 节的轨迹求和形式在数学上**完全等价**，只差一步交换求和顺序：

1. **利用期望线性性把** $\sum_t$ **提到外面**：

   $$
   \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T-1} Q^{\pi_\theta}(s_t, a_t)\nabla_\theta \log \pi_\theta(a_t \mid s_t)\right] = \sum_{t=0}^{T-1} \mathbb{E}_{s_t \sim P_t,\; a_t \sim \pi_\theta}\Big[Q^{\pi_\theta}(s_t, a_t)\nabla_\theta \log \pi_\theta(a_t \mid s_t)\Big]
   $$
2. **按概率定义展开期望**（记 $P(s_t = s)$ 为第 $t$ 步恰好访问状态 $s$ 的概率）：

   $$
   = \sum_{t=0}^{T-1} \sum_s P(s_t = s) \sum_a \pi_\theta(a \mid s) Q^{\pi_\theta}(s, a) \nabla_\theta \log \pi_\theta(a \mid s)
   $$
3. **交换** $\sum_t$ **和** $\sum_s$ **的顺序**：

   $$
   = \sum_s \underbrace{\left(\sum_{t=0}^{T-1} P(s_t = s)\right)}_{\eta(s)\text{：状态 } s \text{ 的期望访问次数}} \sum_a \pi_\theta(a \mid s) Q^{\pi_\theta}(s, a) \nabla_\theta \log \pi_\theta(a \mid s)
   $$
4. **把** $\eta(s)$ **归一化为概率分布**：
   记总和 $Z = \sum_s \eta(s) = \sum_{t=0}^{T-1} \sum_s P(s_t = s) = T$（轨迹长度随机时为平均长度 $\mathbb{E}[T]$），定义归一化状态访问分布 $d^{\pi_\theta}(s) = \frac{\eta(s)}{Z}$（满足非负且 $\sum_s d^{\pi_\theta}(s) = 1$）。按期望定义 $\mathbb{E}_{s \sim d^{\pi_\theta}}[f(s)] = \sum_s d^{\pi_\theta}(s) f(s)$，上式直接改写为：

   $$
   = Z \cdot \mathbb{E}_{s \sim d^{\pi_\theta},\; a \sim \pi_\theta}\Big[Q^{\pi_\theta}(s, a)\nabla_\theta \log \pi_\theta(a \mid s)\Big]
   $$

这就是教科书上用正比符号 $\propto$ 写状态分布形式的原因（省略了与 $\theta$ 无关的常数 $Z$；若带折扣因子 $\gamma < 1$，轨迹求和每一步多乘 $\gamma^t$，对应的则是折扣访问分布 $d^{\pi_\theta}(s) = (1-\gamma)\sum_{t=0}^\infty \gamma^t P(s_t = s)$）。

**2 步二状态数值例子（直观理解** $d^{\pi_\theta}(s)$**）**：
设只有两个状态 $A, B$，每条轨迹固定走 $T = 2$ 步：

* 第 0 步：$P(s_0=A)=1.0,\; P(s_0=B)=0.0$；
* 第 1 步：$P(s_1=A)=0.4,\; P(s_1=B)=0.6$。
* 汇总期望访问次数：$\eta(A) = 1.0 + 0.4 = 1.4$，$\eta(B) = 0.0 + 0.6 = 0.6$，总和 $Z = 2.0$。
* 除以 $Z=2$ 得到归一化访问分布：$d^{\pi_\theta}(A) = 0.7,\; d^{\pi_\theta}(B) = 0.3$。物理含义：**在整条轨迹里随机抽一个时间步，有 70% 概率落在** $A$**，30% 概率落在** $B$。

**为什么工程代码和论文都用“对** $T$ **步求和”而不是** $s \sim d^{\pi_\theta}$**？**
因为工程上无法直接凭空从 $d^{\pi_\theta}(s)$ 采样单个状态 $s$，唯一能逼近 $s \sim d^{\pi_\theta}$ 的方式就是让策略跑完一条轨迹 $\tau$，把轨迹经过的所有 $T$ 步（LLM 中即生成的 $T$ 个 token）全部算一遍梯度并加总。

> **疑点批注 1：第 3 节第 1 步 $\to$ 第 2 步中，为什么 $(s_t, a_t)$ 变成了 $(s, a)$？**
>
> 这不是随手改记号，而是**离散随机变量期望的严格定义**本身做的形式转换：
>
> 1. **期望定义（随机变量名 $X \to$ 遍历空间的求和哑变量 $x$）**：
>    设离散随机变量 $X : \Omega \to \mathcal{X}$（函数记号含义：输入样本空间 $\Omega$ 中的一条轨迹 $\tau$，输出落在取值空间 $\mathcal{X}$ 中的值；具体映射规则写作 $\tau \mapsto s_t(\tau)$），确定性函数 $h : \mathcal{X} \to \mathbb{R}$，则：
>
>    $$
>    \mathbb{E}_{X}\big[h(X)\big] := \sum_{x \in \mathcal{X}} P(X = x)\,h(x)
>    $$
>
>    左边括号内是**随机变量名 $X$**（轨迹 $\tau$ 未固定，结果随机）；右边展开后引入遍历 $\mathcal{X}$ 的**求和哑变量 $x$**（被 $\sum_{x \in \mathcal{X}}$ 逐一固定为具体元素），从而将“随机变量 $h(X)$”转换为“具体点上的确定数值 $h(x)$”。
> 2. **三步套用到第 3 节（固定时间步 $t$，令 $h(s, a) := Q^{\pi_\theta}(s, a)\,\nabla_\theta \log \pi_\theta(a \mid s)$）**：
>
>    * 套用期望定义：$\mathbb{E}_{(s_t, a_t)}\big[h(s_t, a_t)\big] = \sum_{s \in \mathcal{S}}\sum_{a \in \mathcal{A}} P(s_t = s,\; a_t = a)\,h(s, a)$；
>    * 条件概率分解（由平稳策略定义 $P(a_t = a \mid s_t = s) = \pi_\theta(a \mid s)$）：$P(s_t = s,\; a_t = a) = P(s_t = s)\,\pi_\theta(a \mid s)$；
>    * 将与 $a$ 无关的 $P(s_t = s)$ 提到 $\sum_a$ 外面：$\sum_{s \in \mathcal{S}} P(s_t = s)\sum_{a \in \mathcal{A}} \pi_\theta(a \mid s)\,Q^{\pi_\theta}(s, a)\,\nabla_\theta \log \pi_\theta(a \mid s)$。
> 3. **为什么求和哑变量写成 $s, a$ 而不带下标 $t$？**
>
>    * **避免与随机变量重名**：在 $P(s_t = s)$ 中，等号左边是随机变量 $s_t$，右边是取值哑变量 $s$，重名会写出无意义的 $P(s_t = s_t)$；
>    * **避免第 3 步交换求和顺序时的作用域冲突**：第 3 步要把 $\sum_{t=0}^{T-1}\sum_{s \in \mathcal{S}}$ 交换成 $\sum_{s \in \mathcal{S}}\sum_{t=0}^{T-1}$。若哑变量带 $t$（写成 $s_t$），提到外层后 $\sum_{s_t \in \mathcal{S}}\sum_{t=0}^{T-1}$ 会引用内层才定义的 $t$，语法非法。统一记为不含 $t$ 的 $(s, a)$ 后，整个内层 $\sum_a \pi_\theta(a \mid s)\,h(s, a)$ 完全不含 $t$，才能合法分离出 $\sum_{t=0}^{T-1} P(s_t = s)$。
> 4. **实用判据**：判断一个符号在当前位置是随机变量还是具体遍历值，可以看它是否落在遍历其取值空间的求和号（$\sum_{s \in \mathcal{S}}$）作用域内；但要注意，第 1 步到第 2 步不仅是给哑变量起名，而是通过按定义展开期望把随机变量转换成了具体点上的确定值。
>
> **精确边界条件（函数本身是否依赖 $t$）**：
>
> * 上述展开里 $Q^{\pi_\theta}(\cdot, \cdot)$ 不带下标 $t$，成立的前提是**平稳 MDP**（环境规则不随时间变化且无硬性步数截断）。
> * **例外（有限期截断 Finite-Horizon）**：如果任务强制在第 $T=10$ 步结束，且状态 $s$ 里**不包含当前步数信息**，那么第 1 步到达 $s$（还剩 9 步）和第 9 步到达 $s$（只剩 1 步）的未来价值不同，此时函数规则本身依赖时间步，严谨应记为 $Q_t^\pi(s, a)$（或把步数 $t$ 拼进状态 $s$ 以恢复平稳性）。
> * **LLM 天然满足平稳性**：LLM 的状态 $s_t$ 是完整上下文 token 序列，序列长度本身就隐含了时间步 $t$，不同步不会撞到同一个状态。

> **疑点批注 2：为什么期望下标变成了** $s \sim d^{\pi_\theta}$**？**$d^{\pi_\theta}(s)$ **是每个时间步的归一化分布吗？**
>
> 不是单个时间步的分布，而是**把所有时间步的状态分布** $P(s_t = s)$ **加总得到期望访问次数** $\eta(s)$ **后，再除以总访问次数** $Z$ **归一化出来的整条轨迹状态访问分布**。正是因为把 $\sum_t P(s_t=s)$ 合并并归一化成了 $d^{\pi_\theta}(s)$，外层才自然改写成 $\mathbb{E}_{s \sim d^{\pi_\theta}}[\cdot]$。

> **疑点批注 3：上面那句“跑完一条轨迹把 $T$ 步全部算一遍梯度并加总”在讲什么，怎么又提到梯度了？**
>
> 第 3 节整一节等号左边算的始终是**策略梯度 $\nabla_\theta J(\theta)$**，只是把它写成了两种等价形式：
>
> * **形式 A（轨迹求和，$\mathbb{E}_{\tau \sim \pi_\theta}[\sum_{t=0}^{T-1} \cdots]$）**：工程实现用。
> * **形式 B（状态访问分布，$Z \cdot \mathbb{E}_{s \sim d^{\pi_\theta},\; a \sim \pi_\theta}[\cdots]$）**：理论分析 / 教科书定理用。
>
> 实际训练无法精确算期望，必须靠采样估计梯度 $\nabla_\theta J(\theta)$：如果照形式 B 写代码，手里没有 $d^{\pi_\theta}(s)$ 的显式概率表（LLM 中可能前缀是指数级的，且策略更新后 $d^{\pi_\theta}$ 随即改变），无法凭空调用 `sample_from_d()` 抽单个状态；工程上唯一的办法是按形式 A 让 $\pi_\theta$ 跑完完整轨迹 $\tau$（其经过的状态频率天然服从 $d^{\pi_\theta}$），把所有 $T$ 个生成 token 的 `-advantage * logprob` 加总成标量 `loss`，调一次 `loss.backward()` 算出 $\sum_{t=0}^{T-1} A_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$。

> **疑点批注 4：轨迹长度 $T$ 随机时，为什么 $Z = \sum_s \eta(s) = \mathbb{E}[T]$？状态访问分布 $d^{\pi_\theta}(s)$ 的物理意义是什么？**
>
> **1. 为什么 $Z = \mathbb{E}[T]$（两种等价证明）**
>
> * **计数视角（最直接）**：记单条轨迹访问状态 $s$ 的次数为 $N(s)$。每走一步必访问一个状态，故 $\sum_s N(s) = T$；两边取期望立刻得 $Z = \sum_s \eta(s) = \sum_s \mathbb{E}[N(s)] = \mathbb{E}[\sum_s N(s)] = \mathbb{E}[T]$。
> * **尾概率求和推导（指示随机变量视角）**：当 $T$ 随机时，第 $t$ 步轨迹可能已结束（$t \ge T$）或仍在运行（$t < T$），于是 $\eta(s) = \sum_{t=0}^{\infty} P(s_t = s,\; t < T)$。对所有非终止状态 $s$ 求和并交换顺序（各项非负）：
>
>   $$
>   Z = \sum_s \eta(s) = \sum_{t=0}^{\infty} \underbrace{\sum_s P(s_t = s,\; t < T)}_{=\; P(t < T)} = \sum_{t=0}^{\infty} P(t < T)
>   $$
>
>   引入**指示随机变量** $\mathbf{1}[t < T]$（条件为真取 $1$，为假取 $0$；这里时间步 $t$ 是固定常数，轨迹长度 $T$ 是随机变量）。对任意非负整数 $T$，满足 $t < T$ 的非负整数恰好是 $t = 0, \dots, T-1$ 共 $T$ 个，故恒有 $T = \sum_{t=0}^{\infty} \mathbf{1}[t < T]$。两边取期望，并利用 $\mathbb{E}[\mathbf{1}[t < T]] = P(t < T)$，得 $\mathbb{E}[T] = \sum_{t=0}^{\infty} P(t < T) = Z$。
> * **为什么 $\mathbb{E}[\mathbf{1}[t < T]] = P(t < T)$（按期望定义展开）**：
>
>   * 按指示变量自身的两个取值 $\{1, 0\}$ 展开：$P(t < T) \cdot 1 + (1 - P(t < T)) \cdot 0 = P(t < T)$；
>   * 按底层随机变量 $T$ 的取值 $k$ 展开：$\sum_{k=0}^{\infty} P(T = k)\,\mathbf{1}[t < k] = \sum_{k > t} P(T = k) \cdot 1 + \sum_{k \le t} P(T = k) \cdot 0 = P(t < T)$。
> * **数值验算**：设 $T \in \{1, 2, 3\}$，概率为 $0.4,\; 0.5,\; 0.1$，直接算 $\mathbb{E}[T] = 0.4\times 1 + 0.5\times 2 + 0.1\times 3 = 1.7$。按尾概率展开：
>
>   * $t = 0$：$P(0 < T) = 0.4 + 0.5 + 0.1 = 1.0$；
>   * $t = 1$：$\mathbb{E}[\mathbf{1}[1 < T]] = 0.4\times 0 + 0.5\times 1 + 0.1\times 1 = 0.6$；
>   * $t = 2$：$\mathbb{E}[\mathbf{1}[2 < T]] = 0.4\times 0 + 0.5\times 0 + 0.1\times 1 = 0.1$；
>   * 三项相加：$1.0 + 0.6 + 0.1 = 1.7 = \mathbb{E}[T]$。
>
> **2. 状态访问分布 $d^{\pi_\theta}(s)$ 的物理意义**
>
> * **准确含义是时间占比**：$d^{\pi_\theta}(s) = \frac{\eta(s)}{\mathbb{E}[T]}$ 表示“在大量轨迹的所有时间步里随机抽一个时间步，落在状态 $s$ 的概率”（平均访问次数占总平均步数的比例）。
> * **反例区分（不是“一条轨迹中至少出现过一次 $s$ 的概率”）**：设固定 $T = 2$，$P(s_0 = A) = 1$，第 1 步 $P(s_1 = A) = 0.5,\; P(s_1 = B) = 0.5$。则“轨迹中出现过 $A$ 的概率”为 $100\%$，但 $d^{\pi_\theta}(A) = \frac{1 + 0.5}{2} = 75\%$、$d^{\pi_\theta}(B) = 25\%$。
> * **在策略梯度中的作用**：$d^{\pi_\theta}(s)$ 决定各状态在梯度更新里的权重；策略几乎走不到的状态（$d^{\pi_\theta}(s) \approx 0$）即使 $Q$ 很高，对当前策略梯度的贡献也几乎为 $0$。

> **疑点批注 5：带折扣因子 $\gamma < 1$ 时，“轨迹求和每一步多乘 $\gamma^t$”发生在哪里？**
>
> 发生在第 2 节第 3 步 $\to$ 第 4 步之间——把按第 $0$ 步折现的剩余回报改写为以第 $t$ 步为起点的 $G_t$ 时**提取公因式 $\gamma^t$** 出来的：
>
> 1. 带折扣的总回报为 $R(\tau) = \sum_{k=0}^{\infty} \gamma^k r_k$；
> 2. 经第 2 节第 1~3 步展开并用因果性消去过去项 $\sum_{k=0}^{t-1} \gamma^k r_k$，剩下：
>
>    $$
>    \nabla_\theta J(\theta) = \sum_{t=0}^{\infty} \mathbb{E}_{\tau \sim \pi_\theta}\!\left[\left(\sum_{k=t}^{\infty} \gamma^k r_k\right) \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right]
>    $$
> 3. **提取 $\gamma^t$**：$G_t$ 的定义以第 $t$ 步为起点折现（$G_t := \sum_{k=t}^{\infty} \gamma^{k-t} r_k$，第 $t$ 步不打折），而括号里是以第 $0$ 步为起点折现（指数为 $k$），提出公因式 $\gamma^t$ 即对齐：
>
>    $$
>    \sum_{k=t}^{\infty} \gamma^k r_k = \mathbf{\gamma^t} \sum_{k=t}^{\infty} \gamma^{k-t} r_k = \mathbf{\gamma^t \, G_t}
>    $$
> 4. 经第 4 步全期望引入 $Q^{\pi_\theta}(s_t, a_t)$：$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\!\left[\sum_{t=0}^{\infty} \mathbf{\gamma^t}\, Q^{\pi_\theta}(s_t, a_t)\,\nabla_\theta \log \pi_\theta(a_t \mid s_t)\right]$。
> 5. 接回第 3 节交换 $\sum_t$ 与 $\sum_s$，求和权重变为 $\sum_{t=0}^{\infty} \gamma^t P(s_t = s)$；由等比级数求和得归一化常数 $Z = \sum_s \sum_{t=0}^{\infty} \gamma^t P(s_t = s) = \sum_{t=0}^{\infty} \gamma^t \cdot 1 = \frac{1}{1-\gamma}$，除以 $Z$ 即乘 $(1-\gamma)$，得折扣状态访问分布 $d^{\pi_\theta}(s) = (1 - \gamma)\sum_{t=0}^{\infty} \gamma^t P(s_t = s)$。
>
> *(工程补充：LLM RL 通常取 $\gamma = 1$，故 $\gamma^t \equiv 1$；即便在 $\gamma < 1$ 的控制任务代码里，PPO/A2C 实现也常省略外层 $\gamma^t$，只在计算 $G_t$ / GAE 时保留 $\gamma$，避免后期时间步的梯度被过度衰减。)*

## 4. 从理论 $Q^{\pi_\theta}$ 到实际估计：REINFORCE、LLM 结果奖励与 Actor-Critic

理论公式里的真实 $Q^{\pi_\theta}(s_t, a_t)$ 在训练中不可直接获得，不同算法的核心差异在于**用什么来估计它**：

>  我理一下，不同算法就是用不同的手段估计Q，，蒙特卡洛直接采样，ppo用critic网络估计V，并且由于减去一个基线可以无偏估计且降低方差，所以估计A=Q-V,用时序差分或者GAE将A转化为r+V‘-V估计。

1. **原始 REINFORCE（蒙特卡洛估计）**：跑完一整条轨迹，直接用实际拿到的完整折扣回报 $G_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_k$ 替代 $Q^{\pi_\theta}(s_t, a_t)$。由于 $\mathbb{E}[G_t \mid s_t, a_t] = Q^{\pi_\theta}(s_t, a_t)$，该估计无偏，但单条轨迹方差高。
2. **Actor-Critic（A2C / PPO）**：引入 Critic 网络拟合价值函数降低方差。因为 LLM 词表高达数万维，直接拟合 $Q_w(s_t, a_t)$ 代价过高，工程主流是用 Critic 只拟合**标量的状态价值函数** $V_\phi(s_t)$，再通过 TD 误差 $\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$（或其多步加权 **GAE**）估计优势函数 $A(s_t, a_t) = Q(s_t, a_t) - V(s_t)$。
3. **LLM 结果奖励（Outcome Reward）下的退化**：

> **疑点批注 3：为什么 LLM RL 的推导里经常直接拿最终奖励** $R(x)$ **替代** $Q^{\pi_\theta}$ **或蒙特卡洛回报** $G_t$**？**
>
> 这不是拿单步奖励硬凑动作价值函数，而是 LLM 结果奖励设定下发生的精确退化：
>
> * 折扣因子通常取 $\gamma = 1$（不打折）；
> * 中间生成每个 token 时没有过程奖励（$r_0 = r_1 = \dots = r_{T-2} = 0$），只在整条回复结束时给一个终局奖励 $r_{T-1} = R(\tau)$。
>
> 代入蒙特卡洛回报公式：
>
> $$
> G_t = \sum_{k=t}^{T-1} 1^{k-t} r_k = 0 + \dots + 0 + r_{T-1} = R(\tau)
> $$
>
> 因此在这种设定下，**每一步的蒙特卡洛回报** $G_t$ **恰好等于整条轨迹的终局奖励** $R(\tau)$。如果把整条回复 $x$ 整体看作单步 Bandit 动作，公式形式也完全重合。
>
> **划清“稀疏奖励”起作用的位置**：
>
> * **第 2 节策略梯度定理推导完全没用到稀疏奖励**（稠密奖励与稀疏奖励均成立）；
> * 稀疏结果奖励真正起作用就在**本节落地阶段**：① 让原本随时间步变化的 $G_t$ 退化为全序列共享的同一个标量 $R(\tau)$（这也是后续 GRPO 把同一个标量优势 $A_i$ 广播给整条回答所有 token 的数学依据）；② 中间步 $r_t = 0$ 使 Critic 的单步 TD 目标 $y_t = 0 + V_\phi(s_{t+1})$ 缺乏真实即时反馈、只能从最后一个 token 一步步自举往前传，效率低且显存翻倍，构成 GRPO 直接移除 Critic 的工程动机。

## 5. Baseline（基线）：为什么能降方差且严格无偏？

直接使用原始回报 $R(x)$（或 $G_t$）做梯度估计时方差极大。标准做法是减去一个**不依赖于当前具体动作** $x$ 的基线 $b$（常数或只与当前状态/prompt 有关）：

$$
g_{\text{base}} = \mathbb{E}_{x \sim p_\theta}\big[(R(x) - b) \cdot \nabla_\theta \log p_\theta(x)\big]
$$

> **疑点批注：第 5 节把策略写成 $p_\theta$、动作写成 $x$，和前面 $\pi_\theta(a_t \mid s_t)$ 是什么关系？**
>
> 这是为了与第 1 章（`01_loss_functions_notes.md`）及第 5.3 节 GRPO 对齐的简写，它同时兼容**两种粒度**（均满足 $\sum_x p_\theta(x) = 1$，因此 5.1 节的无偏证明对两者一字不差）：
>
> | 粒度                                    | $x$                                                         | $p_\theta(x)$                                                              | $R(x)$                                | 基线 $b$ 的条件                                             |
> | --------------------------------------- | ------------------------------------------------------------- | ---------------------------------------------------------------------------- | --------------------------------------- | ------------------------------------------------------------- |
> | **单步视角**                      | 固定 $s_t$ 后的单步动作 $a_t$                             | 单步策略 $\pi_\theta(a_t \mid s_t)$                                        | $Q^{\pi_\theta}(s_t, a_t)$ 或 $G_t$ | 只依赖 $s_t$，与 $a_t$ 无关（如 $V^{\pi_\theta}(s_t)$） |
> | **整条回答视角（Bandit / GRPO）** | 给定 prompt $s_0$ 后的整条回答 $y$（即整条轨迹 $\tau$） | 整条回答的概率 $\pi_\theta(y \mid s_0) = \prod_t \pi_\theta(a_t \mid s_t)$ | 终局总奖励 $R(\tau)$                  | 只依赖 prompt $s_0$，与具体回答 $y$ 无关                  |

### 5.1 为什么严格无偏？（4 行证明）

把上式按线性拆开：

$$
g_{\text{base}} = \mathbb{E}_{x \sim p_\theta}\big[R(x)\nabla_\theta \log p_\theta(x)\big] - b \cdot \underbrace{\mathbb{E}_{x \sim p_\theta}\big[\nabla_\theta \log p_\theta(x)\big]}_{\text{验证此项为 } 0}
$$

利用对数导数技巧 $\nabla_\theta \log p_\theta(x) = \frac{\nabla_\theta p_\theta(x)}{p_\theta(x)}$ 展开后一项：

$$
\mathbb{E}_{x \sim p_\theta}\big[\nabla_\theta \log p_\theta(x)\big] = \sum_x p_\theta(x) \cdot \frac{\nabla_\theta p_\theta(x)}{p_\theta(x)} = \sum_x \nabla_\theta p_\theta(x) = \nabla_\theta \left(\sum_x p_\theta(x)\right) = \nabla_\theta(1) = \mathbf{0}
$$

因为所有动作的概率总和恒等于 $1$，对常数 $1$ 求梯度必然为 $0$。无论 $b$ 取何值，减掉它都不改变梯度的数学期望，严格无偏。

**唯一边界条件**：$b$ 必须与当前动作 $x$ 无关，才能把它从 $\sum_x$ 的求和号外面提出来；若 $b$ 依赖 $x$，提不出去，就不再保证无偏。

### 5.2 为什么能大幅降方差？（严格数值验算）

直觉上，如果所有回答的奖励都是大正数（例如平庸回答得 99 分，优秀回答得 101 分），不减基线时模型会对两边都施加近 100 倍的推力互相拉扯，净信号只有 2 而噪声高达 100。

用精确数字计算方差 $\text{Var}(\hat{g}) = \mathbb{E}[\hat{g}^2] - (\mathbb{E}[\hat{g}])^2$：
设只有两个动作 $x_1, x_2$，当前采样概率各为 $0.5$，梯度分别为 $\nabla_\theta \log p_\theta(x_1) = +1$、$\nabla_\theta \log p_\theta(x_2) = -1$（满足期望 $0.5\times(+1) + 0.5\times(-1) = 0$）。奖励 $R(x_1) = 101,\; R(x_2) = 99$。

| 方案                                            | 单次采样梯度 $\hat{g}$                                   | 梯度期望 $\mathbb{E}[\hat{g}]$                    | 梯度方差 $\text{Var}(\hat{g})$                                   |
| ----------------------------------------------- | ---------------------------------------------------------- | --------------------------------------------------- | ------------------------------------------------------------------ |
| **不减基线（**$b = 0$**）**       | $x_1: +101$；$x_2: -99$                                | $0.5 \times 101 + 0.5 \times (-99) = \mathbf{+1}$ | $(0.5 \times 101^2 + 0.5 \times (-99)^2) - 1^2 = \mathbf{10000}$ |
| **减去均值基线（**$b = 100$**）** | $x_1: (+1)\times(+1) = +1$；$x_2: (-1)\times(-1) = +1$ | $0.5 \times 1 + 0.5 \times 1 = \mathbf{+1}$       | $(0.5 \times 1^2 + 0.5 \times 1^2) - 1^2 = \mathbf{0}$           |

**期望完全一致（无偏），方差直接从** $10000$ **降到** $0$**。**

*(边界提示：本例方差恰好降为 $0$ 仅因两动作完全对称的特殊构造；在一般多动作或 LLM 场景下，减去基线是**大幅降方差**，而不是“无方差”，单次采样的梯度估计方差依然 $> 0$。)*

### 5.3 直接衔接到下一章（GRPO）

工程上最常用的基线是当前状态下的平均奖励 $\mathbb{E}[R \mid s]$（高于平均分推高、低于平均分压低）：

* **PPO**：额外训练一个 Critic 网络 $V_\phi(s)$ 来预测这个基线；
* **GRPO**：去掉 Critic 网络，对同一个 prompt 采样一组 $G$ 条回复，直接用这组回复奖励的样本均值 $\bar{R}$ 当基线（再除以组内标准差做尺度归一化）。*(细节补充：严格来说* $\bar{R}$ *包含样本* $x_i$ *自身，存在轻微耦合；若剔除* $x_i$ *用其余* $G-1$ *条的均值作为基线，即 RLOO 算法，严格满足基线不依赖当前动作的无偏条件。)*

## 6. Actor-Critic（A2C）算法流程、优势函数与 TD 误差内涵

### 6.1 优势函数 $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$ 的含义与 Baseline 本质

在策略梯度定理中，状态价值函数 $V^\pi(s)$ 是当前状态下按策略 $\pi$ 对所有动作价值的加权平均：

$$
V^\pi(s) = \sum_a \pi(a \mid s) Q^\pi(s, a) = \mathbb{E}_{a \sim \pi(\cdot \mid s)}\big[Q^\pi(s, a)\big]
$$

定义**优势函数** $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$，核心作用是**剥离“状态本身好坏”的背景分，只评价动作本身是否跑赢平均水平**。例如下棋时你已经多了一个车（好状态 $s$），局面平均胜率 $V = 0.95$；即便随手走一步臭棋，胜率仍有 $Q = 0.80$。若直接用 $Q = +0.80$ 更新，策略会误以为这步棋很好；改用 $A = 0.80 - 0.95 = -0.15$ 后，就能精准压低这步臭棋的概率。

> **疑点批注 1：优势函数为什么是动作价值减状态价值？动作价值 $Q$ 是已采样的结果，状态价值 $V$ 是平均水平吗？**
>
> * **“状态价值 $V^\pi(s)$ 是平均水平”——完全准确**，它就是按策略 $\pi$ 对所有动作的 $Q^\pi(s, a)$ 求平均。
> * **“动作价值 $Q^\pi(s, a)$ 是已采样的结果”——不准确**：理论上的 $Q^\pi(s, a) = \mathbb{E}_\pi[G_t \mid s_t = s, a_t = a]$ **本身也是期望**，表示在状态 $s$ 下固定先执行动作 $a$、后续按策略 $\pi$ 走下去的期望总回报。之所以感觉它像“采样结果”，是因为工程中算不出真实 $Q^\pi(s, a)$，只能用单次采样拿到的回报 $G_t$（REINFORCE）或单步 TD 目标 $r_t + \gamma V_\phi(s_{t+1})$（Actor-Critic）去**估计**它。

> **疑点批注 2：为什么说 $A = Q - V$“数学上就是第 5 节的 Baseline 降方差”？第 5 节里没有出现 $Q$ 啊？**
>
> 第 5 节为了直接衔接 LLM 终局奖励，把策略梯度里的回报简写成了 $R(x)$。放回完整的策略梯度定理里，原本乘在 $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ 前面的就是 $Q^{\pi_\theta}(s_t, a_t)$：
>
> $$
> \nabla_\theta J(\theta) = \mathbb{E}\left[\sum_t \Big(\underbrace{Q^{\pi_\theta}(s_t, a_t) - V^{\pi_\theta}(s_t)}_{=\; A^{\pi_\theta}(s_t, a_t)}\Big) \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right]
> $$
>
> 因为 $V^{\pi_\theta}(s_t)$ 只依赖状态 $s_t$、不依赖具体动作 $a_t$，减掉它以后多出的项在给定 $s_t$ 下对 $a_t$ 求期望严格为 $0$（与第 5.1 节证明完全相同）。因此**用 $A = Q - V$ 替代 $Q$，本质上就是选定 $b(s_t) = V^{\pi_\theta}(s_t)$ 作为 Baseline 来降方差**，且在任意状态下恒有 $\mathbb{E}_{a \sim \pi}[A^\pi(s, a)] = 0$。

### 6.2 标准 Advantage Actor-Critic（A2C）5 步闭环流程

A2C 同时维护两个网络：**Actor（策略网络 $\pi_\theta(a \mid s)$）**负责决策采样，**Critic（价值网络 $V_\phi(s)$）**负责给状态打分。与 REINFORCE 等整条轨迹结束再算 $G_t$ 不同，A2C 用单步 **TD 误差** $\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$ 同时作为 Critic 的预测误差和 Actor 的单步优势估计。

每步（或每个 batch）循环执行 5 步：

1. **Actor 采样交互**：在状态 $s_t$ 下采样动作 $a_t \sim \pi_\theta(\cdot \mid s_t)$ 执行，环境返回即时奖励 $r_t$、下一状态 $s_{t+1}$ 及终止标志 $\text{done} \in \{0, 1\}$。
2. **Critic 评估状态价值**：前向计算 $V_\phi(s_t)$ 与 $V_\phi(s_{t+1})$（若 $\text{done} = 1$，下一状态价值记为 $0$）。
3. **计算 TD 目标与 TD 误差**：

   $$
   y_t = r_t + \gamma (1 - \text{done}) \cdot \text{sg}\big(V_\phi(s_{t+1})\big), \qquad \delta_t = y_t - V_\phi(s_t)
   $$

   *(注：$\text{sg}$ 即 `.detach()`，将 $y_t$ 固定为目标标签，不让梯度回传到 $V_\phi(s_{t+1})$，防止目标自身漂移导致发散。)*
4. **更新 Critic（最小化 TD 误差平方）**：

   $$
   \mathcal{L}_{\text{critic}}(\phi) = \frac{1}{2}\big(y_t - V_\phi(s_t)\big)^2
   $$
5. **更新 Actor（按优势调整动作概率）**：

   $$
   \mathcal{L}_{\text{actor}}(\theta) = -\text{sg}(\delta_t) \cdot \log \pi_\theta(a_t \mid s_t)
   $$

   *($\delta_t$ 同样需 `.detach()`，只作为常数权重指导 Actor，不通过 $\delta_t$ 更新 Critic；$\delta_t > 0$ 推高 $\pi_\theta(a_t \mid s_t)$，$\delta_t < 0$ 压低它。)*

**1 步具体数值走查**：设 $\gamma = 0.9$，当前 Critic 预测 $V_\phi(s_t) = 5.0$；Actor 执行 $a_t$ 后拿到 $r_t = 2.0$ 并进入 $s_{t+1}$（未终止），Critic 评估 $V_\phi(s_{t+1}) = 6.0$。

* TD 目标：$y_t = 2.0 + 0.9 \times 6.0 = 7.4$；
* TD 误差：$\delta_t = 7.4 - 5.0 = \mathbf{+2.4}$；
* **Critic 更新**：发现把 $s_t$ 估低了，调参把 $V_\phi(s_t)$ 往 $7.4$ 拉高；
* **Actor 更新**：拿到正向反馈 $+2.4$，调参提高在 $s_t$ 下选 $a_t$ 的概率。

### 6.3 Critic 最小化 TD 误差的内涵与 $y_t$ 的双重身份

真实的价值函数 $V^\pi$ 必须满足 **Bellman 期望方程**（递归自洽条件）：

$$
V^\pi(s_t) = \mathbb{E}_\pi\big[r_t + \gamma V^\pi(s_{t+1}) \mid s_t\big] \iff \mathbb{E}_\pi\big[\underbrace{r_t + \gamma V^\pi(s_{t+1}) - V^\pi(s_t)}_{\text{TD 误差 } \delta_t} \;\big|\; s_t\big] = \mathbf{0}
$$

* **数学内涵**：当且仅当 Critic 预测准确（$V_\phi = V^\pi$）时，TD 误差的条件期望在每个状态上都为 $0$；若 $\delta_t \neq 0$，说明 Critic 对相邻两步的估值自相矛盾。
* **信息传导（Bootstrapping / 自举）**：$V_\phi(s_t)$ 是出发前纯靠猜的估值，而 $y_t = r_t + \gamma V_\phi(s_{t+1})$ 融入了这一步**真实发生的奖励 $r_t$ 和真实转移到的 $s_{t+1}$**，平均而言比 $V_\phi(s_t)$ 更接近真相。最小化 $\frac{1}{2}(y_t - V_\phi(s_t))^2$ 就是把真实奖励信号一步步从后往前传导给前面的状态估值。
* **与蒙特卡洛（MC）的权衡**：直接用整条轨迹回报 $G_t$ 回归 Critic 虽然无偏，但必须等轨迹结束且方差极大；单步 TD 虽然早期因 $V_\phi(s_{t+1})$ 不准带有偏差（Bias），但只含一步随机性、方差极小且支持在线更新。PPO 常用的 **GAE** 就是 1 步 TD 到多步 MC 的指数加权折中。

> **疑点批注 1：为什么 Bellman 方程移项后，可以把 $V^\pi(s_t)$ 直接塞进期望符号里面？**
>
> 依据两条基本期望性质：**常数的期望等于它自身** + **期望的线性性**。
> 在给定当前状态 $s_t$ 的条件下，$V^\pi(s_t)$ 是一个确定性常数（随机的是后续动作 $a_t$、奖励 $r_t$ 和下一状态 $s_{t+1}$），因此 $V^\pi(s_t) = \mathbb{E}_\pi[V^\pi(s_t) \mid s_t]$：
>
> $$
> 0 = \mathbb{E}_\pi\big[r_t + \gamma V^\pi(s_{t+1}) \mid s_t\big] - \mathbb{E}_\pi\big[V^\pi(s_t) \mid s_t\big] = \mathbb{E}_\pi\big[r_t + \gamma V^\pi(s_{t+1}) - V^\pi(s_t) \mid s_t\big]
> $$

> **疑点批注 2：$r_t + \gamma V(s_{t+1})$ 到底是 $Q$ 还是 $V$？**
>
> **严格来说它两者都不是——它只是一个单次采样的随机变量（TD 目标 $y_t$）。它的期望等于 $Q$ 还是 $V$，完全取决于取期望的条件：**
>
> * **条件固定为 $(s_t, a_t)$（动作已选定，只对环境转移求平均）$\implies$ 期望等于 $Q^\pi(s_t, a_t)$**：
>
>   $$
>   \mathbb{E}\big[r_t + \gamma V^\pi(s_{t+1}) \;\big|\; \mathbf{s_t, a_t}\big] = Q^\pi(s_t, a_t)
>   $$
>
>   因此给 **Actor** 算优势时，因为动作 $a_t$ 已经执行，这一步采出的 $y_t$ 就是 $Q^\pi(s_t, a_t)$ 的单样本估计，进而 $y_t - V(s_t)$ 就是 $A(s_t, a_t)$ 的单样本估计。
> * **条件只固定为 $s_t$（把策略选不同动作 $a_t \sim \pi(\cdot \mid s_t)$ 也平均掉）$\implies$ 期望等于 $V^\pi(s_t)$**：
>
>   $$
>   \mathbb{E}_\pi\big[r_t + \gamma V^\pi(s_{t+1}) \;\big|\; \mathbf{s_t}\big] = \mathbb{E}_{a_t \sim \pi}\big[Q^\pi(s_t, a_t)\big] = V^\pi(s_t)
>   $$
>
>   因此训 **Critic** 时，网络 $V_\phi(s_t)$ 的输入只有 $s_t$、没有 $a_t$，拿 $y_t$ 当标签做均方误差回归，最小二乘法的理论最优解正是条件期望 $\mathbb{E}[y_t \mid s_t] = V^\pi(s_t)$。

### 6.4 衔接 PPO 与下一章 GRPO

* **PPO**：升级版 Actor-Critic——用多步加权的 **GAE** 替代第 3 步的单步 $\delta_t$，用第 1 章的 **PPO Clip Loss** 替代第 5 步的 Actor Loss。
* **GRPO**：直接移除第 2、3、4 步的整个 Critic 网络，对同一个 prompt 采样一组 $G$ 条回复，用组内奖励的均值和标准差直接算出优势 $A_i$ 喂给 Actor 更新。
