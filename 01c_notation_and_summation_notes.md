# 01c 符号约定与求和/期望/梯度的交换规则（01b 补充笔记）

> 本文是对 `01b_policy_gradient_and_baseline_notes.md` 第 2 节起所用符号与代数操作的补充。按知识顺序撰写，学习中的疑问以 `> **疑点批注：...**` 嵌入对应位置。

---

## 1. 符号：轨迹概率 vs 单步策略

### 1.1 两个对象

| 对象 | 记号 | 含义 |
|---|---|---|
| 单步策略 | $\pi_\theta(a_t \mid s_t)$ | 在状态 $s_t$ 下选动作 $a_t$ 的条件概率。LLM 中即下一个 token 的 softmax 概率 |
| 环境转移 | $P(s_{t+1} \mid s_t, a_t)$ | 不含 $\theta$ |
| 初始状态分布 | $P(s_0)$ | 不含 $\theta$。LLM 中即 prompt 分布 |
| 轨迹概率 | $\pi_\theta(\tau)$ | 整条轨迹的联合概率，由上面三者连乘得到 |

01b 第 2 节的定义：

$$
\pi_\theta(\tau) = P(s_0)\prod_{t=0}^{T-1}\pi_\theta(a_t\mid s_t)\,P(s_{t+1}\mid s_t,a_t)
$$

$\tau\sim\pi_\theta$ 读作"轨迹 $\tau$ 按分布 $\pi_\theta(\tau)$ 采样"，$\pi_\theta(\tau)$ 就是"在参数 $\theta$ 下取得这条轨迹的概率"。

### 1.2 字母 $p$ 与 $\pi$ 的混用

> **疑点批注：为什么一会儿用 $p_\theta$，一会儿用 $\pi_\theta$？**
> 字母的选择只是不同文献的记号习惯，本身不携带含义。同一个"轨迹概率"，有的文献写 $p_\theta(\tau)$，有的写 $\pi_\theta(\tau)$（01b 用的就是后者），还有的写 $P(\tau\mid\theta)$。
> 真正区分对象的是**括号里的内容**与**期望下标 $\sim$ 左边的变量**：
> - 括号里是整条轨迹 $\tau$ → 轨迹概率；
> - 括号里是 $a_t\mid s_t$ → 单步策略；
> - $\mathbb{E}_{\tau\sim\cdots}$ → 对轨迹分布取期望；$\mathbb{E}_{a_t\sim\pi_\theta(\cdot\mid s_t)}$ → 对单步动作分布取期望。
>
> 另外，第 1 章 IS 里的 $p_\theta(x)$、$q(x)$ 是**单个 token** 的目标分布与采样分布，字母表示"目标/采样"这对角色，与本章 $\pi_\theta(\tau)$ 属于不同的符号体系。

**三步判断法**：
1. 看括号里的变量是什么；
2. 看期望下标 $\sim$ 左边是什么变量；
3. 看当前章节有没有单独约定。

### 1.3 LLM 的具体对应

prompt $x$，回答 $y=(y_1,\dots,y_T)$：

$$
\pi_\theta(\tau)=P(x)\prod_{t=1}^{T}\pi_\theta(y_t\mid x,y_{<t})
$$

- $s_t=(x,y_{<t})$，$a_t=y_t$；
- 状态转移是确定性的拼接（新状态 = 旧状态 + 新 token），$P(s_{t+1}\mid s_t,a_t)=1$，不出现在公式里；
- 取 log：$\log\pi_\theta(\tau)=\log P(x)+\sum_t\log\pi_\theta(y_t\mid s_t)$，其中 $\sum_t\log\pi_\theta(y_t\mid s_t)$ 就是代码里 token logprobs 之和。

---

## 2. 目标函数 $J(\theta)$ 中"期望"的含义

$$
J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}[R(\tau)]=\sum_\tau\pi_\theta(\tau)\,R(\tau),\qquad R(\tau)=\sum_{t=0}^{T-1}\gamma^t r_t
$$

- **期望是对"轨迹"取的**，即按轨迹概率加权平均，**不是**对单条轨迹内各步奖励取平均；单条轨迹内部是求和（折扣和）。
- 轨迹 $\tau$ 一旦采样出来，$R(\tau)$ 是确定数；采样之前 $\tau$ 是随机变量，随机性来自策略采样和环境转移。只有策略与环境都确定时 $J=R(\tau)$。

> **疑点批注：单条轨迹的总回报是确定的，那期望回报指什么？**
> 指所有可能轨迹按概率加权的平均水平。

**数值例子（单 prompt）**：

| 回答 | 概率 | $R$ |
|---|---|---|
| $y_1$ | 0.7 | 1 |
| $y_2$ | 0.3 | 0 |

$J=0.7\times1+0.3\times0=0.7$，即该 prompt 的期望正确率。每条轨迹的 $R$ 是 0 或 1，但 $J=0.7$。

对 LLM 完整设定再对 prompt 分布取期望：$J=\mathbb{E}_{x\sim\mathcal D}\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}[R(x,y)]$。

### 2.1 另一种等价写法（逐步期望）

由期望的线性性（见 §4 规则 2）：

$$
J=\sum_t\gamma^t\,\mathbb{E}_{\tau\sim\pi_\theta}[r_t]=\sum_t\gamma^t\sum_{s,a}\Pr(s_t=s,a_t=a)\,r(s,a)
$$

每个 $\mathbb{E}[r_t]$ 仍然是对轨迹分布取的，只是交换了求和与期望的顺序。把各 $t$ 的 $\Pr(s_t=s)$ 合并就得到 01b 第 3 节的状态访问分布 $d^{\pi_\theta}(s)$。

### 2.2 蒙特卡洛估计

轨迹空间是指数级，无法精确求 $J$。实际采样 $N$ 条轨迹取平均 $\hat J=\frac1N\sum_iR(\tau_i)$，这只是 $J$ 的**估计**。GRPO 中"一个 prompt 采 $G$ 个回答"就是这个估计。

---

## 3. 梯度中为什么多出 $\nabla_\theta\log\pi_\theta(\tau)$

### 3.1 障碍：分布依赖 $\theta$

**分布不依赖 $\theta$ 时**（如监督学习 $\mathbb{E}_{x\sim\mathcal D}[f_\theta(x)]$）：

$$
\nabla_\theta\sum_x\mathcal D(x)f_\theta(x)=\sum_x\mathcal D(x)\nabla_\theta f_\theta(x)=\mathbb{E}_{x\sim\mathcal D}[\nabla_\theta f_\theta(x)]
$$

梯度穿过常数权重，结果仍是期望。

**$J(\theta)$ 的情形**：$J=\sum_\tau\pi_\theta(\tau)R(\tau)$，$\theta$ 在概率权重里；给定 $\tau$ 后 $R(\tau)$ 与 $\theta$ 无关，故

$$
\nabla_\theta J=\sum_\tau\nabla_\theta\pi_\theta(\tau)\,R(\tau)
$$

这个和里没有概率权重 $\pi_\theta(\tau)$，**不是期望形式**，无法用"从 $\pi_\theta$ 采样再平均"来估计；枚举全部轨迹又不可行。

### 3.2 恒等变形凑回期望

由 $\log$ 的链式法则：

$$
\nabla_\theta\log\pi_\theta(\tau)=\frac{\nabla_\theta\pi_\theta(\tau)}{\pi_\theta(\tau)}\;\Rightarrow\;\nabla_\theta\pi_\theta(\tau)=\pi_\theta(\tau)\,\nabla_\theta\log\pi_\theta(\tau)
$$

代入：

$$
\nabla_\theta J=\sum_\tau\pi_\theta(\tau)\,\nabla_\theta\log\pi_\theta(\tau)\,R(\tau)=\mathbb{E}_{\tau\sim\pi_\theta}\big[R(\tau)\,\nabla_\theta\log\pi_\theta(\tau)\big]
$$

$\pi_\theta(\tau)$ 成为概率权重，其余部分是被平均的量。（这与第 1 章 Log-Derivative Trick $\nabla p=p\nabla\log p$ 是同一个恒等式。）

> **疑点批注：为什么要用 $\log$ 形式，而不直接写 $\nabla\pi/\pi$？**
> 两者数学上完全等价，用 $\log$ 是因为**计算更方便**：$\pi_\theta(\tau)$ 是连乘，取 log 后变连加。
>
> $$\log\pi_\theta(\tau)=\log P(s_0)+\sum_t\log\pi_\theta(a_t\mid s_t)+\sum_t\log P(s_{t+1}\mid s_t,a_t)$$
>
> 对 $\theta$ 求梯度时，$\log P(s_0)$ 和 $\log P(s_{t+1}\mid s_t,a_t)$ 不含 $\theta$，梯度为 0，直接消失，只剩 $\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)$。
>
> **数值验算（$T=2$，只看策略项）**：设 $\pi_\theta(\tau)=f_1f_2$，$f_t=\pi_\theta(a_t\mid s_t)$。
> - 乘积法则：$\nabla(f_1f_2)=f_2\nabla f_1+f_1\nabla f_2$；
> - 除以 $f_1f_2$：$\dfrac{\nabla f_1}{f_1}+\dfrac{\nabla f_2}{f_2}=\nabla\log f_1+\nabla\log f_2$。
>
> 两种写法结果相同；区别是不取 log 时每项是"其余项连乘 × 某项梯度"，$T$ 越大越繁琐，取 log 后每项只涉及第 $t$ 步的 logprob。
> 实现上，$\log\pi_\theta(a_t\mid s_t)$ 就是 `log_softmax` 后 gather 的 token logprob，直接 `backward()`；若直接连乘 $T=500$ 个概率会下溢（即第 1 章"LLM 在 log 空间计算"的数值原因）。

### 3.3 消失的项到底是什么

> **疑点批注：与 $\theta$ 无关的项梯度消失，对 LLM 意味着序列前后关联不需要考虑吗？**
> 不是。消失的只有两类：**初始分布 $P(s_0)$** 与**环境转移 $P(s_{t+1}\mid s_t,a_t)$**。token 之间的前后关联保留在 $\pi_\theta(a_t\mid s_t)$ 里，因为 $s_t=(x,y_{<t})$ 包含全部前缀，每一项 $\nabla\log\pi_\theta(y_t\mid x,y_{<t})$ 都以前缀为条件。

| | 环境转移 $P(s'\mid s,a)$ | 梯度中是否需要 |
|---|---|---|
| LLM | 确定的拼接，$P=1$ | 不需要，本来也无可学部分 |
| 机器人 | 物理引擎，通常未知且复杂 | 不需要。这是 model-free 的前提：只要能交互得到轨迹与回报即可算梯度 |

对 LLM，"不需要转移模型"这一点影响不大（转移本就平凡）；该结论主要对环境转移未知的场景有意义。

---

## 4. 求和、期望、梯度的交换规则

### 规则 1：有限和可任意交换、拆分

$$
\sum_i\sum_ja_{ij}=\sum_j\sum_ia_{ij},\qquad\sum_i(a_i+b_i)=\sum_ia_i+\sum_ib_i,\qquad c\sum_ia_i=\sum_ic\,a_i
$$

有限项永远成立，本质是加法的交换律与结合律。无限和需要额外条件（绝对收敛 / Fubini；各项非负时 Tonelli）。RL 中 $T$ 有限，或 $\gamma<1$ 且奖励有界，可放心交换。

> **疑点批注：多层求和交换顺序为什么就是交换律和结合律？**
> 把双重求和想成表格。取 $a_{ij}$，$i=1,2$，$j=1,2,3$：
>
> | | $j=1$ | $j=2$ | $j=3$ |
> |---|---|---|---|
> | $i=1$ | $a_{11}$ | $a_{12}$ | $a_{13}$ |
> | $i=2$ | $a_{21}$ | $a_{22}$ | $a_{23}$ |
>
> - $\sum_i\sum_ja_{ij}$：先加每一行，再把行和相加：$(a_{11}+a_{12}+a_{13})+(a_{21}+a_{22}+a_{23})$；
> - $\sum_j\sum_ia_{ij}$：先加每一列，再把列和相加：$(a_{11}+a_{21})+(a_{12}+a_{22})+(a_{13}+a_{23})$。
>
> 两者都是把**同样的 6 个数**相加，只是括号位置与顺序不同：去括号用结合律，重排用交换律。
>
> 数值验算（$a_{ij}=ij$）：按行 $(1+2+3)+(2+4+6)=6+12=18$；按列 $(1+2)+(2+4)+(3+6)=3+6+9=18$。
>
> **无限和为什么要条件**：交换律只对有限个数保证成立。无限个数相加时重排可能改变结果，例如交错级数 $1-\frac12+\frac13-\cdots$ 重排后可收敛到不同的值，故需绝对收敛。

### 规则 2：期望本身是求和，所以 $\mathbb{E}[\sum_tX_t]=\sum_t\mathbb{E}[X_t]$

对离散变量 $\mathbb{E}_{x\sim p}[f(x)]=\sum_xp(x)f(x)$，因此

$$
\mathbb{E}\Big[\sum_tX_t\Big]=\sum_xp(x)\sum_tX_t(x)=\sum_t\sum_xp(x)X_t(x)=\sum_t\mathbb{E}[X_t]
$$

这一步只是"两个有限和交换顺序"（表格的格子是 $p(x)X_t(x)$，行是 $x$，列是 $t$），**不需要独立性**。

数值验算：$X\in\{0,1\}$ 各 0.5，$Y=X$（完全相关）。$\mathbb{E}[X+Y]=\mathbb{E}[2X]=1=0.5+0.5$。

### 规则 3：乘积与非线性函数不能拆

$$
\mathbb{E}[XY]\neq\mathbb{E}[X]\mathbb{E}[Y]\ (\text{除非独立}),\qquad\mathbb{E}[f(X)]\neq f(\mathbb{E}[X])\ (\text{除非 }f\text{ 线性})
$$

沿用上例：$\mathbb{E}[XY]=\mathbb{E}[X^2]=0.5$，而 $\mathbb{E}[X]\mathbb{E}[Y]=0.25$。

策略梯度中的典型误用：

$$
\mathbb{E}\Big[R(\tau)\sum_t\nabla\log\pi_\theta(a_t\mid s_t)\Big]\;\neq\;\mathbb{E}[R(\tau)]\cdot\mathbb{E}\Big[\sum_t\nabla\log\pi_\theta(a_t\mid s_t)\Big]
$$

右边第二个因子等于 0，但左边不为 0，因为 $R(\tau)$ 与 $\log\pi_\theta$ 都由同一条 $\tau$ 决定，二者相关。把括号展开为 $\sum_k\sum_t\mathbb{E}[r_k\nabla\log\pi_t]$ 是允许的（规则 1、2），但每一项内部的乘积不能再拆。

### 规则 4：梯度与求和、与期望的关系

- $\nabla_\theta$ 是线性算子，故对有限和总有 $\nabla\sum_if_i=\sum_i\nabla f_i$。
- 梯度与期望交换取决于分布是否依赖 $\theta$：
  - 不依赖：$\nabla_\theta\mathbb{E}_{x\sim\mathcal D}[f_\theta(x)]=\mathbb{E}[\nabla_\theta f_\theta(x)]$，可交换；
  - 依赖（$\mathbb{E}_{\tau\sim\pi_\theta}$）：不能直接交换，需用 §3 的 log-derivative trick。

> **疑点批注：梯度为什么是线性算子？**
> 线性算子指 $L[af+bg]=aL[f]+bL[g]$（$a,b$ 与 $\theta$ 无关）。由导数定义：
>
> $$\frac{d}{d\theta}[af+bg]=\lim_{h\to0}\frac{[af(\theta+h)+bg(\theta+h)]-[af(\theta)+bg(\theta)]}{h}=\lim_{h\to0}\Big[a\frac{f(\theta+h)-f(\theta)}{h}+b\frac{g(\theta+h)-g(\theta)}{h}\Big]$$
>
> 两个极限各自存在时，和的极限等于极限的和，得 $af'(\theta)+bg'(\theta)$。多元情形下梯度的每个分量是偏导数，各自满足上式。
>
> 数值验算：$f=\theta^2$，$g=3\theta$，$a=2$，$b=5$，$\theta=1$。先组合再导：$(2\theta^2+15\theta)'=4\theta+15=19$；先导再组合：$2\cdot2\theta+5\cdot3=19$。
>
> **边界**：
> - 线性只对加法与常数倍成立，乘积不线性：$(fg)'=f'g+fg'\neq f'g'$。这正是对连乘 $\prod_t\pi_\theta(a_t\mid s_t)$ 直接求导繁琐、而取 log 变成加法后可逐项求导的原因；
> - "常数"必须与 $\theta$ 无关：$\tau$ 固定时 $R(\tau)$ 与 $\theta$ 无关，梯度可越过它；$\pi_\theta(\tau)$ 依赖 $\theta$，不能越过；
> - 有限和与梯度总可交换（对项数归纳）；无限和需一致收敛等条件。

### 规则 5：条件期望中，只依赖条件变量的因子可提到外面

$$
\mathbb{E}[\,f(s_t)\,g\,]=\mathbb{E}\big[\,f(s_t)\,\mathbb{E}[g\mid s_t]\,\big]
$$

固定 $s_t$ 后 $f(s_t)$ 是常数。01b 中"两次全期望引入 $Q^{\pi_\theta}(s_t,a_t)$"，以及 Baseline 证明里 $b(s)$ 提到外层，用的都是这一条。

### 判断流程

想把 $\sum$ 或 $\nabla$ 移进/移出 $\mathbb{E}$ 时问三件事：
1. 被移动的是加法还是乘法？加法可以，乘法不行；
2. 有限和还是无限和？无限和需检查收敛；
3. 涉及梯度时，期望的分布是否依赖 $\theta$？

---

## 5. 待完成的练习（在 01b 中核对）

- [ ] 练习 1：01b 第 2 节把 $\mathbb{E}[R(\tau)\sum_t\nabla\log\pi]$ 展开为 $\sum_t\mathbb{E}[\ldots]$，用了哪几条规则？
- [ ] 练习 2：第 3 节因果性消去过去奖励：为什么 $k<t$ 时 $\mathbb{E}[r_k\nabla\log\pi_\theta(a_t\mid s_t)]=0$？（提示：规则 5，并由 $\sum_a\pi_\theta(a\mid s)=1$ 求导证明 $\mathbb{E}_{a\sim\pi_\theta(\cdot\mid s)}[\nabla\log\pi_\theta(a\mid s)]=0$。）
- [ ] 练习 3：第 5 节 Baseline 无偏性证明里，$b(s)$ 能提到期望外面，用了哪条规则？
