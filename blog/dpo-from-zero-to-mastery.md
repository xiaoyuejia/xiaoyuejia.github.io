# DPO 从入门到精通：从零理解论文原理与官方代码实现

> **本文基于**：
> - 论文：*Direct Preference Optimization: Your Language Model is Secretly a Reward Model*（Rafael Rafailov et al., NeurIPS 2023, [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)）
> - 官方代码仓库：[`direct-preference-optimization`](https://github.com/eric-mitchell/direct-preference-optimization)

---
## 前言

在正式开始之前，我想先说明一下这篇文档的写作目标。

如果你第一次听说 **DPO（Direct Preference Optimization，直接偏好优化）**，多半是因为你在刷大模型资料时反复看到一句话：“以前做大模型对齐都要用 RLHF + PPO，既要训奖励模型，又要跑强化学习，显存炸裂、调参玄学；后来 DPO 横空出世，用一行二分类 Loss 就把整个强化学习给干掉了。”

听起来很神奇，对吧？可当你兴冲冲地打开原论文（arXiv:2305.18290）和官方代码仓库时，迎面撞上的往往是两堵墙：

1. **第一堵墙是数学和强化学习黑话**：KL 散度、Bradley-Terry 模型、配分函数 $Z(x)$、闭式最优策略、隐式奖励……如果你之前没学过强化学习（RL），看到 $\max_{\pi_\theta} \mathbb{E}[r(x,y)] - \beta \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ 这类式子，大概率会直接合上 PDF。
2. **第二堵墙是工程代码与公式的断层**：就算勉强看懂了论文里的最终公式，一打开代码仓库里的 `trainers.py` 和 `preference_datasets.py`，满眼都是 `-100`、`labels[:, 1:]`、`torch.gather`、`FSDP`、`concatenated_forward`……心里忍不住犯嘀咕：“论文里明明就一行公式，代码里怎么拐了这么多弯？”

为了让**没有强化学习基础、代码基础也比较一般的同学**也能从头到尾顺畅读完，而不需要每读两行就切出去查资料，我会尽量把认知拉齐到最朴素的起点：**先用人话和生活直觉把“为什么要这么干”讲明白，再落到数学公式，最后把公式逐行对应到官方仓库的每一段代码里**。

阅读这篇文档时，你会频繁看到几类专门设计的提示框：

> **Tips**：用来做记号排雷和细节提醒（比如论文符号和代码变量名怎么对应，哪个坑最容易踩）。

> **Thinking**：用来暂停下来想一想“设计动机”——为什么作者要这样设计，而不是用更朴素的做法？

> **Question**：专门替你问出读到这里最容易卡壳的疑问，然后把坑填平。

> **Recap**：阶段性复盘，把前面攒下的几块拼图拼在一起，再进入下一关。

> **推导（可跳过 ⊛）**：严谨的数学证明都放在这里。如果你是第一遍入门，完全可以直接跳过 `⊛` 块，先抓主线直觉；等二刷想彻底吃透时再回来一行行核对。

全文一共分为八个部分：

- **第 0 章**：把必要的数学、概率和极简 RL 词汇拉齐，确保零基础无障碍起飞。
- **第 I 章**：从 SFT 到 RLHF，讲清楚 DPO 诞生前大家究竟痛苦在哪里。
- **第 II 章**：DPO 的核心魔法——从闭式最优解到配分函数消去，再手算一笔具体数字账，把 Loss 和梯度彻底揉碎。
- **第 III 章**：读懂原论文三大实验（情感控制、摘要生成、多轮对话），看清 DPO 到底赢在哪里。
- **第 IV 章**：停下来多视角复盘——从数学、RL、分布和工程四个角度再看一遍 DPO，做到融会贯通。
- **第 V 章**：逐文件拆解 [`direct-preference-optimization`](https://github.com/eric-mitchell/direct-preference-optimization) 官方仓库，把 5 个核心文件和配置系统讲透。
- **第 VI 章**：实战应用与避坑手册——怎么跑通 SFT + DPO、怎么接自己的数据、怎么看训练曲线、以及仓库里藏着的几个真实小坑。
- **第 VII 章**：DPO 之后的世界——cDPO、IPO（官方仓库已内置）以及 KTO、SimPO、GRPO 等前沿演进。

准备好了吗？让我们从第 0 章开始，先把脚下的地基铺平。

---

## 0 需要掌握的数学基础 / AI 基础

为了避免读者朋友们在后文遇到学习障碍，我们先花一点时间讲五个最基础的概念，把认知拉齐。放心，这里不会堆砌教科书式的定义，只讲**后面理解 DPO 论文和源码真正用得上的最小集合**。

### 0.1 语言模型到底在算什么：条件概率与对数似然

我们平时和 ChatGPT、Claude 聊天时，感觉模型好像在“思考”并吐出一整段话。但剥开外壳，一个**自回归大语言模型（Autoregressive LLM）**干的事情其实非常朴素：**做“词语接龙”的完形填空**。

假设用户的提问（提示词，**prompt**）是 $x$，模型生成的回答（**response**）是 $y$。回答 $y$ 在计算机眼里不是一整块，而是被分词器（Tokenizer）切成了一串编号，叫作 **token 序列**：

$$y = (y_1, y_2, \dots, y_T)$$

模型在每一步做的，==🟠都是看着“提问 $x$”和“自己已经说出口的前面几个词 $y_{<t}$”，给词表里每一个词打一个分数（叫作 **logits**），再经过 Softmax 变成一个概率分布，预测下一个词 $y_t$ 出现的概率：$\pi_\theta(y_t \mid x, y_{<t})$。其中 $\theta$ 代表模型内部的所有神经网络参数（权重），$\pi_\theta$ 读作“参数为 $\theta$ 的策略（或语言模型）”。==

根据高中概率论的**乘法公式（链式法则）**，模型说出**一整句完整回答 $y$** 的总概率，等于每一步说出对应 token 的概率全部乘起来：（分布乘法原理）

$$\pi_\theta(y \mid x) = \prod_{t=1}^{T} \pi_\theta(y_t \mid x, y_{<t})$$

但是这里有一个非常现实的工程和数学麻烦：假设词表有 5 万个词，每个词的概率大概是 $0.1$，一段 100 个词的回答把 100 个 $0.1$ 乘起来，结果是 $10^{-100}$！在计算机浮点数里，这么小的数字直接就会**下溢（underflow）变成 0**，而且一长串连乘求导极其麻烦。

怎么办？数学家和程序员用了一个百试百灵的绝招——**取自然对数 $\log$**（在深度学习论文里，$\log$ 默认指以 $e$ 为底的 $\ln$）。因为对数可以把“乘法”变成“加法”：

$$\log \pi_\theta(y \mid x) = \sum_{t=1}^{T} \log \pi_\theta(y_t \mid x, y_{<t})$$

这个量就叫作回答 $y$ 的**对数概率（log-probability）**，也常称为**对数似然（log-likelihood）**。

> **Tips**：请记住下面这两个直觉，后文和代码里会用到上百次：
> 1. 因为概率 $\pi_\theta(y_t \mid \cdot) \in (0, 1]$，所以它的对数 $\log \pi_\theta(y_t \mid \cdot)$ **一定是负数或 0**（比如 $\log(0.5) \approx -0.69$，$\log(0.1) \approx -2.30$，$\log(1) = 0$）。
> 2. **数值越接近 0（越大），代表模型越倾向于说出这句话；数值越负（越小，比如 $-50$ 比 $-5$ 更小），代表模型越觉得这句话“不像人话”或越不可能生成它。**
> 3. 在官方代码 `trainers.py` 里，你看到的 `policy_chosen_logps` 就是这里的 $\log \pi_\theta(y_w \mid x)$，它是把回答里每一个 token 的对数概率**求和（sum）**得到的！

### 0.2 KL 散度：衡量两个分布隔得有多远

在 DPO 和 RLHF 里，另一个高频词叫 **KL 散度（Kullback-Leibler Divergence）**，记作 $\mathbb{D}_{\text{KL}}(P \| Q)$。

先别被名字吓到，把它翻译成人话就是：**衡量两个概率分布 $P$ 和 $Q$ 之间的“差异有多大”**。

假设我们有两个语言模型：
- $P$ 是正在被训练的新模型 $\pi_\theta$；
- $Q$ 是训练开始前备份下来的老模型（参考模型）$\pi_{\text{ref}}$。

对于同一个提问 $x$，这两个模型对所有可能回答 $y$ 都会给出各自的概率。它们的 KL 散度定义为：

$$\mathbb{D}_{\text{KL}}\big(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big) = \sum_{y} \pi_\theta(y \mid x) \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\left[\log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right]$$

这里 $\mathbb{E}_{y \sim \pi_\theta}[\cdot]$ 表示**数学期望**，也就是“按照新模型 $\pi_\theta$ 自己的说话习惯不断抽样生成回答 $y$，然后算括号里那个对数比值的平均值”。

怎么直觉地读懂它？看它的两个核心性质：

1. **非负性**：$\mathbb{D}_{\text{KL}}(P \| Q) \ge 0$。当且仅当两个分布一模一样（$P = Q$）时，比值 $\frac{P}{Q} = 1$，$\log 1 = 0$，KL 散度才等于 $0$。
2. **橡皮筋效应（惩罚偏离）**：如果老模型 $\pi_{\text{ref}}$ 觉得某句胡话的概率几乎为 $0$，而新模型 $\pi_\theta$ 却给它分配了很高的概率，那么 $\frac{\pi_\theta}{\pi_{\text{ref}}}$ 就会爆炸，KL 散度就会瞬间飙升。

> **Tips**：KL 散度在直觉上很像“距离”，但严格来说它不对称（$\mathbb{D}_{\text{KL}}(P \| Q) \neq \mathbb{D}_{\text{KL}}(Q \| P)$），所以数学上叫“散度”而不叫“距离”。在对齐训练中，你可以始终把 $\mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ 想象成拴在新模型腰上的一根**橡皮筋**——你可以往前跑去迎合人类偏好，但不能跑太远把原本学会的语言能力全忘光了。

### 0.3 Sigmoid 与二分类交叉熵：把打分差变成胜率

假设你是一个裁判，面前有两份回答 $A$ 和 $B$。你给 $A$ 打了 $s_A$ 分，给 $B$ 打了 $s_B$ 分。这两个分数可以是任意实数（比如 $+100$，也可以是 $-50$）。现在我想把“$A$ 比 $B$ 更好”这件事换算成一个 $0$ 到 $1$ 之间的**胜率（概率）**，该怎么办？

机器学习里最经典的工具就是 **Sigmoid 函数**，记作 $\sigma(z)$：

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

我们来感受一下这个函数的脾气：
- 当分数差 $z = s_A - s_B = 0$（平手）：$\sigma(0) = \frac{1}{1 + 1} = 0.5$，五五开。
- 当 $z > 0$（$A$ 分更高）：$e^{-z}$ 变小，$\sigma(z)$ 向 $1$ 靠拢。比如 $z = 2$ 时，$\sigma(2) \approx 0.88$；$z = 5$ 时，$\sigma(5) \approx 0.993$。
- 当 $z < 0$（$B$ 分更高）：$e^{-z}$ 变大，$\sigma(z)$ 向 $0$ 靠拢。比如 $z = -2$ 时，$\sigma(-2) \approx 0.12$。
- 它还有一条特别好用的对称性质：$\sigma(-z) = 1 - \sigma(z)$，以及导数性质：$\sigma'(z) = \sigma(z)(1 - \sigma(z))$，后面求 DPO 梯度时会直接用到！

有了胜率 $p = \sigma(z)$，如果我们从人类标注员那里得知“正确答案确实是 $A$ 赢了”，我们希望模型给出的胜率 $\sigma(z)$ **越大越好**（越接近 $1$ 越好）。在深度学习里，优化器习惯做**最小化损失函数（Loss）**，所以我们给对数概率加上一个负号：

$$\mathcal{L}(z) = -\log \sigma(z)$$

检查一下这个 Loss 的脾气：
- 如果模型判断对了，$z = +5$，则 $\sigma(5) \approx 0.993$，$\mathcal{L} = -\log(0.993) \approx 0.007$（几乎没有惩罚！）。
- 如果模型蒙圈了，$z = 0$，则 $\sigma(0) = 0.5$，$\mathcal{L} = -\log(0.5) \approx 0.693$（中等惩罚）。
- 如果模型判反了，$z = -5$，则 $\sigma(-5) \approx 0.0067$，$\mathcal{L} = -\log(0.0067) \approx 5.0$（巨大惩罚，赶紧改！）。

> **Recap**：请把 $-\log \sigma(z)$ 牢牢印在脑子里！它就是大名鼎鼎的**二分类交叉熵损失（Binary Cross-Entropy Loss）**。你很快就会震惊地发现，整篇 DPO 论文折腾了十几页，最后落到代码里的核心，其实就是给一个精心构造出来的分数差 $z$ 套上 `-F.logsigmoid(z)`！

### 0.4 神经网络训练的最小直觉：前向、损失、梯度与冻结参数

既然你的代码基础比较一般，我们先用四句话把 PyTorch 训练模型的标准循环拆明白，这样第 V 章看源码时你一眼就能认出每一行在干嘛：

1. **前向传播（Forward Pass）**：把一批文本（一个 **batch**）变成数字 ID 喂给模型，模型一层层做矩阵乘法，吐出预测分数 `logits`。
2. **计算损失（Compute Loss）**：把模型的预测和标准答案（或偏好关系）对比，算出一个标量数字 `loss`（越小越好）。
3. **反向传播（Backward Pass）**：调用 `loss.backward()`。PyTorch 会沿着计算图自动求偏导，算出每个参数该往哪个方向调才能让 `loss` 变小——这个方向和幅度叫作**梯度（gradient）**，记作 $\nabla_\theta \mathcal{L}$。
4. **参数更新（Optimizer Step）**：优化器（如 Adam、RMSprop）根据梯度迈出一小步（步长叫**学习率 `lr`**），调用 `optimizer.step()` 真正改写权重，然后 `optimizer.zero_grad()` 清空旧梯度，准备下一轮。

另外有两个 PyTorch 代码高频词，先混个眼熟：
- **`with torch.no_grad():`**：告诉 PyTorch“接下来这块代码只用来算结果，**不需要记计算图，也不要算梯度**”。它能省下一大堆显存，专门用来跑**冻结不变的模型**（比如 DPO 里的参考模型 `reference_model`）。
- **`.detach()`**：把一个张量（Tensor）从计算图里“剪断”。当你想把某个中间结果（比如隐式奖励值）打印到日志里监控，但不想让它参与反向传播时，就加一个 `.detach()`。

### 0.5 强化学习极简词汇表：不学完 RL 也能看懂 RLHF

很多同学一看到“强化学习（Reinforcement Learning, RL）”就头大，以为必须先啃完《Sutton & Barto》几百页才能懂 RLHF 和 DPO。其实在大语言模型对齐这个场景里，RL 的概念被极度简化了，你只需要记住一张 4 行的“翻译对照表”：

| 强化学习（RL）术语 | 数学符号 | 在大语言模型对话中的“人话翻译” |
| :--- | :---: | :--- |
| **状态（State）** | $x$ | 用户的提问（Prompt），比如“请帮我总结这篇新闻”。 |
| **动作（Action）** | $y$ | 语言模型给出的整段回答（Response）。 |
| **策略（Policy）** | $\pi_\theta(y \mid x)$ | 语言模型本身！它决定了看到问题 $x$ 时，输出不同回答 $y$ 的概率分布。 |
| **奖励函数（Reward）** | $r(x, y)$ | 一个打分裁判。看到问题 $x$ 和回答 $y$，给出一个实数分数，越高说明人类越满意。 |

你看，把强化学习翻译到 LLM 语境下，其实就是一个极其朴素的循环：**模型（策略 $\pi_\theta$）看到题目（状态 $x$），写出一份回答（动作 $y$），裁判（奖励函数 $r$）给这份回答打个分，然后模型根据分数高低调整自己的答题习惯，争取下次拿更高分。**

这就够了！有了这五块基石，你已经具备了从零读懂整篇 DPO 论文和官方源码的全部前置知识。下面我们正式进入正文。

---

## I 从对齐的痛点说起：为什么 SFT 不够，RLHF 又太痛苦？

任何一篇好论文都不是凭空冒出来的，它一定是为了解决前人的某个**真痛点**。要真正理解 DPO 为什么惊艳，我们必须先看看在 2023 年 DPO 提出之前，大模型是怎么被训练成“听话且有用”的助手的。

### 大模型的三阶段成长史：Pretrain → SFT → Alignment

今天大家熟悉的 InstructGPT / ChatGPT 训练范式，通常分为三个阶段：

1. **第一阶段：预训练（Pre-training）**
   让模型在互联网海量文本上做“预测下一个词”的接龙游戏。这一步赋予了模型庞大的世界知识和语言流畅度，但它只是一台“续写机器”——你问它“什么是黑洞？”，它可能会顺手给你续写“什么是白洞？什么是虫洞？请看下文……”，因为它并不知道你在向它提问。
2. **第二阶段：有监督微调（SFT, Supervised Fine-Tuning）**
   找人类标注员写一批高质量的“一问一答”示范数据 $(x, y)$，让模型照着学：看到提问 $x$，就尽量提高标准答案 $y$ 的生成概率（最小化负对数似然 $-\log \pi_\theta(y \mid x)$）。经过 SFT，模型终于懂规矩了，学会了以“助手”的口吻回答问题。我们把这一步训出来的模型记作 $\pi^{\text{SFT}}$。
3. **第三阶段：人类偏好对齐（Alignment / RLHF）**
   让模型的回答不仅“像人话”，还要更符合人类的真实偏好——更诚实、更有帮助、更安全、逻辑更清晰、不胡说八道。

### 为什么 SFT 不够：模仿好答案，不等于知道什么叫“坏答案”

> **Question**：等等，既然 SFT 已经给了模型那么多高质量的标准答案去背诵，为什么不能一直做 SFT，非要搞什么第三阶段的偏好对齐呢？

这是一个极其深刻的问题。SFT 的本质是**最大似然估计（Maximum Likelihood Estimation）**——它只见过“好样本”，从未被明确告知“什么是不能踩的雷”。这会导致三个典型问题：

1. **“好”很难直接写出来，但“谁更好”很容易挑出来**：让你从零写一篇拿满分的高考作文很难，但把两篇作文摆在你面前，让你挑出写得更好的那篇，只需 30 秒。对于开放性任务（写代码、做摘要、聊人生），收集“成对比较的偏好数据”（$y_w$ 胜过 $y_l$）比让人类从头写出完美答案要便宜得多，也更能反映人类的细腻口味。
2. **缺乏“负反馈”**：SFT 的损失函数对回答里的每一个词几乎一视同仁。哪怕回答里只错了一个关键事实（比如把 1949 年写成了 1994 年），或者夹带了一句危险有害的建议，在逐词交叉熵里它可能只占 1% 的损失；但在人类眼里，这一句话就足以让整段回答从 90 分掉到 0 分。SFT 没法教模型“**绝对不要生成那种看似通顺但实则糟糕的回答**”。 （不能平均，必须有所偏好）
3. **模仿上限问题**：SFT 是在强迫模型去死记硬背标注员的措辞风格；而偏好学习则是让模型在自己原本会说的话里，不断向“人类更喜欢的方向”倾斜，甚至能超越单条示范数据的质量。

### 经典 RLHF（PPO）的三步流水线：SFT、Reward Model 与 PPO

为了解决 SFT 的局限，OpenAI 等机构确立了经典的 **RLHF（Reinforcement Learning from Human Feedback）** 流水线。原论文第 3 节（Preliminaries 准备工作）将其精炼地总结为三个阶段：

```mermaid
flowchart LR
    subgraph S1["阶段一：SFT"]
        D1["示范数据 (x, y)"] --> M1["得到初始策略 π_SFT"]
    end
    subgraph S2["阶段二：训练奖励模型 (RM)"]
        D2["人类偏好数据 (x, y_w, y_l)"] --> M2["用 Bradley-Terry Loss 训练裁判 r_φ(x, y)"]
    end
    subgraph S3["阶段三：PPO 强化学习微调"]
        M1 -->|"作为初始策略 π_θ 及参考模型 π_ref"| PPO["在线采样 y ~ π_θ(·|x)"]
        M2 -->|"给生成结果打分 r_φ(x, y)"| PPO
        PPO -->|"最大化 奖励 - β·KL散度"| M3["最终对齐模型 π_θ*"]
    end
```

我们把**阶段二**和**阶段三**的数学细节拆开看清楚——因为 DPO 的全部推导，正是直接建立在这两个公式之上的！

### Bradley-Terry 偏好模型：把“我更喜欢 A 而不是 B”写成数学公式

假设针对同一个提问 $x$，我们让 SFT 模型采样出两个不同的回答 $(y_1, y_2)$，然后请人类标注员二选一。人类更喜欢的那个记作 **$y_w$（winner / chosen）**，相对不喜欢的那个记作 **$y_l$（loser / rejected）**，写作 $y_w \succ y_l \mid x$。

我们假设人类内心深处藏着一个“真正的打分尺子” $r^*(x, y)$（只是人类说不出具体是多少分，只能凭感觉比大小）。经典的 **Bradley-Terry (BT) 偏好模型** 假设：人类选择 $y_1$ 胜过 $y_2$ 的概率，取决于两者真实分数的差值经过 Sigmoid 后的结果：

$$p^*(y_1 \succ y_2 \mid x) = \frac{\exp\big(r^*(x, y_1)\big)}{\exp\big(r^*(x, y_1)\big) + \exp\big(r^*(x, y_2)\big)} = \sigma\big(r^*(x, y_1) - r^*(x, y_2)\big)$$

> **Tips**：上面第二个等号其实就是一个初中代数变形——把分子分母同时除以 $\exp(r^*(x, y_1))$：
> $$\frac{1}{1 + \exp\big(r^*(x, y_2) - r^*(x, y_1)\big)} = \frac{1}{1 + e^{-(r^*(x, y_1) - r^*(x, y_2))}} = \sigma\big(r^*(x, y_1) - r^*(x, y_2)\big)$$
> 翻译成人话就是：**两个回答的真实分数差得越大，人类把票投给高分回答的概率就越接近 100%；如果俩回答半斤八两，人类就接近 50% 随机选。** （差异在影响判断）

既然我们不知道人类大脑里的真实打分尺子 $r^*$，RLHF 阶段二的做法就是：**单独训练一个神经网络 $r_\phi(x, y)$（奖励模型，Reward Model）去拟合人类裁判！**

怎么训练？手头有一堆人类标好的静态数据集 $\mathcal{D} = \{(x^{(i)}, y_w^{(i)}, y_l^{(i)})\}_{i=1}^N$，我们只需要让奖励模型给好回答 $y_w$ 打的分尽量比坏回答 $y_l$ 高，用第 0.3 节学的二分类交叉熵损失最小化它就行（对应原论文 Eq. 2）：

$$\mathcal{L}_R(r_\phi, \mathcal{D}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \Big[ \log \sigma\big( r_\phi(x, y_w) - r_\phi(x, y_l) \big) \Big]$$

训练完这个奖励模型 $r_\phi$ 后，它就被固定下来，充当阶段三的“电子裁判”。

### RLHF 的优化目标：既要拿高分，又不能忘本（KL 约束）

进入阶段三。现在我们手里有了：
- 电子裁判 $r_\phi(x, y)$；
- 起点模型 $\pi_{\text{ref}} = \pi^{\text{SFT}}$（冻住不动，作为参考基准）；
- 准备继续优化的新模型 $\pi_\theta$（初始参数从 $\pi^{\text{SFT}}$ 复制一份过来）。

我们想调整 $\pi_\theta$ 的参数，让它生成的回答 $y$ 在裁判 $r_\phi$ 那里拿到尽可能高的平均分。但是，**如果只追求裁判高分，不加任何约束，会发生什么灾难？**

> **Thinking**：想象一个为了讨好机器阅卷老师而走火入魔的学生。如果模型发现只要疯狂重复“非常感谢您的提问！您真棒！非常感谢……”，电子裁判 $r_\phi$ 就会莫名其妙给出 99 分（因为奖励模型本身也是神经网络，存在漏洞），模型就会迅速学会“钻空子”，吐出一堆毫无意义的乱码来刷高分！这在强化学习里叫作 **Reward Hacking（奖励黑客 / 钻奖励漏洞）**，同时还会导致模型退化、失去多样性（模式坍缩）。

所以，RLHF 在优化目标里拴上了我们在第 0.2 节见过的那根**橡皮筋——KL 散度惩罚**（对应原论文 Eq. 3）：

$$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(y \mid x)} \big[ r_\phi(x, y) \big] - \beta \, \mathbb{D}_{\text{KL}}\big( \pi_\theta(y \mid x) \,\|\, \pi_{\text{ref}}(y \mid x) \big)$$

翻译成人话就是：
- **第一项 $\mathbb{E}[r_\phi(x, y)]$**：往前冲，尽量让新模型生成的回答在裁判那里拿高分。
- **第二项 $-\beta \, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$**：往回拉，如果你偏离原来的 SFT 模型 $\pi_{\text{ref}}$ 太远，就要扣分！
- **超参数 $\beta > 0$**：决定橡皮筋的松紧程度。$\beta$ 越大，橡皮筋越紧，新模型越不敢偏离 $\pi_{\text{ref}}$；$\beta$ 越小，橡皮筋越松，模型越敢大刀阔斧地去追高分。

由于语言模型生成文本是一个**离散采样**过程（从词表里一个个挑词，不可直接求导），阶段三无法像普通深度学习那样直接 `loss.backward()`，只能搬出强化学习算法 **PPO（Proximal Policy Optimization）** 来一点点试错更新。

### RLHF / PPO 究竟痛苦在哪里：四模型显存爆炸、采样极慢与调参玄学

读到这里，经典 RLHF 听起来逻辑还挺自洽的，那为什么大家提起 PPO 都直呼“救命”？把它放到真实工程里，你立刻就能体会到四个巨大的痛点：

1. **显存爆炸（四个大模型同时塞进显卡）**：跑一次 PPO 训练，你通常要在显存里同时维护 **4 个**大语言模型：
   - **Actor（策略模型 $\pi_\theta$）**：需要存权重 + 梯度 + 优化器状态；
   - **Critic（价值模型 $V_\psi$）**：PPO 用来估计基线收益的另一个大模型，同样需要权重 + 梯度 + 优化器状态；
   - **Reference Model（参考模型 $\pi_{\text{ref}}$）**：冻结推理，算 KL 散度；
   - **Reward Model（奖励模型 $r_\phi$）**：冻结推理，给生成的回答打分。
   训练一个 7B 模型，光放模型和状态就像在同时养四个 7B！
1. **在线采样极慢**：PPO 每更新一小步，都必须让 Actor 模型逐 token 完整地生成一批新回答（decoding），再喂给 RM 和 Ref 打分（Reference 模型：**不重新采样生成，只是前向计算，在同一个 y 的每个位置算出 ($\log\pi_{\text{ref}}(y_t\mid x,y_{<t})$)**，做条件概率求值）。自回归生成极其吃显存带宽、并行度低，整个训练 70% 以上的时间都在苦等模型吐字。
2. **两阶段误差放大**：奖励模型 $r_\phi$ 本身只是人类偏好的一个有误差的近似，如果 RM 在某些没见过的回答上打分失真，PPO 会精准地把这些漏洞放大到极致。
3. **超参数炼丹极度敏感**：裁剪阈值 $\epsilon$、GAE 的 $\lambda$、KL 系数动态调节、Critic 预热、学习率比例……随便哪一个没调好，训练曲线半路就直接崩溃（Reward 飙升但模型开始胡言乱语，或者干脆学不动）。

### 回顾：进入 DPO 之前手里有哪些拼图

> **Recap**：在迈进第 II 章的“魔法时刻”前，让我们停一下，清点手里最关键的两条公式：
> 1. **偏好怎么变成概率（Bradley-Terry）**：$p^*(y_w \succ y_l \mid x) = \sigma\big(r^*(x, y_w) - r^*(x, y_l)\big)$
> 2. **我们真正想解的终极目标（KL 约束下的奖励最大化）**：
> $$\max_{\pi} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi(y \mid x)} \big[ r(x, y) \big] - \beta \, \mathbb{D}_{\text{KL}}\big( \pi(y \mid x) \,\|\, \pi_{\text{ref}}(y \mid x) \big)$$
>
> 经典 RLHF 的思路是“**两步走**”：先用公式 1 拟合一个显式裁判 $r_\phi$，再用 PPO 艰难地去逼近公式 2 的最优解。
> 而斯坦福的 Rafailov 等人看着这两条公式，突然脑洞大开：**既然公式 2 在数学上其实能直接写出唯一最优解的解析式，我们为什么还要先猜 $r$ 再跑强化学习？能不能一步到位，直接把 $r$ 从公式里消掉？！**

---

## II DPO 核心推导：你的语言模型其实秘密地就是一个奖励模型

这一章是整篇文档最精彩的部分。不要怕公式，整个 DPO 的数学魔法其实只有**三步代数变形**——每一步的数学难度都不超过大一微积分，而且精妙到让你看完忍不住拍大腿。

### 核心灵感：既然最优策略有闭式解，能不能把公式倒过来写？

在传统 RLHF 里，思维方向是**正向的**：

$$\text{给定奖励函数 } r(x, y) \;\xrightarrow{\text{费劲跑 PPO 强化学习}}\; \text{求最优语言模型 } \pi_r(y \mid x)$$

DPO 的作者反过来想：其实早在很多年前的强化学习理论文献（如 Peters & Schaal, 2007；Peng et al., 2019）里就已经证明过——对于“带 KL 散度惩罚的奖励最大化问题”，如果先不管神经网络参数化，单纯从概率分布的角度看，**最优策略 $\pi_r(y \mid x)$ 和奖励函数 $r(x, y)$ 之间存在一个精确的、一一对应的解析公式（闭式解）！**

既然能从 $r$ 直接写出 $\pi_r$，那把等号两边倒腾一下，岂不就能**反过来，用最优策略 $\pi_r$ 来表达奖励函数 $r$**？

$$\text{最优语言模型 } \pi_r(y \mid x) \;\xrightarrow{\text{简单移项取对数}}\; \text{反推出它对应的奖励函数 } r(x, y)$$

一旦你能把 $r(x, y)$ 写成 $\pi_\theta(y \mid x)$ 的函数，再把它直接塞回 Bradley-Terry 偏好损失里，**奖励模型 $r_\phi$ 就凭空消失了，PPO 强化学习也凭空消失了**——优化“奖励模型”的过程，直接就变成了优化“语言模型本身”的过程！

这就是论文副标题 ***Your Language Model is Secretly a Reward Model（你的语言模型其实秘密地就是一个奖励模型）*** 的真正含义！下面我们把这三步一步步走完。

---

### 第一步：KL 约束下的最优策略闭式解（Closed-Form Optimal Policy）

我们再把 RLHF 的优化目标（针对任意给定的奖励函数 $r(x, y)$）写出来：

$$\max_{\pi} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi(y \mid x)} \big[ r(x, y) \big] - \beta \, \mathbb{D}_{\text{KL}}\big( \pi(y \mid x) \,\|\, \pi_{\text{ref}}(y \mid x) \big)$$

先直接看结论（对应原论文 Eq. 4）：这个最大化问题的**唯一全局最优解 $\pi_r(y \mid x)$** 是：

$$\pi_r(y \mid x) = \frac{1}{Z(x)} \, \pi_{\text{ref}}(y \mid x) \exp\left( \frac{1}{\beta} r(x, y) \right)$$

其中 $Z(x)$ 是一个只跟提问 $x$ 有关、跟具体回答 $y$ 无关的**归一化常数**，在统计物理和机器学习里叫作**配分函数（partition function）**：

$$Z(x) = \sum_{y} \pi_{\text{ref}}(y \mid x) \exp\left( \frac{1}{\beta} r(x, y) \right)$$

先别急着看证明，**把它翻译成人话感受一下直觉**：
- 新模型给某个回答 $y$ 分配的最优概率 $\pi_r(y \mid x)$，是在老模型原本概率 $\pi_{\text{ref}}(y \mid x)$ 的基础上，乘以一个“奖励放大系数” $\exp\!\big(\frac{1}{\beta} r(x, y)\big)$。
- 奖励 $r(x, y)$ 越高，指数放大得越厉害，这个回答的概率就被提得越高；如果 $r(x, y)$ 很低（甚至是负数），指数就小于 1，它的概率就被压低。
- 为什么最后还要除以 $Z(x)$？因为所有可能回答 $y$ 的概率加起来必须等于 $1$！$Z(x)$ 就是把所有回答放大后的权重全加起来当分母，强行归一化成合法的概率分布。
- 再看看 $\beta$ 的作用：$\beta$ 越大，$\frac{1}{\beta}$ 越接近 $0$，$\exp(0)=1$，于是 $\pi_r \approx \pi_{\text{ref}}$（橡皮筋拉得死紧，新模型几乎不动）；$\beta$ 越小，$\frac{1}{\beta}$ 越大，哪怕 $r(x, y)$ 高出一点点，经过 $\exp$ 放大后也会变成压倒性优势（橡皮筋极松，模型只盯着最高分回答狂奔）。

> **推导（可跳过 ⊛）：为什么闭式最优解长这样？（原论文 Appendix A.1）**
>
> 推导只需要 4 行，核心技巧是**把整个目标函数凑成一个 KL 散度**！
>
> 对任意固定的提问 $x$，把目标函数展开（最大化它等价于最小化它的相反数，再把常数 $\beta > 0$ 提出来）：
> $$\begin{aligned}
> &\max_{\pi} \; \mathbb{E}_{y \sim \pi(y \mid x)} \left[ r(x, y) - \beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \right] \\
> =\; &\min_{\pi} \; \mathbb{E}_{y \sim \pi(y \mid x)} \left[ \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} - \frac{1}{\beta} r(x, y) \right] \\
> =\; &\min_{\pi} \; \mathbb{E}_{y \sim \pi(y \mid x)} \left[ \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)} \right]
> \end{aligned}$$
>
> 注意看分母 $\pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)$，它还不是一个合法的概率分布（对所有 $y$ 求和不等于 $1$）。为了让它变成一个合法分布，我们定义归一化常数 $Z(x) = \sum_{y} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)$，并记归一化后的合法分布为：
> $$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)$$
>
> 在对数内部同时除以 $Z(x)$ 再乘以 $Z(x)$，把 $\log Z(x)$ 拆出来：
> $$\min_{\pi} \; \mathbb{E}_{y \sim \pi(y \mid x)} \left[ \log \frac{\pi(y \mid x)}{\pi^*(y \mid x)} - \log Z(x) \right] = \min_{\pi} \; \Big( \mathbb{D}_{\text{KL}}\big(\pi(y \mid x) \,\|\, \pi^*(y \mid x)\big) - \log Z(x) \Big)$$
>
> 精彩的地方来了！注意看第二项 $-\log Z(x)$：**它根本不含 $\pi$**，对优化 $\pi$ 来说只是一个常数！
> 而第一项 $\mathbb{D}_{\text{KL}}(\pi \| \pi^*)$ 是一个 KL 散度——根据第 0.2 节的吉布斯不等式，KL 散度永远 $\ge 0$，**当且仅当 $\pi(y \mid x) = \pi^*(y \mid x)$ 时取得唯一最小值 $0$**！
>
> 证毕！不需要拉格朗日乘子，甚至不需要求导，单靠配出一个 KL 散度就一步拿到了全局唯一最优解。

> **Question**：既然闭式最优解 $\pi_r(y \mid x)$ 这么简单就能写出来，那以前的人为什么不直接算它，还要辛辛苦苦跑 PPO？
>
> **答**：罪魁祸首就是分母里的 **$Z(x)$**！
> $Z(x) = \sum_y \pi_{\text{ref}}(y \mid x) \exp(\frac{1}{\beta} r(x, y))$ 需要把**所有可能的完整回答 $y$** 全部枚举一遍再求和。词表大小 $V \approx 50000$，回答长度 $T \approx 500$，所有可能回答的总数是 $50000^{500}$——比全宇宙的原子总数还要多出无数个数量级！根本不可能算出来。所以虽然闭式解躺在纸面上，前人却没法直接拿来用。

---

### 第二步：变量代换——用策略反解出奖励函数

现在看 DPO 作者怎么破局。我们把第一步得到的最优策略公式拿过来：

$$\pi_r(y \mid x) = \frac{1}{Z(x)} \, \pi_{\text{ref}}(y \mid x) \exp\left( \frac{1}{\beta} r(x, y) \right)$$

对等式两边做一个初中生都会的变形：
1. 两边同时除以 $\pi_{\text{ref}}(y \mid x)$，再乘以 $Z(x)$：
   $$\exp\left( \frac{1}{\beta} r(x, y) \right) = \frac{\pi_r(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \cdot Z(x)$$
2. 两边同时取自然对数 $\log$：
   $$\frac{1}{\beta} r(x, y) = \log \frac{\pi_r(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \log Z(x)$$
3. 两边同时乘以 $\beta$，把 $r(x, y)$ 单独留在左边（对应原论文 Eq. 5）：

$$r(x, y) = \beta \log \frac{\pi_r(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

先停下来欣赏一下这条式子！

它告诉我们：**任何一个最优策略 $\pi_r$，都在暗中唯一对应着一个奖励函数 $r(x, y)$**。除了那个讨厌的、只跟提问 $x$ 有关的常数项 $\beta \log Z(x)$ 以外，奖励值就是 $\beta \log \frac{\pi_r(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$。

---

### 第三步：代入 Bradley-Terry 模型，配分函数 $Z(x)$ 神奇消去！

> **Question**：等等，上面式子右边不是还拖着一个算不出来的尾巴 $+\beta \log Z(x)$ 吗？它怎么就没了？

还记得 Bradley-Terry 模型吗？人类偏好只关心**同一个问题 $x$ 下，好回答 $y_w$ 和坏回答 $y_l$ 的分数之差** $r^*(x, y_w) - r^*(x, y_l)$！

现在，我们把第二步反解出来的 $r^*(x, y)$（这里对应真实最优策略 $\pi^*$）分别代入 $y_w$ 和 $y_l$，然后**两式相减**：

$$\begin{aligned}
r^*(x, y_w) - r^*(x, y_l) &= \left( \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} + \cancel{\beta \log Z(x)} \right) - \left( \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} + \cancel{\beta \log Z(x)} \right) \\
&= \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}
\end{aligned}$$

**叮——！全篇最高光的时刻诞生了！**

因为 $y_w$ 和 $y_l$ 面对的是**同一个提问 $x$**，而配分函数 $Z(x)$ **只依赖于 $x$、完全不依赖于回答 $y$** （原因：求和是遍历全部可能的 y，算出来之后结果里就不再带某个特定的 y 了；它只是输入 x 的一个标量。），所以在做减法的那一瞬间，那个全宇宙原子数都算不完的 $\beta \log Z(x)$，**一加一减，干干净净地互相抵消掉了！**

把这个结果塞回 Bradley-Terry 概率公式，我们就得到了**完全不含奖励函数 $r$、也不含配分函数 $Z(x)$、只包含语言模型策略 $\pi^*$ 和参考模型 $\pi_{\text{ref}}$ 的人类偏好概率**（对应原论文 Eq. 6）：

$$p^*(y_w \succ y_l \mid x) = \sigma\left( \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right)$$

---

### DPO 损失函数诞生：原来它只是一个带权重的二分类 Loss！

既然人类偏好的真实概率分布可以用最优策略 $\pi^*$ 直接表达，那我们干嘛还费劲去拟合什么奖励模型 $r_\phi$？**直接拿我们的可训练语言模型 $\pi_\theta$ 替换 $\pi^*$，用最大似然估计（最小化二分类交叉熵）在人类偏好数据集 $\mathcal{D} = \{(x, y_w, y_l)\}$ 上直接训练 $\pi_\theta$ 就完事了！**

于是，大名鼎鼎的 **DPO 损失函数（原论文 Eq. 7）** 正式出炉：

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

为了后面看源码一眼对应，我们把括号里那一项拆开，并用论文里的记号定义**隐式奖励（implicit reward）**：

$$\hat{r}_\theta(x, y) \triangleq \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} = \beta \Big(\log \pi_\theta(y \mid x) - \log \pi_{\text{ref}}(y \mid x)\Big)$$

于是 DPO Loss 可以写得无比清爽：

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \Big[ \log \sigma\big( \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l) \big) \Big]$$

> **Tips（公式 ↔ 源码的提前剧透）**：
> 在官方代码 `trainers.py` 里，作者还做了一个小学加法交换律变形：
> $$\log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} = \underbrace{\big(\log \pi_\theta(y_w \mid x) - \log \pi_\theta(y_l \mid x)\big)}_{\text{代码里的 } \texttt{pi\_logratios}} - \underbrace{\big(\log \pi_{\text{ref}}(y_w \mid x) - \log \pi_{\text{ref}}(y_l \mid x)\big)}_{\text{代码里的 } \texttt{ref\_logratios}}$$
> 左右两边完全相等！等会儿读第 V 章源码时，看到 `logits = pi_logratios - ref_logratios` 和 `-F.logsigmoid(beta * logits)`，你一定会会心一笑。

---

### 算一笔具体数字账：手算一次 DPO Loss，彻底破除公式恐惧

纸上得来终觉浅，我们拿一条真实的训练样本，代入几个具体数字，亲手算一遍 DPO 是怎么工作的！

假设问题 $x$ 是：“写一句礼貌的拒绝邮件”，超参数 $\beta = 0.1$：
- **好回答 $y_w$**：“感谢您的邀请，很遗憾我近期日程已满，期待下次合作。”
- **坏回答 $y_l$**：“不去，太忙了别烦我。”

#### 情况 A：训练刚开始（Step 0）
此时新模型 $\pi_\theta$ 刚刚从 $\pi_{\text{ref}}$ 复制过来，两个模型参数一模一样。假设它们对两句话算出的对数概率分别是：
- $\log \pi_\theta(y_w \mid x) = \log \pi_{\text{ref}}(y_w \mid x) = -10.0$
- $\log \pi_\theta(y_l \mid x) = \log \pi_{\text{ref}}(y_l \mid x) = -12.0$

代入公式：
- 好回答的隐式奖励：$\hat{r}_\theta(x, y_w) = 0.1 \times (-10.0 - (-10.0)) = 0$
- 坏回答的隐式奖励：$\hat{r}_\theta(x, y_l) = 0.1 \times (-12.0 - (-12.0)) = 0$
- 奖励差值（margin）：$0 - 0 = 0$
- DPO Loss：$-\log \sigma(0) = -\log(0.5) \approx \mathbf{0.6931}$

> **Tips**：这教你一个超实用的工程排错技巧！当你跑 DPO 训练时，**第 0 步的初始 Loss 一定精确等于 $\ln 2 \approx 0.6931$**！如果一上来第 0 步 Loss 不是 0.693 左右，说明你的 `policy` 和 `reference_model` 没有加载相同的初始权重，或者忘了关 Dropout（记住这点，源码里专门写了 `disable_dropout`！）。

#### 情况 B：训练一段时间后（学得很好）
经过梯度下降，新模型 $\pi_\theta$ 变得更爱说礼貌话（$\log \pi_\theta(y_w \mid x)$ 从 $-10$ 升到 $-6$），更排斥粗鲁话（$\log \pi_\theta(y_l \mid x)$ 从 $-12$ 降到 $-28$）；而参考模型 $\pi_{\text{ref}}$ 冻住不变，依然是 $-10$ 和 $-12$：
- 好回答隐式奖励：$\hat{r}_\theta(x, y_w) = 0.1 \times (-6 - (-10)) = \mathbf{+0.4}$
- 坏回答隐式奖励：$\hat{r}_\theta(x, y_l) = 0.1 \times (-28 - (-12)) = \mathbf{-1.6}$
- 奖励差值（margin）：$0.4 - (-1.6) = \mathbf{+2.0}$
- DPO Loss：$-\log \sigma(2.0) = -\log(0.8808) \approx \mathbf{0.1269}$ （明显下降了！）

#### 情况 C：如果模型学歪了（把坏回答当宝贝）
假设某条样本上，新模型反而更喜欢坏回答：$\log \pi_\theta(y_w \mid x) = -15$，$\log \pi_\theta(y_l \mid x) = -7$：
- 好回答隐式奖励：$0.1 \times (-15 - (-10)) = -0.5$
- 坏回答隐式奖励：$0.1 \times (-7 - (-12)) = +0.5$
- 奖励差值：$-0.5 - 0.5 = -1.0$
- DPO Loss：$-\log \sigma(-1.0) = -\log(0.2689) \approx \mathbf{1.3133}$ （受到严厉惩罚！）

是不是一下子就透明了？原来神秘的“人类偏好对齐”，在数字层面上就是**拉大新模型相对于老模型在好/坏回答上的对数概率优势**！

---

### 深入梯度：DPO 在训练时到底对模型参数做了什么？

看到这里，爱思考的同学可能要提出一个灵魂拷问了：

> **Thinking**：等等！既然目标就是让好回答概率变大、坏回答概率变小，那我干嘛费这么大劲搞 $\sigma$ 和 $\pi_{\text{ref}}$？我直接写一个最朴素的对比损失：
> $$\mathcal{L}_{\text{naive}} = -\log \pi_\theta(y_w \mid x) + \log \pi_\theta(y_l \mid x)$$
> 不行吗？直接拉高 $y_w$、压低 $y_l$，岂不是更简单？

**千万不行！** 论文第 4 节（*What does the DPO update do?*）专门对 DPO Loss 求了梯度，来回答这个至关重要的问题。只要看一眼梯度公式，你就会彻底明白为什么朴素写法会瞬间练废，而 DPO 却稳如老狗！

对 $\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}})$ 关于参数 $\theta$ 求梯度，结果为：

$$\nabla_\theta \mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\beta \, \mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \Big[ \underbrace{\sigma\big( \hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w) \big)}_{\text{动态权重：模型错得有多离谱}} \Big( \underbrace{\nabla_\theta \log \pi_\theta(y_w \mid x)}_{\text{提高好回答的概率}} - \underbrace{\nabla_\theta \log \pi_\theta(y_l \mid x)}_{\text{降低坏回答的概率}} \Big) \Big]$$

> **推导（可跳过 ⊛）：DPO 梯度怎么求出来的？**
>
> 利用链式法则和 Sigmoid 的导数公式 $\frac{d}{dz}\log \sigma(z) = \frac{\sigma'(z)}{\sigma(z)} = \frac{\sigma(z)(1-\sigma(z))}{\sigma(z)} = 1 - \sigma(z) = \sigma(-z)$。
>
> 令 $z = \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l)$。因为 $\pi_{\text{ref}}$ 冻结不含 $\theta$，所以 $\nabla_\theta \log \pi_{\text{ref}} = 0$，于是：
> $$\nabla_\theta z = \beta \nabla_\theta \log \pi_\theta(y_w \mid x) - \beta \nabla_\theta \log \pi_\theta(y_l \mid x)$$
>
> 代入 $-\nabla_\theta \log \sigma(z) = -\sigma(-z)\nabla_\theta z$，而 $-z = \hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)$，直接得到上述梯度公式！

现在请仔细盯着梯度里的**两大部分**（注意最外面有负号，而梯度下降是 $\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}$，负负得正）：

1. **方向项** $\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)$：
   确实如你直觉所想——**增加好回答 $y_w$ 的对数概率，同时降低坏回答 $y_l$ 的对数概率**。
2. **动态权重项** $\sigma\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big)$：
   注意括号里的顺序是**坏回答减好回答（$y_l - y_w$）**！这就是 DPO 最精妙的“防退化刹车机制”：
   - **当模型判反了**（隐式奖励居然觉得坏回答比好回答更好，即 $\hat{r}_\theta(y_l) > \hat{r}_\theta(y_w)$）：$\sigma(\text{正数})$ 很大（趋近于 $1$），梯度猛踩油门，**狠狠纠正这条错题**！
   - **当模型已经分得清好坏了**（$\hat{r}_\theta(y_w) \gg \hat{r}_\theta(y_l)$）：$\sigma(\text{大负数})$ 趋近于 $0$，**梯度自动踩刹车停下来**，不再无休止地折腾模型参数！
   - **同时受 $\pi_{\text{ref}}$ 约束**：如果单纯不加权地跑朴素对比损失 $\mathcal{L}_{\text{naive}}$，模型为了把 $\log \pi_\theta(y_l)$ 压到负无穷，会彻底摧毁语言模型正常的词分布，很快就会开始输出胡言乱语（原论文图 4 专门做了消融实验：去掉这个动态权重，模型直接崩溃！）。

> **Recap**：一言以蔽之，DPO 梯度做的就是 **“错得越离谱，改得越用力；已经懂事的题，轻轻放过；并且时刻参照老模型 $\pi_{\text{ref}}$ 防止跑偏”**。

---

### 理论补全：DPO 真的不会丢掉表达能力吗？

看到这里，如果一个学过理论数学的朋友可能会挑刺：

> **Question**：你把奖励函数限制成 $r(x, y) = \beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$（扔掉了 $Z(x)$），这种“隐式奖励”的写法，会不会比传统 RLHF 里随便画一个神经网络 $r_\phi(x, y)$ 表达能力更弱？换句话说，会不会存在某种人类偏好，传统 RM 能表示，但 DPO 表示不出来？

论文第 5 节（*Theoretical Analysis of DPO*）专门用 **Lemma 1、Lemma 2 和 Theorem 1** 回答了这个问题——结论非常硬核：**完全不会！零损失！**

我们用人话来拆解这三个理论基石：

1. **奖励函数的等价类（Equivalence Classes）**：
   假设裁判 A 给某个问题下的所有回答打分，裁判 B 每次都在裁判 A 的分数基础上统一加 $100$ 分（更一般地，加上一个只与问题 $x$ 有关的函数 $f(x)$）：
   $$r'(x, y) = r(x, y) + f(x)$$
   请问：裁判 A 和裁判 B 指导出来的**偏好排序（Bradley-Terry）**和**最优策略（KL 约束最大化）**有区别吗？
   **完全没有区别！（Lemma 1）** 因为比大小做减法时 $f(x)$ 会消掉，算最优策略做归一化时 $\exp(f(x)/\beta)$ 也会被分母 $Z(x)$ 约掉。
2. **每个等价类里都有一个“零配分”代表（Theorem 1）**：
   在上面这种等价意义下，**任何一个**奖励函数 $r(x, y)$（哪怕它极其复杂），只要在每个问题 $x$ 下统一减去它的常数项 $\beta \log Z(x)$，都能完美改写成 $\beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$ 的形式，且这个新形式对应的 $Z(x)$ 恰好等于 $1$（即 $\log Z(x) = 0$）。（暂时不懂）
   这意味着：**DPO 这种重参数化方式，能够无损地表达所有可能的奖励函数等价类，没有损失一丁点儿表达能力！**
3. **不止支持“二选一”，还支持“多选排序”（Appendix A.4，Plackett-Luce 模型）**：
   如果你的数据不是成对的 $(y_w, y_l)$，而是人类给 $K$ 个回答排了名次 $y_1 \succ y_2 \succ \dots \succ y_K$，Bradley-Terry 可以自然推广为 **Plackett-Luce 模型**。把 $r(x, y) = \beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$ 代进去，分子分母里的 $Z(x)$ 依然会神奇地全部约掉！

---

## III 论文实验与关键发现：DPO 到底强在哪？

理论吹得天花乱坠，终究要在实战中见真章。原论文第 6 节设计了三个由浅入深的经典任务，把 DPO 和 **SFT**、**Preferred-FT（只用好回答做 SFT）**、**PPO**、**Best-of-$N$（生成 $N$ 条回答让奖励模型挑最高分，推理代价极高）** 拉到同一个擂台上掰手腕。

### 实验一（IMDb 情感可控生成）：Reward-KL 帕累托前沿全面碾压 PPO

- **任务设定**：给模型一段影评开头（Prompt），让 GPT-2-Large 续写出**积极正面情感**的影评。
- **为什么先做这个“玩具”任务？** 因为在这个任务里，研究者用一个现成的高精度情感分类器作为**上帝视角的真实奖励函数（Ground-Truth Reward）**。这样就能精确画出一张“横轴是 KL 散度（偏离原模型多远），纵轴是真实奖励得分（写得有多正面）”的**帕累托前沿曲线（Reward-KL Frontier）**——曲线越靠左上角，说明“在同等偏离代价下，拿到了更高的分”，算法优化效率越高！
- **惊人结果**：
  - 在每一个 KL 散度水平上，**DPO 曲线都稳稳压在 PPO 上面**。
  - 更离谱的是，哪怕给 PPO 开外挂——直接把上帝视角的真实奖励喂给它（**PPO-GT**），DPO 依然赢了！这直接证明：DPO 赢不只是因为少了一个有误差的奖励模型，而是**DPO 这种闭式直接优化本身，就比 PPO 的强化学习采样优化稳定得多、高效得多**。

### 实验二（Reddit TL;DR 摘要）：6B 模型上更高的 GPT-4 胜率与温度鲁棒性

- **任务设定**：在 Reddit 帖子摘要数据集（TL;DR）上，用 60 亿参数的 **GPT-J-6B** 做对齐，用 GPT-4 裁判来评判模型生成的摘要对比人类参考摘要的**胜率（Win Rate）**，并测试不同生成温度（Temperature = 0.0 ~ 1.0）下的表现。
- **核心发现**：
  - **更高胜率**：在温度 0.0 时，DPO 拿到约 **61%** 的胜率，超过了经过仔细调参的 PPO 峰值（约 **57%**），更是大幅甩开 SFT 和 Preferred-FT。
  - **对采样温度极其稳健**：随着采样温度调高（生成更发散），PPO 的胜率断崖式下跌，几乎退化回没对齐之前的水平；而 DPO 在各个温度下都保持着非常稳定的高胜率，说明 DPO 塑造出的概率分布更加扎实健康。

### 实验三（Anthropic-HH 对话）：不靠昂贵采样，逼近甚至追平 Best-of-128

- **任务设定**：在包含约 17 万条“有用且无害（Helpful & Harmless）”单轮/多轮对话偏好的 Anthropic-HH 数据集上，训练 **Pythia-2.8B** 模型。
- **核心发现**：
  - 传统的 PPO 在这个任务上非常难训稳；而 DPO 不仅轻松超过了数据集里原本的“好回答（Chosen）”，而且在对话质量上直接**追平甚至逼近了 Best-of-128**（也就是让模型一口气生成 128 个回答再挑最好那个——推理成本暴涨 128 倍的豪华基线），但 DPO 推理时只需要生成 **1 次**！

### 泛化能力与人工验证：换到新闻摘要依然稳健，GPT-4 裁判靠谱吗？

研究者还专门补了两个防杠精的实验：
1. **分布外泛化（Out-of-Distribution Generalization）**：把在 Reddit 论坛帖子（TL;DR）上训好的 DPO 和 PPO 模型，直接拉去给 **CNN/DailyMail 新闻文章**写摘要（完全没见过的领域）。结果 DPO 依然大幅领先 PPO，证明 DPO 并没有“死记硬背”训练集，而是真正学到了可迁移的摘要质量偏好。
2. **人类验证 GPT-4 裁判**：随机抽样请真人标注员盲测，发现 GPT-4 裁判与人类裁判的一致率高达 70%+，几乎和人类标注员之间的一致率持平，验证了评测结论的可靠性。

---

## IV 小结与回顾：如何多视角理解 DPO

在切入源码之前，让我们像高手复盘武功招式一样，停下来从**四个不同的视角**把 DPO 重新看一遍。当你能用这四种语言自如地解释 DPO 时，它的底层原理就已经彻底刻进你的骨子里了。

### 1. 数学与优化视角：从公式与梯度获得直觉

把 DPO 的损失和梯度摆在一起看：
- **Loss**：$-\log \sigma\Big(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\Big)$
- **梯度**：以 $\sigma\big(\hat{r}_\theta(y_l) - \hat{r}_\theta(y_w)\big)$ 为动态权重，向上推 $\log \pi_\theta(y_w \mid x)$、向下压 $\log \pi_\theta(y_l \mid x)$。

从优化视角看，DPO 本质上是一种**带参考锚点、带自适应错题加权的对比分类损失（Contrastive Binary Cross-Entropy）**。没有采样、没有高方差的策略梯度、没有双层博弈（Actor-Critic），只是一个极其光滑、良态的监督式梯度下降问题。

### 2. 强化学习视角：为什么说“Your Language Model is Secretly a Reward Model”

传统 RLHF 把“评价好坏（Reward Model）”和“采取行动（Policy）”拆成两个割裂的大脑：先教裁判怎么打分，再让演员看着裁判脸色反复排练。

DPO 揭示了一个深刻的对偶关系：**只要给定参考基线 $\pi_{\text{ref}}$ 和温度 $\beta$，演员的策略 $\pi_\theta$ 本身就等价于一个裁判 $\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$**。
- 如果新模型 $\pi_\theta$ 相比老模型 $\pi_{\text{ref}}$ 大幅提升了某句回答的概率，说明它内心给这句话打了高分；
- 如果大幅压低了某句回答的概率，说明它内心给这句话打了负分。

因此，**直接用人类偏好去训练这个“隐式裁判”准确地区分好坏回答，等价于一步到位地求出了 KL 约束下的最优强化学习策略！**

### 3. 概率分布与“橡皮筋”视角：理解 $\beta$ 与 $\pi_{\text{ref}}$

把所有可能回答想象成一片起伏的地形图，高度代表概率：
- **$\pi_{\text{ref}}$ 是初始地形**：它保留了预训练和 SFT 带来的语法、逻辑、世界知识和多样表达。
- **DPO 是在重塑地形**：把人类喜欢的山峰（$y_w$）拔高，把人类讨厌的洼地（$y_l$）挖深。
- **$\beta$ 是地壳的硬度（橡皮筋的弹力）**：
  - $\beta$ 很大（如 `0.5`）：地壳很硬，哪怕给偏好信号，地形也只微调一点点，非常保守安全；
  - $\beta$ 很小（如 `0.05` 或 `0.1`）：地壳很软，模型会非常激进地迎合偏好数据，但过小容易过拟合、忘掉原本的通用能力。

### 4. 系统与工程视角：DPO 到底省掉了哪些开销

把 PPO 和 DPO 放到 GPU 集群上对比，差距一目了然：

| 对比维度 | 传统 RLHF（PPO） | DPO |
| :--- | :--- | :--- |
| **需要加载的大模型数量** | **4 个**（Actor、Critic、Ref、RM） | **2 个**（Policy、Ref，且 Ref 无需梯度和半精度即可） |
| **训练中是否需要在线生成文本** | **需要**（极慢，占大量时间） | **不需要**（纯静态数据前向+反向，和 SFT 一样快） |
| **训练稳定性与调参难度** | 极难调参，极易 Reward Hacking 崩溃 | 非常稳定，核心超参基本只有 `lr` 和 `beta` |
| **数据利用率** | 在线采样，支持探索新回答 | 离线静态偏好对，依赖数据分布质量 |

> **Recap**：到这里，你已经彻底打通了 DPO 论文的全部理论脉络！接下来最激动人心的时刻到了——打开 [`direct-preference-optimization`](https://github.com/eric-mitchell/direct-preference-optimization)，亲眼看看上面这些数学公式，是如何一行行变成能跑起来的 PyTorch 代码的。

---

## V 深入官方源码：逐文件拆解 `direct-preference-optimization` 仓库

很多代码基础一般的同学，打开一个 GitHub 仓库最容易犯的错，就是按文件名首字母一个个从第 1 行硬啃到最后一行——看两页就被各种工程杂活绕晕了。

读源码的正确姿势是：**先看全景地图，再跟着“一条数据从出生到更新权重”的生命周期一路追下去**。好消息是，DPO 作者写的这份官方仓库（[`direct-preference-optimization`](https://github.com/eric-mitchell/direct-preference-optimization)）极其干净克制，核心 Python 代码一共只有 **4 个文件**，总计不到 1200 行！

### 仓库全景地图：4 个核心文件 + 配置目录各自干什么

| 文件 / 目录 | 代码行数 | 角色定位（人话翻译） |
| :--- | :---: | :--- |
| [config/](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/config/config.yaml) | YAML 配置 | **实验菜单**：用 Hydra 管理超参数，不改代码就能切换模型（GPT-2 / Pythia / Llama）、Loss（SFT / DPO）和学习率。 |
| [preference_datasets.py](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/preference_datasets.py) | 386 行 | **洗菜切菜工（数据流水线）**：下载 Anthropic-HH、SHP、StackExchange 数据集，统一整理格式、分词、截断、打上 `-100` 掩码并拼成一个个 Batch。 |
| [train.py](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/train.py) | 118 行 | **总指挥官（程序入口）**：读取配置、把 `policy` 和 `reference_model` 两个模型加载进内存、灌入 SFT 权重，然后拉起单卡或多卡训练进程。 |
| [trainers.py](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py) | 545 行 | **算法心脏（核心实现）**：实现 `_get_batch_logps`、`concatenated_forward`、`preference_loss`（DPO/cDPO/IPO），以及完整的训练、评估、保存、多卡 FSDP 逻辑。 |
| [utils.py](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/utils.py) | 175 行 | **后勤工具箱**：关掉 Dropout、按卡切片数据、找空闲端口、张量补齐（Padding）、多卡聚合指标（`all_gather`）等杂活函数。 |

在钻进每一行代码之前，先看懂这张**全仓库数据流全景图**：

```mermaid
flowchart TD
    A["原始数据集 (hh / shp / se) — preference_datasets.py"] --> B["tokenize_batch_element：分词、截断、Prompt 标为 -100"]
    B --> C["get_collate_fn：Prompt 左填充 / 回答右填充 -> Batch"]
    C --> D["train.py：加载同源 SFT 权重到 policy (可训练) 与 reference_model (冻结)"]
    D --> E["concatenated_inputs：将 chosen 与 rejected 沿 batch 维拼成 2B"]
    E --> F1["policy 前向 + _get_batch_logps -> policy_chosen/rejected_logps"]
    E --> F2["torch.no_grad 下 reference_model 前向 -> ref_chosen/rejected_logps"]
    F1 --> G["preference_loss (trainers.py L45-87)：计算 DPO Loss 与隐式奖励"]
    F2 --> G
    G --> H["loss.backward() -> clip_gradient() -> optimizer.step()：仅更新 policy"]
```

盯着这张图记住主线，下面我们顺着流水线，一关一关把代码拆得明明白白。

---

### 5.1 配置系统（`config/` + Hydra）：不改代码怎么切换模型、数据集和 Loss？

打开 [config/config.yaml](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/config/config.yaml)，你会发现这个项目使用了 Facebook 开源的 **Hydra** 配置框架。对小白来说，只需要理解它的一个特点：**YAML 文件里写默认值，命令行里写 `key=value` 就能动态覆盖！**

在 `config/` 下有三层配置：
1. **全局训练配置**（[config/config.yaml](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/config/config.yaml)）：
   - `lr: 5e-7`：注意这个极小的学习率！大模型微调（尤其是 DPO）学习率通常比常规深度学习小两三个数量级，步子迈大了直接把语言能力扯碎。
   - `optimizer: RMSprop`：注释里专门解释了为什么默认用 `RMSprop` 而不是 `Adam`——效果和 Adam 差不多，但省了一半优化器状态显存（只需要存二阶矩，不需要存一阶动量）！
   - `warmup_steps: 150`：前 150 步线性把学习率从接近 0 慢慢热身到 `lr`，防止刚开始梯度太猛。
   - `max_length: 512`、`max_prompt_length: 256`：整条样本（提问+回答）最多 512 个 token，其中提问最多占 256 个 token。
   - `eval_every: 20_000`：**注意单位是样本数（examples），不是步数（steps）！**
2. **模型配置**（如 [config/model/pythia28.yaml](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/config/model/pythia28.yaml)、[config/model/gpt2-large.yaml](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/config/model/gpt2-large.yaml)）：
   - `policy_dtype: float32`（策略模型默认用 32 位全精度存权重，保证更新精确）；
   - `reference_dtype: float16`（参考模型只做推理不求梯度，直接用半精度省一半显存！）；
   - `block_name`（如 `GPT2Block`、`GPTNeoXLayer`、`LlamaDecoderLayer`）：给多卡 FSDP 指明“按哪个 Transformer 层来切分模型”。
3. **损失函数配置**（[config/loss/sft.yaml](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/config/loss/sft.yaml) 和 [config/loss/dpo.yaml](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/config/loss/dpo.yaml)）：
   - `dpo.yaml` 里定义了 `beta: ???`（三个问号表示**必填项**，命令行不传 `loss.beta=0.1` 就会直接报错提醒你）、`label_smoothing: 0`（对应 cDPO）和 `reference_free: false`。

---

### 5.2 数据流水线（`preference_datasets.py`）：从原始对话到模型能吃的 Tensor

打开 [preference_datasets.py](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/preference_datasets.py)，它的任务是把千奇百怪的原始数据集，统统变成 PyTorch 神经网络能直接做矩阵乘法的整数张量。

#### 1. 统一的数据格式约定：`responses`、`pairs` 与 `sft_target`

不管原始数据来自 Anthropic-HH、Stanford Human Preferences（SHP）还是 StackExchange（SE），作者强行要求每个数据加载函数都返回**同一个字典结构**（见 `get_hh` 注释 [L123-133](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/preference_datasets.py#L123-L133)）：

```python
{
    'prompt1': {
        'responses': List[str],        # 针对这个提问的所有候选回答列表
        'pairs': List[Tuple[int, int]],# 偏好对列表，(好回答下标, 坏回答下标)
        'sft_target': str              # 阶段一跑 SFT 时要模仿的那条标准好回答
    },
    ...
}
```

> **Thinking**：为什么要把同一个 `prompt` 下的多条回答和偏好对归并在一起？
> 因为像 StackExchange 这种问答社区，一个问题下面可能有 5 个不同点赞数的回答，两两配对能组出 $C_5^2 = 10$ 组偏好对（见 `get_se` [L74-77](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/preference_datasets.py#L74-L77)）。而像 SHP 数据集，作者还在 [L104-106](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/preference_datasets.py#L104-L106) 偷偷做了一个很讲究的数据清洗：`if score_ratio < 2: continue`——只保留好回答点赞数至少是坏回答 2 倍以上的清晰样本，过滤掉含糊不清的噪声偏好对！

#### 2. `tokenize_batch_element`：截断策略、EOS 拼接与核心密码 `-100`

这是新手最容易迷糊、但也最关键的函数（[L214-277](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/preference_datasets.py#L214-L277)）。我们一步步跟着它走：

1. **分别分词 + 补上结束符 EOS**（[L225-237](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/preference_datasets.py#L225-L237)）：
   先把 `prompt`、`chosen`、`rejected` 分别切成 token ID 列表，然后**只在回答末尾**追加 `tokenizer.eos_token_id`（End-Of-Sequence 结束符），告诉模型“说到这里就该闭嘴停下来了”。
2. **聪明的截断策略（先砍提问，实在不行再砍回答）**（[L241-253](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/preference_datasets.py#L241-L253)）：
   如果 `prompt + 较长回答` 超过了 `max_length`（比如 512）：
   - 先截断 `prompt` 到 `max_prompt_length`（256）。并且这里区分了两种模式（见 [L319](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/preference_datasets.py#L319)）：
     - 如果是 **多轮对话 `hh`**：用 `keep_end`（保留**后半段**，因为最近这一轮用户说了什么最重要！）；
     - 如果是 **问答帖 `shp` / `se`**：用 `keep_start`（保留**前半段**，因为主旨通常写在开头）。
   - 如果砍完 prompt 还是超长，最后才忍痛截断 `chosen` 和 `rejected` 回答。
3. **构造标签 `labels`——为什么把 Prompt 部分全部涂成 `-100`？**（[L256-261](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/preference_datasets.py#L256-L261)）：

```python
chosen_sequence_tokens = {k: prompt_tokens[k] + chosen_tokens[k] for k in chosen_tokens}
chosen_sequence_tokens['labels'] = chosen_sequence_tokens['input_ids'][:]
chosen_sequence_tokens['labels'][:len(prompt_tokens['input_ids'])] = [-100] * len(prompt_tokens['input_ids'])
```

> **Question**：为什么 `labels` 要把前面属于 `prompt` 的那一段统统改成 `-100`？
>
> **答**：回想第 0.1 节的公式，我们要算的是**条件对数概率** $\log \pi_\theta(y \mid x)$——也就是**在已知提问 $x$ 的前提下，只算回答 $y$ 这部分每个 token 的对数概率之和**！
> 我们并不需要模型去预测“用户会问什么问题”，也不应该在用户的提问文本上算 Loss！在 PyTorch 生态里，`-100` 是约定俗成的“**忽略掩码（ignore_index）**”。把提问部分的标签全部填成 `-100`，后面算对数概率时就会精准地只累加回答部分的 token，把提问部分彻底屏蔽掉！

#### 3. `get_collate_fn`：为什么 `prompt` 要“左填充（flip）”，而回答要“右填充”？

在 [L180-211](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/preference_datasets.py#L180-L211) 里，有一段看起来特别魔幻的代码：

```python
if 'prompt' in k:
    to_pad = [torch.LongTensor(ex[k][::-1]) for ex in batch] # 先把序列倒过来！
...
padded_batch[k] = pad_sequence(to_pad, batch_first=True, padding_value=padding_value)
if 'prompt' in k:
    padded_batch[k] = padded_batch[k].flip(dims=[1])         # 补齐后再翻回去！
```

> **Thinking**：作者为什么要把 `prompt` 先倒序、补齐、再翻回来，折腾这一圈实现**左填充（Left Padding）**，而 `chosen` 和 `rejected` 却是正常的**右填充（Right Padding）**？
>
> **答**：因为 `prompt_input_ids` 在评估阶段会被直接喂给 `model.generate()` 让模型**批量续写**！
> 想象两句长短不一的提问同时送进 GPU 生成：
> - 如果右填充：`[你, 好, <PAD>, <PAD>]` ——模型续写时，紧接着 `<PAD>` 后面往外吐字，注意力全乱套了！
> - 如果左填充：`[<PAD>, <PAD>, 你, 好]` ——两句提问的**最后一个真实词全都齐刷刷对齐在最右边**，模型顺理成章就能紧挨着右边批量往下吐字！
> 而 `chosen` 和 `rejected` 只需要做一次前向计算概率（不需要续写），所以用常规的右填充即可，并且 `labels` 的填充值同样是 `-100`，确保填充位完全不参与 Loss 计算。

---

### 5.3 启动入口（`train.py`）：两个一模一样的模型是如何诞生的

打开 [train.py](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/train.py)，整个文件只有 118 行，结构一目了然。盯紧 [L80-103](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/train.py#L80-L103) 这段核心初始化逻辑：

```python
policy = transformers.AutoModelForCausalLM.from_pretrained(
    config.model.name_or_path, ..., torch_dtype=policy_dtype, **model_kwargs)
disable_dropout(policy)

if config.loss.name in {'dpo', 'ipo'}:
    reference_model = transformers.AutoModelForCausalLM.from_pretrained(
        config.model.name_or_path, ..., torch_dtype=reference_dtype, **model_kwargs)
    disable_dropout(reference_model)
else:
    reference_model = None
```

这段短短 15 行代码里藏着三个非常重要的工程细节：

1. **SFT 与 DPO 共享同一套入口**：当 `loss=sft` 时，根本不加载 `reference_model`（设为 `None`）；只有 `loss` 是 `dpo` 或 `ipo` 时，才会多加载一份 `reference_model`。
2. **为什么要调用 `disable_dropout(policy)` 和 `disable_dropout(reference_model)`？**（实现见 [utils.py L99-103](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/utils.py#L99-L103)）
   > **Tips**：Dropout 会在训练时随机把一部分神经元置零。如果开着 Dropout 跑 DPO，哪怕在 Step 0 两个模型权重完全相同，前向传播时随机丢掉的神经元不一样，也会导致 `policy_logps` 和 `reference_logps` 平白无故产生随机噪声差值，严重干扰精细的 KL 约束！所以官方实现干脆把两个模型的 Dropout 概率 `module.p` 全部设为 `0`。
3. **加载 SFT 权重（`model.archive`）**（[L96-103](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/train.py#L96-L103)）：
   跑阶段二（DPO）时，我们在命令行传入阶段一训好的 `policy.pt` 路径。代码会把这份 SFT 权重**同时加载给 `policy` 和 `reference_model`**！从此它们站在完全相同的起跑线 $\pi^{\text{SFT}}$ 上出发——随后 `reference_model` 设为 `.eval()` 彻底冻住，只有 `policy` 开始奔跑。

---

### 5.4 算法心脏（`trainers.py`）：把论文公式翻译成 30 行 PyTorch 代码

现在来到全仓库含金量最高的文件：[trainers.py](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py)。我们按执行顺序，把最核心的 4 个函数逐行吃透。

#### 1. `concatenated_inputs` & `concatenated_forward`：把好坏回答拼在一起，一次前向算完

位置：[trainers.py L118-142](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py#L118-L142) 与 [L210-220](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py#L210-L220)。

```python
def concatenated_forward(self, model, batch):
    concatenated_batch = concatenated_inputs(batch)
    all_logits = model(
        concatenated_batch['concatenated_input_ids'],
        attention_mask=concatenated_batch['concatenated_attention_mask']
    ).logits.to(torch.float32)
    all_logps = _get_batch_logps(all_logits, concatenated_batch['concatenated_labels'], average_log_prob=False)
    chosen_logps = all_logps[:batch['chosen_input_ids'].shape[0]]
    rejected_logps = all_logps[batch['chosen_input_ids'].shape[0]:]
    return chosen_logps, rejected_logps
```

> **Thinking**：为什么不先调用一次 `model(chosen)`，再调用一次 `model(rejected)`，反而要多写一个 `concatenated_inputs` 把它们沿 batch 维度拼成一个大小为 `2 * B` 的大 batch 再拆开？
>
> **答**：作者在注释里给了解释——**为了多卡 FSDP 的速度！** 在 FSDP 分布式训练中，每做一次前向传播都要在多张 GPU 之间做一次参数聚合通信（All-Gather）。如果好回答和坏回答分两次前向，通信开销直接翻倍！把它们补齐到相同最大长度 `max_length` 后沿 `dim=0` 拼成一块，就能**一次前向全算完**，前半段 `[:B]` 是 `chosen_logps`，后半段 `[B:]` 是 `rejected_logps`！另外注意 `.logits.to(torch.float32)`：哪怕模型用半精度前向，算对数概率前也会升回 `float32` 保证数值精度不溢出。

#### 2. `_get_batch_logps`：最容易让小白晕车的 shift 对齐与 `torch.gather`

位置：[trainers.py L90-115](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py#L90-L115)。这 15 行代码是全仓库唯一有点绕的 PyTorch 张量操作，我们用**一个具体的小例子**彻底把它拆平！

先看原代码：
```python
def _get_batch_logps(logits: torch.FloatTensor, labels: torch.LongTensor, average_log_prob: bool = False):
    assert logits.shape[:-1] == labels.shape

    labels = labels[:, 1:].clone()
    logits = logits[:, :-1, :]
    loss_mask = (labels != -100)

    # dummy token; we'll ignore the losses on these tokens later
    labels[labels == -100] = 0

    per_token_logps = torch.gather(logits.log_softmax(-1), dim=2, index=labels.unsqueeze(2)).squeeze(2)

    if average_log_prob:
        return (per_token_logps * loss_mask).sum(-1) / loss_mask.sum(-1)
    else:
        return (per_token_logps * loss_mask).sum(-1)
```

我们来画一张“微观透视表”！假设 `batch_size = 1`，词表大小 `V = 1000`，输入序列只有 4 个 token：`[你, 好, 世, 界]`（前 2 个字是 prompt，后 2 个字是回答），对应的 `labels` 是 `[-100, -100, 世(id=52), 界(id=88)]`。

- **第一步：错位对齐（Shift）**（L103-104）
  记住自回归语言模型的规则：**第 $t$ 个位置输出的 `logits[:, t, :]`，预测的是第 $t+1$ 个位置的词！**
  - 位置 0（输入 `你`）的预测 $\rightarrow$ 对应位置 1 的真实词（`好`，标签 `-100`）；
  - 位置 1（输入 `好`）的预测 $\rightarrow$ 对应位置 2 的真实词（`世`，标签 `52`）；
  - 位置 2（输入 `世`）的预测 $\rightarrow$ 对应位置 3 的真实词（`界`，标签 `88`）；
  - 位置 3（输入 `界`）的预测 $\rightarrow$ 后面已经没有真实词了，扔掉！
  所以：`logits` 砍掉最后一个位置（`[:, :-1, :]`），`labels` 砍掉第一个位置（`[:, 1:]`）。
  此时对齐后的 3 个位置变为：
  - `labels`：`[-100, 52, 88]`（形状 `[1, 3]`）
  - `loss_mask = (labels != -100)`：`[False, True, True]`（即 `[0, 1, 1]`）

- **第二步：为什么把 `-100` 临时替换成 `0`？**（L108）
  接下来我们要用 `torch.gather` 根据 `labels` 里的 token 编号去词表里“查表取值”。如果你把索引 `-100` 直接传给 `torch.gather`，PyTorch 会立刻报**数组越界崩溃**！
  所以作者先用 `loss_mask` 记下哪些位置是有效回答，然后把 `-100` 临时改成一个合法的哑元索引 `0`（变成 `[0, 52, 88]`），等查完表再用 `loss_mask` 乘以 0 把它抹掉！太机智了！

- **第三步：`log_softmax` + `torch.gather` 查表**（L110）
  - `logits.log_softmax(-1)`：沿着最后一个维度（词表维 `V=1000`）做对数 Softmax，把每个位置对 1000 个词的原始打分，变成合法的 1000 个对数概率，形状仍是 `[B, L-1, V]`。
  - `torch.gather(..., dim=2, index=labels.unsqueeze(2)).squeeze(2)`：翻译成人话就是“**在每个位置上，不要那 1000 个词的全部概率，只把真实回答里那个词（如第 52 号词、第 88 号词）对应的对数概率精准抠出来！**”
  - 抠出来后的 `per_token_logps` 形状变成 `[B, L-1]`，比如 `[-3.1, -0.8, -1.2]`。

- **第四步：乘掩码并求和**（L115）
  因为 `average_log_prob=False`，所以计算：
  `([-3.1, -0.8, -1.2] * [0, 1, 1]).sum(-1)` $= 0 + (-0.8) + (-1.2) = \mathbf{-2.0}$！
  这就是整条回答的精确条件对数概率 $\log \pi_\theta(y \mid x) = \sum_{t=1}^T \log \pi_\theta(y_t \mid x, y_{<t})$，形状为 `[B]`！

> **Tips**：注意看 `average_log_prob=False`！官方 DPO 严格遵循论文，对回答里所有 token 的对数概率做**求和（sum）**而不是求平均（mean）。因为只有求和才严格对应序列联合概率的对数 $\log \prod_t p_t = \sum_t \log p_t$，数学推导里的闭式解才严格成立。（不过这也埋下了一个后来学术界热议的伏笔：长回答求和项多，容易产生长度偏好偏差，第 VII 章讲 SimPO 时我们会再提它！）

#### 3. `preference_loss`：原汁原味的 DPO、cDPO 与 IPO 都在这 15 行里

位置：[trainers.py L45-87](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py#L45-L87)。把前面第 II 章的论文公式摆在旁边，逐行对照着读这段代码，简直是一种享受：

```python
def preference_loss(policy_chosen_logps, policy_rejected_logps,
                    reference_chosen_logps, reference_rejected_logps,
                    beta, label_smoothing=0.0, ipo=False, reference_free=False):

    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = reference_chosen_logps - reference_rejected_logps

    if reference_free:
        ref_logratios = 0

    logits = pi_logratios - ref_logratios  # 即 log(π(y_w)/π_ref(y_w)) - log(π(y_l)/π_ref(y_l))

    if ipo:
        losses = (logits - 1/(2 * beta)) ** 2  # IPO Loss (Azar et al., 2023 Eq. 17)
    else:
        # label_smoothing=0 时退化为原论文 Eq. 7: -F.logsigmoid(beta * logits)
        # label_smoothing>0 时为 Conservative DPO (cDPO)
        losses = -F.logsigmoid(beta * logits) * (1 - label_smoothing) \
                 - F.logsigmoid(-beta * logits) * label_smoothing

    chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps).detach()
    rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps).detach()

    return losses, chosen_rewards, rejected_rewards
```

让我们把这几行代码和论文彻底焊死：
- **L70–76**：算出了 $\text{logits} = \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}$。如果开启 `reference_free=True`，相当于假设参考模型是个均匀分布，所有回答概率相等，于是 `ref_logratios = 0`（但在实践中通常不如带参考模型稳健）。
- **L82（DPO 核心一行）**：当 `label_smoothing = 0.0` 时，第二项乘以 0 直接消失，剩下：
  ```python
  losses = -F.logsigmoid(beta * logits)
  ```
  **这就是整篇 NeurIPS 2023 里程碑论文的 Eq. 7！** 注意作者用了 `F.logsigmoid(x)` 而不是 `torch.log(torch.sigmoid(x))`，因为在数值计算上 `logsigmoid` 做了防溢出优化，当 `x` 是很大的负数时不会算出 `log(0) = -inf` 导致梯度变 `NaN`。
- **L84–85（隐式奖励监控）**：
  还记得论文里的隐式奖励定义 $\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$ 吗？这里完完整整地算了出来，并加上 `.detach()` 脱离计算图，专门用来给开发者监控“模型心里给好回答和坏回答各打了几分”！

#### 4. `get_batch_metrics` 与 `train` 循环：梯度累积、梯度裁剪与 WandB 监控指标

在 [trainers.py L223-270](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py#L223-L270) 的 `get_batch_metrics` 中，除了把 SFT（`losses = -policy_chosen_logps`，L262）和 DPO 统一起来之外，还计算了四个**黄金监控指标**（L244-253）：

1. **`rewards/chosen`**（好回答的隐式奖励均值）：理想情况下应该稳步上升（或至少保持在相对高于 rejected 的位置）。
2. **`rewards/rejected`**（坏回答的隐式奖励均值）：理想情况下应该明显下降，变成越来越负的数。
3. **`rewards/margins`**（$= \text{chosen\_rewards} - \text{rejected\_rewards}$）：**最核心的进度条！** 从 `0` 起步，健康训练时应该持续平稳增大，说明模型越来越能拉开好坏回答的差距。
4. **`rewards/accuracies`**（`chosen_rewards > rejected_rewards` 的比例）：隐式奖励模型判断对偏好方向的准确率！从 `0.5` 起步，健康训练时在训练集上会爬升到 `0.85~0.95+`，在验证集（`eval`）上通常会稳定在 `0.65~0.75+`。

而在 `train()` 主循环（[trainers.py L355-394](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py#L355-L394)）里，有三个小白必懂的标准工程动作：
- **梯度累积（Gradient Accumulation，L360-365）**：如果你的显卡显存不够，一次塞不下 `batch_size=64`，可以把 `gradient_accumulation_steps` 设为 `8`。代码会把一个大 batch 切成 8 个小 microbatch，每次算出 `loss / 8` 做一次 `.backward()` 把梯度先攒在显存里，攒够 8 次之后，才统一调用一次 `optimizer.step()` 更新权重，达到和真·大 batch 完全等价的数学效果！
- **梯度裁剪（Gradient Clipping，L369）**：调用 `clip_grad_norm_(..., max_grad_norm=10.0)`，给梯度长度戴个紧箍咒，防止偶尔遇到一条奇葩脏样本产生巨大梯度把模型权重一步炸飞。
- **定期评估与存档（L291-353）**：每练够 `eval_every` 条样本，就切到 `.eval()` 模式在测试集上跑一遍指标，并把 `policy.pt`、`optimizer.pt`、`scheduler.pt` 存进 `step-XXXX/` 文件夹；全部训完后再存一份到 `LATEST/`。

---

### 5.5 工具箱与多卡训练（`utils.py` + 三种 Trainer）：小白怎么选？

作者在 `trainers.py` 里一共写了三个 Trainer 类，继承关系非常简单：

```
BasicTrainer (基础全能版，单卡首选)
 ├── FSDPTrainer (PyTorch 原生全分片数据并行，多卡主力)
 └── TensorParallelTrainer (实验性张量并行，一般不推荐)
```

- **单卡（比如笔记本 / 单张消费级显卡）**：直接用默认的 `trainer=BasicTrainer`。即使有多张卡，它也能通过 `device_map='balanced'` 把模型按层劈开塞进多张卡里扩大显存（但不会并行加速）。
- **多卡集群（如 4×A100 / 8×A100）**：用 `trainer=FSDPTrainer`，并强烈建议配合两个显存加速利器（见 [trainers.py L457-485](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py#L457-L485)）：
  - **混合精度**：`model.fsdp_policy_mp=bfloat16`，官方实测可提速约 50%；
  - **激活检查点（Activation Checkpointing）**：`activation_checkpointing=true`，用“反向传播时重算前向激活值”的时间换取大幅显存节省，让你能在有限显存里塞下更大的 batch size。
  - **关闭评估期生成**：`sample_during_eval=false`，因为 FSDP 在生成文本时需要反复聚合全量参数，会非常慢。

---

## VI 从理论到实战：手把手应用 DPO（含避坑指南与调参手册）

看懂了原理和源码，现在让我们真正把它用起来！这一章会给你一套**可以直接照抄的实战流程**、**接入自己数据集的最小模板**，以及我逐行审阅这个仓库代码时专门替你挖出来的**几个真实代码小坑**。

### 6.1 完整两阶段实战流程：为什么一定要先 SFT，再 DPO？

> **Question**：我手头直接有一个预训练基座模型（比如 Llama 或 GPT-2）和一份偏好数据集，能不能跳过 SFT，直接拿基座模型跑 DPO？

**强烈不建议跳过 SFT！** 看看原论文第 4 节和官方 [README.md L28](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/README.md#L28) 的忠告：
DPO 的数学推导有一个隐含前提——**偏好数据 $(y_w, y_l)$ 最好来自参考模型 $\pi_{\text{ref}}$ 自己的分布（in-distribution）**。如果直接拿没做过 SFT 的预训练基座模型当 $\pi_{\text{ref}}$，它根本没见过对话格式（`\n\nHuman: ... \n\nAssistant:`），对好回答和坏回答给出的概率都低得离谱，分布严重错位。
所以，官方标准流程永远是两步走：

#### Step 1：先跑 SFT（让模型先适应数据格式与分布）

官方多卡示例（以 Pythia-2.8B + Anthropic-HH 为例）：
```bash
python -u train.py \
  model=pythia28 \
  datasets=[hh] \
  loss=sft \
  exp_name=anthropic_sft_pythia28 \
  gradient_accumulation_steps=2 \
  batch_size=64 \
  eval_batch_size=32 \
  trainer=FSDPTrainer \
  sample_during_eval=false \
  model.fsdp_policy_mp=bfloat16
```

跑完后，日志里会打印出本地保存路径，里面会有一个 `.../LATEST/policy.pt`。

#### Step 2：再跑 DPO（加载刚刚训好的 SFT 权重）

把 `loss` 换成 `dpo`，指定 `loss.beta=0.1`，再把 `model.archive` 指向 Step 1 产出的 `policy.pt`：
```bash
python -u train.py \
  model=pythia28 \
  datasets=[hh] \
  loss=dpo \
  loss.beta=0.1 \
  model.archive=/path/to/your/sft/LATEST/policy.pt \
  exp_name=anthropic_dpo_pythia28 \
  gradient_accumulation_steps=2 \
  batch_size=64 \
  eval_batch_size=32 \
  trainer=FSDPTrainer \
  sample_during_eval=false \
  model.fsdp_policy_mp=bfloat16
```

> **Tips（如果你只有单张 8GB~16GB 消费级显卡，比如 RTX 4060 / 5060，怎么先跑通最小实验？）**：
> 千万别一上来就跑 Pythia-2.8B 或 6.9B，显存会直接 OOM！新手练手强烈建议用 **GPT-2 小模型 + `BasicTrainer` + `debug=true`（免去配置 WandB） + 少量样本**先跑通全流程：
> ```bash
> # 1) 极速跑通 SFT（仅用 2000 条样本验证链路）
> python -u train.py model=blank_model model.name_or_path=gpt2 datasets=[hh] loss=sft exp_name=test_gpt2_sft batch_size=8 gradient_accumulation_steps=4 eval_batch_size=8 n_examples=2000 n_eval_examples=64 eval_every=1000 trainer=BasicTrainer sample_during_eval=false wandb.enabled=false
>
> # 2) 加载 SFT 产出的 LATEST/policy.pt 跑通 DPO
> python -u train.py model=blank_model model.name_or_path=gpt2 datasets=[hh] loss=dpo loss.beta=0.1 model.archive=.cache/<你的用户名>/test_gpt2_sft_xxx/LATEST/policy.pt exp_name=test_gpt2_dpo batch_size=8 gradient_accumulation_steps=4 eval_batch_size=8 n_examples=2000 n_eval_examples=64 eval_every=1000 trainer=BasicTrainer sample_during_eval=false wandb.enabled=false
> ```
> 等你亲眼看到第 0 步 DPO Loss 从 `0.693` 稳步下降、`rewards/accuracies` 爬升，再换大一点的模型或用现代生态库（如 HuggingFace **TRL** 的 `DPOTrainer` + **LoRA/QLoRA**，能在单张 8GB 显卡上轻松微调 7B 模型！）去跑生产级任务。

---

### 6.2 如何接入你自己的业务数据：10 分钟修改 `preference_datasets.py`

假设你想用自己的客服对话、代码审查或写作风格数据来训 DPO，只需要在 [preference_datasets.py](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/preference_datasets.py) 里做两件事：

**第一步**：照着 `get_hh` 写一个数据读取函数（比如从本地 JSONL 文件读取每条包含 `prompt`、`chosen`、`rejected` 的数据）：

```python
import json

def get_my_data(split: str, silent: bool = False, cache_dir: str = None):
    filepath = f"my_data_{split}.jsonl"  # 准备 my_data_train.jsonl 和 my_data_test.jsonl
    data = defaultdict(lambda: defaultdict(list))
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            prompt = "\n\nHuman: " + row["prompt"] + "\n\nAssistant:"
            chosen = " " + row["chosen"]
            rejected = " " + row["rejected"]
            n_responses = len(data[prompt]["responses"])
            data[prompt]["pairs"].append((n_responses, n_responses + 1))
            data[prompt]["responses"].extend([chosen, rejected])
            data[prompt]["sft_target"] = chosen
    return data
```

**第二步**：在 `get_dataset()`（[preference_datasets.py L163-177](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/preference_datasets.py#L163-L177)）里加一个分支注册它：

```python
elif name == 'my_data':
    data = get_my_data(split, silent=silent, cache_dir=cache_dir)
```

之后在命令行直接传 `datasets=[my_data]` 就能无缝训练 SFT 和 DPO 了！

---

### 6.3 核心超参数调优与“看曲线诊断”指南

DPO 虽然比 PPO 好调十倍，但掌握下面这 4 个核心超参的脾气，能让你少走 90% 的弯路：

1. **`loss.beta`（最核心超参，推荐起步值 `0.1`）**：
   - 常用区间：`0.1 ~ 0.5`。
   - 数据集质量高、想让模型风格转变明显（如对话、情感）：选偏小的 `0.1`。
   - 数据集有噪声、或生怕模型忘掉原有代码/数学推理能力：调大到 `0.2 ~ 0.5`，把橡皮筋拉紧。
2. **`lr`（学习率，默认 `5e-7`）**：
   - DPO 对学习率比较敏感，全参数微调通常在 `1e-7 ~ 1e-6` 之间；如果你在外部框架里用 LoRA 微调，因为只改少量适配器参数，学习率通常需要放大到 `5e-6 ~ 5e-5`。
3. **`n_epochs`（训练轮数，默认 `1`）**：
   - 宁少勿多！DPO 非常容易在 1~2 个 epoch 内就迅速过拟合偏好数据。通常 1 个 epoch 效果就最好，最多不超过 2~3 个 epoch。
4. **看懂训练曲线（体检手册）**：
   - **健康曲线**：`loss/train` 从 `0.693` 平滑下降；`rewards/margins` 稳步上升；`rewards/accuracies` 训练集升向 `0.9+`、验证集升向 `0.7+`。
   - **危险信号（过拟合 / 崩坏）**：如果发现 `logps/chosen` 和 `logps/rejected` **双双暴跌**（都在狂掉，只是坏回答掉得比好回答更快），虽然 `margin` 和 `loss` 看起来还在变好，但模型可能已经开始丧失生成好回答的能力了！这时候要立刻**调小学习率、调大 `beta`、减少 epoch，或者开启 `label_smoothing`（cDPO）**。

---

### 6.4 真实踩坑清单：这个官方仓库里藏着 3 个隐藏小坑！

在逐行读完 [`direct-preference-optimization`](https://github.com/eric-mitchell/direct-preference-optimization) 的源码后，我专门替你标出三个**官方 README 没明说、但你一运行就可能撞上的真坑**：

1. **Windows 运行直接报 `ModuleNotFoundError: No module named 'resource'`**
   - **定位**：[train.py L15](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/train.py#L15) 顶部写了 `import resource`，而它其实只在多卡 FSDP 模式（L108-109 调整 Linux 文件描述符上限）里才用到。
   - **解法**：如果你在 Windows 上直接跑单卡 `BasicTrainer`，把 `import resource` 挪进 `if 'FSDP' in config.trainer:` 分支内部即可（或者在 WSL2 / Linux 环境中运行）。
2. **不传 `model=...` 时 Hydra 会报错找不到 `blank_model_fp32`**
   - **定位**：[config/config.yaml L90](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/config/config.yaml#L90) 默认写的是 `- model: blank_model_fp32`，但 `config/model/` 目录下实际文件名叫 `blank_model.yaml`。
   - **解法**：命令行始终显式传 `model=blank_model`（或 `model=gpt2-large`、`model=pythia28` 等已有配置名）。
3. **README 说传 `loss=ipo` 可跑 IPO，但缺少 `config/loss/ipo.yaml`**
   - **定位**：`trainers.py` 里确实写好了 IPO 的 Loss（L78-79），但 `config/loss/` 目录下只放了 `dpo.yaml` 和 `sft.yaml`。
   - **解法**：如果想体验 IPO，在 `config/loss/` 下新建一个 `ipo.yaml`，写上两行 `name: ipo` 和 `beta: ???` 即可生效。

---

## VII 前沿演进与生态应用：DPO 之后的世界

2023 年 5 月 DPO 发表后，立刻引爆了整个大模型后训练（Post-Training）社区。研究者们在大量实践里逐渐摸清了 DPO 的脾气和短板，也顺势长出了一整棵繁茂的“**直接对齐算法家族树**”。了解它们，你就能把 DPO 放进 2024–2026 年的完整技术版图里。

### 1. 官方仓库已内置的两个改进：cDPO 与 IPO

你已经在 `trainers.py` 的 `preference_loss` 里见过它们俩的身影了：

- **cDPO（Conservative DPO，保守 DPO，Eric Mitchell, 2023）**：
  - **解决什么痛点？** 原版 DPO 假设人类标注的偏好对 100% 绝对正确。可现实中人类标注员经常犯错、甚至意见相左（比如有 10% 的偏好对其实是标反的）。原版 DPO 遇到错标样本会拼命往错误方向猛拉。
  - **怎么做？** 引入标签平滑参数 $\epsilon \in (0, 0.5)$（代码里的 `loss.label_smoothing`，比如 `0.1`），把损失改成正反两项的加权平均：
    $$\mathcal{L}_{\text{cDPO}} = -(1-\epsilon)\log \sigma(\beta h) - \epsilon \log \sigma(-\beta h)$$
    翻译成人话就是：“**留三分余地，不要把概率推到 100% 绝对死磕，防止被脏数据带偏。**”

- **IPO（Identity Preference Optimization，DeepMind, 2023）**：
  - **解决什么痛点？** DeepMind 团队从理论上证明了原版 DPO 的一个微妙隐患：因为 $-\log \sigma(z)$ 只有在 $z \to +\infty$ 时才取最小值 0，只要训练够久，DPO 总想把好回答和坏回答的差距拉到无穷大——哪怕有 $\beta$ 约束，在有限数据上依然可能过拟合，把坏回答概率彻底打成 0 而忽略了 KL 约束！
  - **怎么做？** 把交叉熵换成一个带固定目标间距的**均方误差（平方损失）**（对应 `trainers.py` L79）：
    $$\mathcal{L}_{\text{IPO}} = \left( \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} - \frac{1}{2\beta} \right)^2$$
    翻译成人话就是：“**好坏回答的差距拉到 $\frac{1}{2\beta}$ 就见好就收，拉过头反而要扣分！**”

### 2. 现代对齐家族一览：KTO、ORPO、SimPO、Online DPO 与 GRPO

为了帮你快速建立全局视野，用“一句话抓核心思想”的方式速览 DPO 之后的五大代表工作：

- **KTO（Kahneman-Tversky Optimization，2024）：不需要成对比较，只要“点赞 / 点踩”就能对齐**
  借鉴行为经济学的前景理论（人类对损失比收益更敏感），哪怕你手头只有零散的“好回答”和“坏回答”（没有配对成同一个问题的 $(y_w, y_l)$），也能直接做偏好优化，大幅降低了数据采集门槛。
- **ORPO（Odds Ratio Preference Optimization，2024）：把 SFT 和偏好对齐合并成一步**
  在常规 SFT 损失后面直接加一个基于“几率比（Odds Ratio）”的惩罚项，**既不需要参考模型 $\pi_{\text{ref}}$，也不需要分两阶段训练**，省内存又省步骤。
- **SimPO（Simple Preference Optimization，2024）：去掉参考模型 + 长度归一化**
  指出了原版 DPO 的两个痛点：第一，需要额外存一份参考模型占显存；第二，对数概率求和（sum）让模型天然偏向生成更啰嗦的回答。SimPO 直接用**平均对数概率（长度归一化）**当作隐式奖励，再加一个目标间隔 $\gamma$，既不用参考模型，在评测榜上还常常反超原版 DPO。
- **Iterative / Online DPO（迭代 / 在线 DPO，2024）**：**给离线 DPO 装上“在线纠错引擎”**
  原版 DPO 只在静态旧数据上训（Off-policy），训着训着模型分布变了，旧数据里的错误它已经不犯了，新冒出来的错误数据里却没有。Iterative DPO 每隔一段时间就用**当前最新模型自己重新采样回答**，让裁判模型或规则重新挑出好坏对，再继续跑 DPO——这是 Llama 3、Qwen 等顶尖开源模型后训练中的核心实战利器！
- **GRPO（Group Relative Policy Optimization，DeepSeekMath / DeepSeek-R1, 2024–2025）**：**当任务有明确客观对错时，强化学习王者归来**
  在数学解题、代码生成这类能用编译器或标准答案**客观验证对错**的推理任务里，DeepSeek 用 GRPO 去掉了 PPO 里最占显存的 Critic 模型（改用同一道题采样一组回答的组内平均分当基线），让大模型通过大规模在线试错涌现出了惊人的长思维链（CoT）推理能力。

### 3. DPO 的边界与局限：什么时候用 DPO，什么时候还是得用在线 RL？

到这里，一言以蔽之：

- **优先选 DPO（或 SimPO / Iterative DPO）的场景**：
  - 你的目标偏向**风格、语气、安全性、摘要质量、通用对话体验**等主观偏好；
  - 算力有限（没有几十上百张卡跑复杂 RL 采样基础设施）；
  - 你已经有一份较高质量的静态偏好对数据（或者能用强模型当裁判构造出偏好对），希望快速、稳定、低成本地提升模型体验。
- **需要考虑在线 RL（PPO / GRPO / RLVR）的场景**：
  - 任务有**精准可验证的客观奖励**（如数学题答案验证、代码单元测试通过率、工具调用是否成功）；
  - 你希望模型突破现有数据的能力上限，通过**大规模在线自主探索**学会前所未有的复杂推理策略，而不是仅仅在已有回答分布里做偏好排序。

---

## Reference

[1] **DPO 原论文**：Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, and Chelsea Finn. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS 2023. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)

[2] **经典 RLHF / InstructGPT**：Long Ouyang et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)

[3] **摘要任务 RLHF 基石**：Nisan Stiennon et al. *Learning to summarize from human feedback*. NeurIPS 2020. [arXiv:2009.01325](https://arxiv.org/abs/2009.01325)

[4] **PPO 算法**：John Schulman et al. *Proximal Policy Optimization Algorithms*. 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)

[5] **Bradley-Terry 偏好模型**：Ralph Allan Bradley and Milton E. Terry. *Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons*. Biometrika, 1952.

[6] **cDPO（Conservative DPO）**：Eric Mitchell. *A Note on DPO with Noisy Preferences & Relationship to IPO*. 2023. [ericmitchell.ai/cdpo.pdf](https://ericmitchell.ai/cdpo.pdf)

[7] **IPO（Identity Preference Optimization）**：Mohammad Gheshlaghi Azar et al. *A General Theoretical Paradigm to Understand Learning from Human Preferences*. AISTATS 2024. [arXiv:2310.12036](https://arxiv.org/abs/2310.12036)

[8] **KTO**：Kawin Ethayarajh et al. *KTO: Model Alignment as Prospect Theoretic Optimization*. ICML 2024. [arXiv:2402.01306](https://arxiv.org/abs/2402.01306)

[9] **ORPO**：Jiwoo Hong, Noah Lee, and James Thorne. *ORPO: Monolithic Preference Optimization without Reference Model*. EMNLP 2024. [arXiv:2403.07691](https://arxiv.org/abs/2403.07691)

[10] **SimPO**：Yu Meng, Mengzhou Xia, and Danqi Chen. *SimPO: Simple Preference Optimization with a Reference-Free Reward*. NeurIPS 2024. [arXiv:2405.14734](https://arxiv.org/abs/2405.14734)

[11] **GRPO / DeepSeekMath**：Zhihong Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. 2024. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)

[12] **官方代码仓库索引**：
- [README.md](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/README.md)
- [train.py](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/train.py)
- [trainers.py](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py)
- [preference_datasets.py](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/preference_datasets.py)
- [utils.py](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/utils.py)
- [config/config.yaml](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/config/config.yaml)
- [config/loss/dpo.yaml](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/config/loss/dpo.yaml)
