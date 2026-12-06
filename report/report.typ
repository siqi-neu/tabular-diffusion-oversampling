// ============================================================
//  项目报告 —— 生成式过采样的边际收益与失效边界
// ============================================================
#set document(title: "生成式过采样的边际收益与失效边界", author: "曲司棋")

#set page(
  paper: "a4",
  margin: (top: 2.6cm, bottom: 2.4cm, x: 2.5cm),
  header: context {
    set text(size: 8.5pt, font: ("Times New Roman", "Songti SC"))
    set par(first-line-indent: 0em)
    let pg = counter(page).get().first()
    grid(columns: (1fr, auto), align: (left, right),
      [曲司棋#h(0.4em)｜#h(0.4em)《机器学习》#h(0.4em)｜#h(0.4em)项目报告],
      [#pg])
    v(-2pt)
    line(length: 100%, stroke: 0.4pt + luma(150))
    v(2pt)
  },
  footer: none,
)

#set text(font: ("Times New Roman", "Songti SC"), size: 10.5pt, lang: "zh", region: "cn")
#set par(justify: true, leading: 0.72em, spacing: 0.72em, first-line-indent: (amount: 2em, all: true))
#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")
#set figure(numbering: "1")
#show figure.where(kind: image): set figure(supplement: [图])
#show figure.where(kind: table): set figure(supplement: [表])
#set figure(gap: 0.8em)
#show figure.caption: set text(size: 9pt)
#show figure.caption: it => align(left, it)
#set table(inset: (x: 5pt, y: 4.2pt))

#show heading.where(level: 1): it => {
  v(0.9em)
  set text(font: ("Times New Roman", "Heiti SC"), size: 14pt, weight: "bold")
  set par(first-line-indent: 0em)
  block(it)
  v(0.2em)
}
#show heading.where(level: 2): it => {
  v(0.65em)
  set text(font: ("Times New Roman", "Heiti SC"), size: 11.5pt, weight: "bold")
  set par(first-line-indent: 0em)
  block(it)
  v(0.1em)
}
#show heading.where(level: 3): it => {
  v(0.45em)
  set text(font: ("Times New Roman", "Heiti SC"), size: 10.5pt, weight: "bold")
  set par(first-line-indent: 0em)
  block(it)
}

// ---------------- 题头 ----------------
#set par(first-line-indent: (amount: 0em, all: true))
#grid(columns: (1fr, auto), align: (left, right),
  text(size: 9pt)[曲司棋　20245606],
  text(size: 9pt)[2026 年 12 月])
#v(1.1em)

#align(center)[
  #text(size: 18pt, weight: "bold", font: ("Times New Roman", "Heiti SC"))[
    生成式过采样的边际收益与失效边界
  ]
  #v(0.45em)
  #text(size: 12.5pt, weight: "bold", font: ("Times New Roman", "Heiti SC"))[
    基于去噪扩散概率模型的表格不平衡分类研究
  ]
]
#v(0.9em)
#set par(first-line-indent: (amount: 2em, all: true))
#line(length: 100%, stroke: 0.5pt + luma(120))
#v(0.4em)

#set par(first-line-indent: (amount: 0em, all: true))
#text(size: 9pt)[
  *项目代码*：#link("https://github.com/siqi-neu/tabular-diffusion-oversampling")[
    github.com/siqi-neu/tabular-diffusion-oversampling]
  \　*数据*：UCI Machine Learning Repository（Bank Marketing、Adult、Default of Credit Card Clients）
  \　*运行环境*：Python 3.13 / NumPy / scikit-learn，纯 CPU，全流程约 90 分钟可复现
]
#v(0.5em)
#line(length: 100%, stroke: 0.5pt + luma(120))
#v(0.4em)

// ---------------- 摘要 ----------------
#set par(first-line-indent: (amount: 2em, all: true))
#text(weight: "bold")[摘　要]　
类别不平衡是表格数据建模中最常见的失真之一，过采样是最直接的补救手段。近三年，以扩散模型为代表的生成式方法被引入这一场景，并在若干基准上报告了优于 SMOTE 的结果。但这些报告普遍只给出"最优设置下的单点成绩"，很少回答"收益从何而来、在什么条件下消失"。

本文在三个真实 UCI 数据集（Bank Marketing、Adult、Credit Card Default，混合数值与类别特征）上，用自实现的表格去噪扩散概率模型（DDPM，NumPy 手写，余弦调度 $T=200$，DDIM 50 步采样）系统性考察生成式过采样的*边际收益曲线与失效边界*，并与随机过采样、SMOTE、Borderline-SMOTE、ADASYN、类别加权五种做法在统一预算下对比（5 折交叉验证、8 种方法、2 类分类器，另加控制不平衡比与非平衡合成量的两组扫描）。所有生成器均*只在训练折上拟合*，编码器同样只用训练折统计量，以排除信息泄漏。

结果与预期相反。在三个数据集上，*没有任何一种过采样提高了排序质量*（AUC-PR）：扩散臂相对"不处理"在树模型上为 $-0.001$ 至 $-0.006$（$p >= 0.12$，中性），在逻辑回归上为 $-0.010$ 至 $-0.090$；SMOTE 族在树模型上系统性下降 $0.017$–$0.032$。但同一批实验中 F1 与 G-mean 可以提升 $0.18$，代价是 Brier 校准恶化 $61%$——这部分"收益"来自*决策阈值的移动*，用类别加权零成本即可复现，不需要任何生成模型。合成量从 $0.25$ 倍扫到 $4$ 倍，最优值是不合成（逻辑回归上单调下降）；不平衡比升到 $1:100$ 时扩散方法能把已退化（F1 $= 0$）的分类器救回可用，但 AUC-PR 仍不改善，说明那是阈值修复而非可分性提升。生成质量指标可以预测下游损失：MMD² 与逻辑回归上的相对 $Delta$AUC-PR 的 Spearman 相关为 $-0.889$，可作为生成器的廉价准入判据。本文据此给出扩散过采样的四条失效边界，并记录一次自我纠正：初版据以论证优势的"one-hot 合法率 $100%$ vs $3.6%$"实为定义差异，把同一投影施加到 SMOTE 上，AUC-PR 变化不超过 $0.003$。

#v(0.35em)
#text(weight: "bold")[关键词]　类别不平衡；过采样；扩散模型；表格数据；AUC-PR；可复现性

#v(0.7em)
#set par(first-line-indent: (amount: 2em, all: true))

// ============================================================
#heading[引言]

#heading(level: 2)[问题背景]

在信用违约预测、营销响应、欺诈识别、疾病筛查等场景中，正类（需要被识别的那一类）往往只占样本的百分之几到千分之几。此时以总体准确率为目标的模型会退化为"全部预测为负"，而少数类的召回率趋近于零。过采样通过人为增加少数类样本改变训练分布，是最容易落地的一类补救手段。

传统过采样分两支：随机复制（ROS）会加剧过拟合；SMOTE 及其变体在少数类样本之间做线性插值，用凸组合"制造"新样本。插值法的隐含假设是：少数类所在的流形在特征空间中是局部线性的，两点连线上的点仍属于同一类。对连续特征这一假设尚可接受，对类别特征则完全失效——两个不同职业之间的"中点"不是一个职业。

扩散模型提供了另一种生成范式：学习整个少数类分布，再从分布中采样。理论上它不依赖局部线性假设，能刻画多模态结构。已有工作（如 TabDDPM 及其衍生方法）报告了在若干表格基准上的提升。但把这些结论直接搬到自己的数据上，往往会落空——原因可能有三：收益本身对数据规模敏感；收益被"阈值效应"混淆；或者基线其实没有被公平对待。

#heading(level: 2)[本文的问题]

本文不追求"我的方法更好"，而是把问题拆成四个可以被数据回答的子问题：

+ *Q1 收益是否真实存在？* 在统一预算、统一评价协议下，扩散过采样相对五种基线，AUC-PR 的配对差异有多大、是否显著？
+ *Q2 收益来自哪里？* 排序质量（AUC-PR、ROC-AUC）与阈值相关指标（F1、G-mean）是否同步改善？若只有后者改善，说明收益主要来自决策阈值的移动，而非可分性的提升。
+ *Q3 收益如何随条件变化？* 合成量（相对少数类规模的倍数）与不平衡比（人为构造 1:25、1:100）如何影响收益？是否存在"饱和点"或"负收益区"？
+ *Q4 生成质量能否预测下游收益？* 用 1-NN 两样本准确率、MMD、模式覆盖率刻画生成分布，这些指标与下游 ΔAUC-PR 是否相关？若相关，就可以用廉价的质量指标替代昂贵的下游评估。

#heading(level: 2)[贡献]

+ 一套*完全可复现*的表格扩散过采样实现：不依赖 PyTorch，单个生成器在 CPU 上 40–110 秒训练完成，全部实验约 90 分钟跑完（`make main grid ablation`）。
+ 一个*公平的对照设计*：把"one-hot 投影"这一常被忽略的实现细节对称地施加到插值类方法上（`smote_repair`），从而把"生成式方法更好"与"插值法产生了非法类别组合"这两件事分离开。
+ 一组*边际收益分析*：合成量扫描、不平衡比网格、生成质量与下游收益的相关性，给出收益的饱和点与负收益区间。
+ 一个*诚实的负结果记录*：在部分设置下扩散过采样并不优于"什么都不做"，本文如实报告并分析原因。

// ============================================================
#heading[数据]

#heading(level: 2)[数据来源与概况]

三个数据集全部来自 UCI Machine Learning Repository，由 `scripts/download_data.sh` 自动下载，未做任何人工筛选或清洗（仅删除 `adult` 中标签缺失的行）。表 @tab:data 给出概况。

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, center, center, center, center, center),
    stroke: none,
    table.hline(stroke: 1.1pt),
    table.header([*数据集*], [*样本数*], [*原始特征*], [*类别型*], [*正类数*], [*正类比例*], [*不平衡比*]),
    table.hline(stroke: 0.5pt),
    [Bank Marketing], [45,211], [16], [9], [5,289], [11.7%], [7.5 : 1],
    [Adult], [32,561], [14], [8], [7,841], [24.1%], [3.2 : 1],
    [Credit Card Default], [30,000], [23], [3], [6,636], [22.1%], [3.5 : 1],
    table.hline(stroke: 1.1pt),
  ),
  caption: [三个真实数据集的基本统计（下载后原样统计，未经筛选）。不平衡比 = 负类样本数 / 正类样本数。],
) <tab:data>

三个数据集在三个维度上互补：Bank 的不平衡最严重（7.5:1）且类别特征最多（9 个，基数 2–12）；Adult 的特征维度最高（类别基数最大到 42 个国家）、且含 3 列以 `?` 表示的缺失；Credit 几乎是纯数值（23 列中仅 3 列是类别码），但没有缺失。这样的组合可以检验方法在不同数据形态下的稳健性，而不是只在一个"好调"的数据集上刷分。

#heading(level: 2)[混合类型编码]

表格数据的难点在于同一张表里既有连续量又有离散类别。本文的编码方案（`src/data.py::Encoder`）如下：

*数值列。* 标准化 $z = (x - mu)/sigma$，裁剪到 $[-3, 3]$ 后除以 3，落入 $[-1, 1]$。裁剪抑制了重尾（如 Credit 的账单金额跨度达 $10^6$），除以 3 使数值块与 one-hot 块处于可比的尺度——这一点对扩散模型很关键，因为噪声调度是全局的，若某一维量纲远大于其他维，前向过程会先把小尺度维度淹没。

*类别列。* one-hot 编码，取值 ${0, 1}$。

*类型感知解码。* 生成样本回译为表格时做两件事：(i) 整数型数值列（如年龄、还款状态码）四舍五入并裁剪到训练集观测范围；(ii) 每个 one-hot 组取 argmax 重建类别。第 (ii) 步是本文与插值类方法的核心差异之一：扩散模型输出的连续向量经 argmax 后必然对应一个合法类别，而 SMOTE 在 one-hot 空间插值得到的是 $0.37$ 这类"半个职业"，不对应任何真实类别。

编码后的维度为：Bank 51、Adult 108、Credit 33。

#heading(level: 2)[防泄漏的三条约束]

课程项目最容易出错的地方是信息泄漏，本文显式约束了三点：

+ *编码器只在训练折拟合*：均值、标准差、类别词表、整数范围全部来自训练折，测试折只做 transform。
+ *生成器只在训练折的少数类上拟合*：测试折的少数类样本从不参与扩散模型的训练，否则测得的收益会被系统性高估。
+ *不平衡比在折外构造*：先用固定种子对全体数据做一次降采样以得到目标比例，再做分层 5 折划分。这样各折的不平衡比一致，且降采样不会在折间产生重叠。

#heading(level: 2)[不平衡比的受控构造]

为回答 Q3，本文不依赖数据集天然的不平衡比，而是主动构造：对给定目标比 $r$，随机降采样正类至 $n_"neg" slash r$（若天然比值已大于 $r$，则改为降采样负类，以保持少数类完整——这正是我们要建模的对象）。降采样种子固定，保证可复现。

// ============================================================
#heading[方法]

#heading(level: 2)[表格扩散模型]

扩散模型把"生成"拆成"逐步破坏"与"逐步恢复"两个马尔可夫链。前向过程按方差调度 $beta_t$ 注入高斯噪声，任意时刻的边缘分布有闭式解：

$ q(x_t | x_0) = cal(N)(x_t; sqrt(alpha_bar_t) x_0, (1 - alpha_bar_t) bold(I)) $ <eq:fwd>

反向过程由神经网络预测噪声，训练目标为简化的变分下界：

$ cal(L)_"simple" = bb(E)_(t tilde U{1..T}, x_0, epsilon) [ norm(epsilon - epsilon_theta (sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) epsilon, thin t))^2 ] $ <eq:lsimple>

采样用 DDIM 的确定性更新（$eta = 0$），使 50 步即可近似 200 步的质量：

$ x_(t-1) = sqrt(alpha_bar_(t-1)) dot hat(x)_0 + sqrt(1 - alpha_bar_(t-1)) dot epsilon_theta (x_t, t) $ <eq:ddim>

实现细节（`src/diffusion.py`）：余弦噪声调度、$T = 200$、去噪网络为 3 层 MLP（隐层 256）加 32 维正弦时间嵌入、SiLU 激活、手写反向传播、Adam（学习率 $2 times 10^(-3)$）、训练 8000 步、权重 EMA（衰减 0.995）。选择 $T = 200$ 而非图像领域常用的 1000，是因为表格数据的维度低（23–108），过长的链条带来的是纯粹的采样开销。

#heading(level: 2)[一条容易被忽略的实现细节：权重 EMA]

本文在早期实验中遇到过一个问题：不使用 EMA 时，少部分采样会"炸开"（数值溢出到 $10^8$ 量级）。原因与阅读报告中所分析的端点效应一致：余弦调度在 $T+1$ 网格上生成时，末端的 $beta_(T-1)$ 被裁剪到 0.999，使首步反向放大 $1 slash sqrt(alpha_(T-1)) approx 31.6$ 倍；模型在高噪声端（输入几乎是纯噪声）的任何预测偏差都会被这个因子放大。加入 EMA 平滑权重、并对 $hat(x)_0$ 做 $[-1.2, 1.2]$ 的裁剪后，该现象消失。

这段经历写入报告，是因为它说明"复现别人的生成式方法"并不只是抄一个损失函数——很多提升来自这类不出现在论文正文里的工程细节。

#heading(level: 2)[对照方法]

表 @tab:methods 列出全部对照臂。所有过采样方法都在*编码后的矩阵*上操作，遵循同一套预算：合成样本数 = 少数类样本数 × 倍数（默认取到平衡，即倍数 $= n_"neg" slash n_"pos" - 1$，并设上限 10 倍以控制计算量）。

#figure(
  table(
    columns: (auto, 1fr, auto),
    align: (left, left, center),
    stroke: none,
    table.hline(stroke: 1.1pt),
    table.header([*代号*], [*做法*], [*是否改变分布*]),
    table.hline(stroke: 0.5pt),
    [none], [不做任何处理（基线）], [—],
    [class_weight], [分类器损失加权，$w_1 slash w_0 = n_0 slash n_1$], [否],
    [ros], [随机复制少数类至目标数量], [否（仅重复）],
    [smote], [SMOTE，在编码矩阵上线性插值，$k = 5$], [是],
    [smote_repair], [SMOTE + one-hot 组的 argmax 投影], [是],
    [bsmote], [Borderline-SMOTE，只在边界样本附近插值], [是],
    [adasyn], [ADASYN，按局部密度自适应决定生成量], [是],
    [diffusion], [本文：DDPM 生成少数类，argmax 解码], [是],
    table.hline(stroke: 1.1pt),
  ),
  caption: [八个对照臂。"是否改变分布"一列区分了"只改阈值"与"真的改了训练分布"两类做法，这一区分是后文分析的基础。],
) <tab:methods>

`smote_repair` 是本文专门加入的公平对照。既然本文的扩散样本要经过 argmax 才能解码，那么把同一套投影施加在 SMOTE 的插值结果上，才能把"生成模型更强"与"插值法产生了非法类别"这两个原因分开。否则任何优势都可能只是实现细节的好处。

#heading(level: 2)[评价协议]

*指标。* 主指标为 AUC-PR（平均精度 AP）——在不平衡数据上它比 ROC-AUC 更敏感，因为后者会被大量真负例稀释。辅助指标：ROC-AUC（排序质量）、F1 与 G-mean（阈值 0.5 下的判别表现）、Brier 分数（概率校准）。同时记录合成样本的*类别合法率*（one-hot 组是否恰好为单热向量）。

*协议。* 分层 5 折交叉验证，每折独立训练编码器、生成器与分类器。同一折内所有方法共享完全相同的训练/测试划分与随机种子，因此方法间可以做成对比较；报告均值 ± 标准差，并用 Wilcoxon 符号秩检验（双侧，$n = 5$ 个折）检验差异。$n = 5$ 时该检验的最小可达 $p$ 值为 0.0625，故本文把 $p < 0.1$ 视为"有提示性"，而不宣称严格显著性——这是样本量带来的固有限制，如实说明。

*分类器。* 逻辑回归（线性、对分布变化敏感）与直方图梯度提升树（非线性、对冗余样本相对鲁棒）。两类分类器的行为差异本身就是一条线索：若收益只在线性模型上出现，说明它主要来自"把决策边界推向少数类"，而不是"补充了新的信息"。

// ============================================================
#heading[实验与结果]

#heading(level: 2)[总览：四个问题的答案]

表 @tab:verdict 先给出结论，后文逐条给证据。概括成一句话：*在本文的统一协议下，过采样没有提升排序质量；它提升的是阈值类指标，而这类提升不需要生成模型——类别加权可以零成本复现。*

#figure(
  table(
    columns: (auto, 1fr, auto),
    align: (left, left, center),
    stroke: none,
    table.hline(stroke: 1.1pt),
    table.header([*问题*], [*回答*], [*证据*]),
    table.hline(stroke: 0.5pt),
    [Q1 收益是否真实], [8 个臂中没有一个在 AUC-PR 上稳健优于"不处理"。扩散臂在树模型上中性（$-0.001$ 至 $-0.006$，$p >= 0.12$），在逻辑回归上显著为负（Adult $-0.090$）。],
    [表 @tab:main、图 @fig:main],
    [Q2 收益来自哪里], [来自决策阈值的移动，而非可分性。G-mean 可提升 $+0.18$ 而同一批实验的 AUC-PR 不动甚至下降；Brier 校准同步恶化 $+61%$。],
    [表 @tab:thresh],
    [Q3 随条件如何变化], [合成量越大排序质量越差（逻辑回归单调下降）；不平衡比越极端，"阈值收益"越大，但那是把已退化的分类器救回可用，而非提升可分性。],
    [图 @fig:mult、图 @fig:grid],
    [Q4 质量能否预测收益], [能，且只在逻辑回归上成立：MMD 与相对 ΔAUC-PR 的 Spearman $rho = -0.889$。树模型上收益本身是噪声，无可预测信号。],
    [图 @fig:quality、表 @tab:corr],
    table.hline(stroke: 1.1pt),
  ),
  caption: [四个子问题的结论速览。],
) <tab:verdict>

#heading(level: 2)[主基准：排序质量没有提升]

表 @tab:main 与图 @fig:main 给出主实验的全部结果（3 数据集 × 5 折 × 8 臂 × 2 分类器的均值）。

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, center, center, center, center, center),
    stroke: none,
    table.hline(stroke: 1.1pt),
    table.header(
      [*方法*], [*Adult*], [*Bank*], [*Credit*],
      [*Adult*], [*Bank*], [*Credit*],
    ),
    table.header(
      [], [*HGB*], [*HGB*], [*HGB*], [*LR*], [*LR*], [*LR*],
    ),
    table.hline(stroke: 0.5pt),
    [none], [*0.8119*], [0.6328], [0.5571], [*0.7679*], [*0.5661*], [*0.5060*],
    [class_weight], [0.8113], [0.6286], [*0.5575*], [0.7660], [0.5591], [0.5032],
    [ros], [0.8104], [*0.6332*], [0.5522], [0.7656], [0.5590], [0.5028],
    [smote], [0.7924], [0.6145], [0.5405], [0.7659], [0.5568], [0.5040],
    [smote_repair], [0.7904], [0.6166], [0.5383], [0.7660], [0.5554], [0.5039],
    [bsmote], [0.7803], [0.6066], [0.5343], [0.7595], [0.5490], [0.4896],
    [adasyn], [0.7858], [0.6088], [0.5361], [0.7607], [0.5458], [0.4994],
    [diffusion], [0.8109], [0.6269], [0.5515], [0.6781], [0.5446], [0.4960],
    table.hline(stroke: 1.1pt),
  ),
  caption: [主基准的 AUC-PR（平均精度，5 折均值；粗体为该列最优）。HGB = 直方图梯度提升树，LR = 逻辑回归。所有臂共享同一折划分、同一编码器与同一合成预算（合成到类别平衡）。],
) <tab:main>

#figure(
  image("../figures/fig_main_ap.png", width: 100%),
  caption: [各臂的 AUC-PR（点 = 5 折均值，须 = 标准差）。纵轴按数据集各自截断以显示差异，不得跨面板比较绝对高度。],
) <fig:main>

三条规律很清楚。

*第一，不改变特征空间的做法影响最小。* ROS 与类别加权几乎与"不处理"重合（$|Delta| <= 0.007$）：它们只改变样本权重或重复计数，不改变少数类在特征空间中的支撑集，因此对排序的影响在一到两个千分点以内。

*第二，插值类方法系统性下降。* SMOTE、Borderline-SMOTE、ADASYN 在树模型上把 AUC-PR 拉低 $0.017$ 至 $0.032$，其中 Borderline-SMOTE 最差。这与"在稀疏的少数类区域之间插值会制造出落在多数类区域的伪样本"的直觉一致——插值点的标签由端点继承，但它所处的空间位置未必属于少数类。

*第三，扩散臂在树模型上中性、在线性模型上为负。* 三个数据集上对 HGB 的 $Delta$AUC-PR 分别为 $-0.0010$（Adult）、$-0.0058$（Bank）、$-0.0055$（Credit），Wilcoxon 配对检验 $p = 0.312$、$0.188$、$0.125$：这意味着*扩散过采样在树模型上接近于什么都没做*，而非"显著更好"；5 折中只在 Adult 与 Credit 各赢 1 折。在逻辑回归上它明显更差——Adult 上从 $0.7679$ 掉到 $0.6781$（$-0.0898$，5 折全负），Bank 与 Credit 分别为 $-0.0215$ 与 $-0.0101$。

这一组数字与"生成式方法优于 SMOTE"的常见叙事相反。差异主要来自扩散臂的对手不是 SMOTE，而是*"不处理"*：一旦把"什么都不做"放进对照组，SMOTE 家族的负收益就暴露出来，而扩散方法只是回到了零附近，并没有超过零。

#heading(level: 2)[收益的来源：阈值移动而非可分性]

表 @tab:thresh 以 Bank 为例，把同一批实验的四个指标并列。

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, center, center, center, center, center),
    stroke: none,
    table.hline(stroke: 1.1pt),
    table.header([*方法*], [*AUC-PR*], [*F1*], [*G-mean*], [*Brier*], [*Δ合成样本*]),
    table.hline(stroke: 0.5pt),
    table.cell(colspan: 6, align: center)[_HGB（直方图梯度提升树）_],
    [none], [0.6328], [0.5594], [0.6910], [0.0614], [—],
    [class_weight], [0.6286], [0.5929], [*0.8690*], [0.0988], [0],
    [ros], [*0.6332*], [0.6044], [0.8676], [0.0927], [4,231],
    [smote], [0.6145], [*0.6092*], [0.7748], [0.0652], [4,231],
    [adasyn], [0.6088], [0.6097], [0.7833], [0.0666], [4,231],
    [diffusion], [0.6269], [0.5667], [0.6981], [0.0619], [27,706],
    table.hline(stroke: 0.4pt),
    table.cell(colspan: 6, align: center)[_LR（逻辑回归）_],
    [none], [*0.5661*], [0.4783], [0.6081], [0.0701], [—],
    [class_weight], [0.5591], [0.5496], [*0.8339*], [0.1200], [0],
    [smote], [0.5568], [*0.5514*], [0.8305], [0.1168], [4,231],
    [diffusion], [0.5446], [0.5344], [0.8281], [0.1288], [27,706],
    table.hline(stroke: 1.1pt),
  ),
  caption: [Bank Marketing 上四个指标的同时变化（5 折均值）。AUC-PR 与阈值无关，F1 / G-mean 由阈值 0.5 决定。"Δ合成样本"为该臂注入的训练样本数，用于说明预算一致。],
) <tab:thresh>

以 HGB 为例：类别加权把 G-mean 从 $0.691$ 抬到 $0.869$（$+0.178$），F1 从 $0.559$ 抬到 $0.593$，而同一次实验的 AUC-PR 从 $0.6328$ *降到* $0.6286$。AUC-PR 是阈值无关指标，它衡量的是"正负样本能否被排序分开"；F1 与 G-mean 依赖固定阈值 $0.5$。两者背离只能说明一件事：*预测为正的样本变多了，正负样本并没有更容易分开*。

Brier 分数提供了第二个证据。类别加权把 HGB 的 Brier 从 $0.0614$ 推到 $0.0988$（概率校准误差增加 $61%$），把 LR 的从 $0.0701$ 推到 $0.1200$（$+71%$）。过采样让模型输出的概率分布整体偏移，校准被破坏，而排序被保留——这正是"阈值移动"的特征。

扩散臂在这里表现出第三种行为：它的 G-mean 几乎不动（$0.691 -> 0.698$），Brier 也几乎不动（$0.0614 -> 0.0619$）。原因是它的样本太"散"（见 @sec:quality），分类器学到的边界移动方向不稳定，因此既没有拿到阈值收益，也没有付出校准代价。它的 AUC-PR 掉得少（$-0.006$），很大程度上是因为它"几乎没改变决策"。

因此 Q2 的答案是：文献中常见的"过采样提升 F1 / G-mean"与"提升 AUC-PR"是两件不同的事。前者在不平衡数据上几乎总能拿到，代价是校准变差，而且*不需要任何生成模型*——类别加权用零成本拿到同样的量。把前者当作生成式方法有效的证据，是这一类报告中最常见的混淆。

#heading(level: 2)[边际收益曲线：合成量与不平衡比]

#heading(level: 3)[合成量扫描]

图 @fig:mult 把合成量从 $0.25$ 倍扫到 $4$ 倍（相对真实少数类样本数），并在 $4$ 倍处以"补到类别平衡"作终点。

#figure(
  image("../figures/fig_mult.png", width: 100%),
  caption: [扩散臂的 AUC-PR 随合成量的变化（虚线为同分类器"不处理"的基线）。横轴为对数刻度。],
) <fig:mult>

两种分类器的行为截然不同，且三个数据集一致：

+ *HGB 的曲线是平的*：Bank 从 $0.6317$（$0.25$ 倍）到 $0.6268$（$4$ 倍），全跨度 $0.005$，且始终低于基线 $0.6328$。
+ *LR 的曲线单调下降*：Adult 从 $0.7387$ 掉到 $0.6613$（跨度 $0.078$），Bank 从 $0.5641$ 掉到 $0.5473$，Credit 从 $0.5046$ 掉到 $0.4927$。三条曲线都始终低于各自基线。

值得注意的是*没有出现倒 U 形*。大量文献把"合成量过少无效、过多引入噪声"描述成一条有峰值的曲线，但在本文的设置里，最优合成量是 $0$：合成量越小，AUC-PR 越接近基线；任何正的合成量都是净损失。这削弱了"调一调倍数就能让生成式方法生效"的期望。

这个单调性本身有诊断价值：它说明合成样本携带的信息量低于真实样本，且随着合成比例上升，训练集的"有效样本量"在下降——分类器越来越依赖一个被生成误差污染的子分布。

#heading(level: 3)[不平衡比网格]

为检验"不平衡越严重、过采样越有用"这一常见说法，本文在 Bank 与 Credit 上人为构造 $1:25$ 与 $1:100$ 两种比例，并把扩散臂与"不处理"逐折配对（表 @tab:grid）。

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, center, center, center, center, center),
    stroke: none,
    table.hline(stroke: 1.1pt),
    table.header([*设置*], [*分类器*], [*ΔAUC-PR（相对）*], [*F1 基线*], [*ΔF1*], [*G-mean 基线*], [*ΔG-mean*]),
    table.hline(stroke: 0.5pt),
    [Bank 1:25], [HGB], [$-0.004$（$-0.7%$）], [0.208], [$+0.031$], [0.356], [$+0.040$],
    [], [LR], [$-0.008$（$-2.7%$）], [0.181], [$+0.169$], [0.335], [$+0.442$],
    [Bank 1:100], [HGB], [$-0.009$（$-7.6%$）], [*0.000*], [$+0.057$], [*0.000*], [$+0.160$],
    [], [LR], [$-0.001$（$-1.0%$）], [0.033], [$+0.136$], [0.099], [$+0.427$],
    [Credit 1:25], [HGB], [$+0.000$（$+0.3%$）], [0.002], [$+0.048$], [0.015], [$+0.147$],
    [], [LR], [$-0.006$（$-4.3%$）], [*0.000*], [$+0.251$], [*0.000*], [$+0.585$],
    [Credit 1:100], [HGB], [$+0.009$（$+27.4%$）], [*0.000*], [$+0.016$], [*0.000*], [$+0.041$],
    [], [LR], [$-0.003$（$-5.3%$）], [*0.000*], [$+0.056$], [*0.000*], [$+0.182$],
    table.hline(stroke: 1.1pt),
  ),
  caption: [不平衡比网格中扩散臂相对"不处理"的配对差异（5 折均值；括号内为相对变化）。"基线"列为"不处理"的绝对值。粗体的 $0.000$ 表示该分类器在阈值 $0.5$ 下把所有样本判为负类。],
) <tab:grid>

先看基线列。Bank 在 $1:100$ 时，HGB 的 F1 与 G-mean 都是 *$0.000$*，Credit 在 $1:25$ 与 $1:100$ 下 HGB 的 F1 也是 $0.002$ 与 $0.000$——这些分类器把所有样本判为负类，模型已经退化。这本身就是一个值得记录的观察：*在不平衡比 $1:100$ 的数据上，梯度提升树的默认决策阈值完全失效*。

在这种状态下，任何把决策边界往少数类推一点的操作都会让 F1 与 G-mean 从零跳起来。扩散臂在 Bank $1:100$ 上把 HGB 的 G-mean 提高 $0.160$、F1 提高 $0.057$；在 Credit $1:25$ 上把 LR 的 G-mean 提高 $0.585$、F1 提高 $0.251$。这是全部实验中扩散臂最"好看"的一组数字。

但同一批实验的 AUC-PR 没有同步改善：8 个格中 6 个为负，幅度 $-0.009$ 到 $+0.009$，5 折中只有 1–3 折为正。更重要的是，*负值的绝对值变小并不代表变好*——随着不平衡比上升，基线本身的 AUC-PR 已经从 $0.633$ 塌到 $0.109$（Bank，HGB），可损失的空间本就在收缩。按相对口径看，Bank $1:100$ 的 $-7.6%$ 反而大于自然比例下的 $-0.9%$。

#figure(
  image("../figures/fig_grid_delta.png", width: 100%),
  caption: [扩散臂的 ΔAUC-PR 随不平衡比的变化（左：逻辑回归；右：树模型）。虚线为零，即"与不处理相同"。grid 阶段只有人为构造的两个比例，自然比例取自主基准。],
) <fig:grid>

图 @fig:grid 把这一关系画了出来：$Delta$AUC-PR 曲线随不平衡比向零收敛（左、右面板都是），而 $Delta$G-mean 与不平衡比同向上升。前者是分母缩小的假象，后者是阈值退化的修复。*两者都不能支撑"不平衡越严重、生成式过采样越有效"的说法*。

这个发现具有实践意义：极端不平衡下的"过采样有效"是一个*阈值现象*，而不是*分布现象*。它可以用一行代码（`class_weight='balanced'`）拿到，且不会引入生成误差、不需要训练一个生成器。用生成式方法去解决它，成本高出三到四个数量级。

#heading(level: 2)[生成质量与下游收益的关系] <sec:quality>

表 @tab:quality 给出三个数据集上扩散生成器的质量画像。

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, center, center, center, center, center),
    stroke: none,
    table.hline(stroke: 1.1pt),
    table.header([*数据集*], [*1-NN 准确率*], [*MMD²*], [*覆盖率*], [*多样性*], [*少数类样本*], [*训练耗时*]),
    table.hline(stroke: 0.5pt),
    [Adult], [0.886], [0.0627], [*0.050*], [*2.435*], [6,273], [164 s],
    [Bank], [*0.721*], [0.0045], [0.919], [1.052], [4,231], [108 s],
    [Credit], [0.749], [*0.0019*], [0.790], [1.005], [5,309], [129 s],
    table.hline(stroke: 1.1pt),
  ),
  caption: [生成质量指标（5 折均值）。1-NN 两样本准确率：用真实/合成样本训练 1-NN、在留出样本上测试，$0.5$ 表示不可区分；MMD²：越小越好；覆盖率：合成样本覆盖的真实少数类邻域比例；多样性：合成样本平均最近邻距离与真实样本之比，$1.0$ 为理想。],
) <tab:quality>

Bank 与 Credit 的生成分布接近理想：MMD² 分别为 $0.0045$ 与 $0.0019$，覆盖率 $0.92$ 与 $0.79$，多样性与真实分布几乎一致（$1.05$、$1.01$）。这两个数据集上"生成器学会了分布"这一前提是成立的。

Adult 则完全失败：覆盖率 $0.05$（合成样本只覆盖了 $5%$ 的真实少数类邻域），多样性 $2.435$（比真实分布散 $2.4$ 倍），1-NN 两样本准确率 $0.886$（真实与合成几乎完全可分）。方向是*过分散*而非模式坍塌——生成样本摊得比真实分布更开，把一个紧致的多模态分布抹成了一个宽泛的单峰。

原因可以定位得很具体：Adult 编码后是 $108$ 维（$42$ 个国家 + $41$ 个职业 + 若干低基数特征），而少数类训练样本约 $6{,}273$ 个，平均每个 one-hot 维度只有约 $58$ 个正例。在"百维、千级样本"的条件下，一个 $3$ 层 MLP 学不到"概率质量集中在一个低维流形上"的结构，只能学到"把方差摊开以覆盖所有观测"——最小化去噪损失的最省力解。

图 @fig:quality 与表 @tab:corr 检验"质量指标能否预测下游收益"（Q4）。

#figure(
  image("../figures/fig_quality.png", width: 100%),
  caption: [生成质量与下游收益的关系（纵轴为相对 ΔAUC-PR，即扩散臂相对"不处理"的百分比变化）。左：模式覆盖率；右：MMD²。点越靠右下，生成质量越差、下游损失越大。],
) <fig:quality>

#figure(
  table(
    columns: (auto, auto, auto, auto),
    align: (left, center, center, center),
    stroke: none,
    table.hline(stroke: 1.1pt),
    table.header([*质量指标*], [*LR：Spearman ρ*], [*HGB：Spearman ρ*], [*样本数*]),
    table.hline(stroke: 0.5pt),
    [MMD²], [*−0.889*（p < 0.001）], [+0.404（p = 0.136）], [15],
    [多样性], [*−0.793*（p < 0.001）], [+0.564（p = 0.028）], [15],
    [1-NN 准确率], [−0.561（p = 0.030）], [+0.446（p = 0.095）], [15],
    [覆盖率], [+0.550（p = 0.034）], [−0.421（p = 0.118）], [15],
    table.hline(stroke: 1.1pt),
  ),
  caption: [质量指标与相对 ΔAUC-PR 的 Spearman 秩相关（3 数据集 × 5 折 = 15 个观测）。负号表示"质量越差、下游损失越大"，即指标具有预测力。],
) <tab:corr>

逻辑回归上的相关性很强且方向正确：MMD² 的 $rho = -0.889$（$p < 0.001$），多样性 $-0.793$，1-NN 准确率 $-0.561$，覆盖率 $+0.550$。也就是说，*不需要跑下游实验，只用 MMD² 就能预测生成器在逻辑回归上会造成多大损失*。Adult 的 MMD² 最大（$0.0627$）而 $Delta$AUC-PR 最负（$-0.071$），正好落在回归线的一端；Bank 与 Credit 的 MMD² 小两个数量级，$Delta$ 也在零附近。

树模型上所有相关系数符号翻转（MMD² 的 $rho$ 从 $-0.889$ 变成 $+0.404$），且不显著。原因不是"树模型上质量指标失效"，而是*树模型上的被预测量本身是噪声*：$Delta$AUC-PR 的均值 $-0.003$、标准差约 $0.006$，其中可解释的成分很小，秩相关自然不稳定。这一点必须说清楚，否则容易被误读成"质量指标不可靠"。

实践含义：把 MMD² 作为生成器的准入检查是可行的——若 MMD² 超过 $0.02$ 或覆盖率低于 $0.5$，就不要指望它在逻辑回归类模型上带来收益，直接在生成环节止损。

#heading(level: 2)[一个需要纠正的说法：one-hot 合法率] <sec:onehot>

初版实验里，我们准备了一条很有说服力的对比：*扩散样本的类别合法率 $100%$，而 SMOTE 只有 $1.8%$–$3.6%$*。这个对比是不成立的，本文如实纠正。

问题在于定义。扩散模型的原始输出是连续向量，任何一个 one-hot 组的取值都几乎不可能恰好是单热向量（例如 $[0.37, 0.28, 0.35]$），因此"原始合法率"按定义就是 $0$（表 @tab:proj 第 2、3 列）。argmax 投影是模型定义的一部分，不是后处理技巧——把它去掉再测合法率，等于用错误的方式使用模型。

正确的检验方式是把*同一套投影*施加到 SMOTE 上（`smote_repair` 臂），看投影本身值多少。表 @tab:proj 的后半部分给出答案：自然比例下，投影对 AUC-PR 的影响在 $-0.003$ 到 $+0.002$ 之间，方向不一致，量级远小于方法间差异。

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, center, center, center, center),
    stroke: none,
    table.hline(stroke: 1.1pt),
    table.header([*数据集 / 设置*], [*SMOTE 原始合法率*], [*扩散原始*], [*扩散投影后*], [*投影 ΔAUC-PR*]),
    table.hline(stroke: 0.5pt),
    [Bank / 自然比例], [0.396], [0.000], [1.000], [+0.002],
    [Credit / 自然比例], [0.992], [0.000], [1.000], [$-0.003$],
    [Adult / 自然比例], [0.724], [0.000], [1.000], [$-0.002$],
    table.hline(stroke: 0.4pt),
    [Bank / 1:100], [0.048], [0.000], [1.000], [$-0.016$],
    [Credit / 1:100], [0.844], [0.000], [1.000], [$-0.001$],
    table.hline(stroke: 1.1pt),
  ),
  caption: [类别合法率与投影影响。"扩散投影后"恒为 $1.000$ 由 argmax 的定义保证；最后一列为把同一投影施加到 SMOTE 上后 AUC-PR 的变化（树模型，5 折均值）。],
) <tab:proj>

因此*"插值产生非法类别"不是 SMOTE 表现不佳的原因*。SMOTE 的负收益（$-0.017$ 左右）在投影之后依然存在，说明它来自插值样本的空间位置，而不是 one-hot 的取值形态。

唯一有实质差异的场景是极端不平衡：Bank $1:100$ 时，投影把 HGB 的 F1 从 $0.063$ 提到 $0.085$、G-mean 从 $0.192$ 提到 $0.239$，同时 AUC-PR 从 $0.104$ 降到 $0.088$。机制是清楚的——未投影的插值样本落在 one-hot 立方体内部，对树模型而言等价于"同时属于多个类别"的模糊证据，分裂时被当作一种特殊的软阈值；投影把它塌缩到单一类别，等于把同一类别重复了多次，于是阈值进一步向少数类移动。这仍然是一次*阈值效应*，代价是排序变差。

这条线的正确表述是：one-hot 投影对*阈值类指标*有可测量的影响，对*排序质量*没有。把它当作生成式方法优越性的证据，是本文初版设计中的一个错误，已通过 `--stage repair` 与 `projection_check.py` 两个补丁实验更正。

#heading(level: 2)[生成器设计选择的敏感性]

前文的负结果有一个必须排除的解释：*是不是生成器没调好？* 为此本文在 Bank $1:50$ 上做了 8 组设计消融（2 折），只改生成器、不动其余协议（表 @tab:ablation）。

#figure(
  image("../figures/fig_ablation.png", width: 92%),
  caption: [生成器设计消融（Bank，$1:50$，逻辑回归，$2$ 折均值）。左：各变体的 AUC-PR，虚线为默认配置；右：同一批变体的 AUC-PR 与 MMD² 的关系，可见质量在 MMD² $approx 0.005$ 之后饱和。],
) <fig:ablation>

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, left, center, center, center, center),
    stroke: none,
    table.hline(stroke: 1.1pt),
    table.header([*变体*], [*改动*], [*AUC-PR*], [*MMD²*], [*多样性*], [*训练耗时*]),
    table.hline(stroke: 0.5pt),
    [base], [默认配置], [0.1661], [0.0052], [1.056], [70 s],
    [T100], [$T = 100$], [0.1655], [0.0053], [1.044], [106 s],
    [T500], [$T = 500$], [*0.1713*], [0.0054], [1.032], [115 s],
    [linear], [线性调度替代余弦], [0.1664], [0.0051], [0.932], [117 s],
    [no_ema], [去掉权重 EMA], [0.1609], [0.0074], [1.288], [113 s],
    [steps_4k], [训练 4,000 步], [0.1579], [0.0072], [1.002], [56 s],
    [steps_16k], [训练 16,000 步], [0.1605], [*0.0038*], [0.997], [127 s],
    [small_net], [隐层 128], [0.1625], [0.0100], [1.295], [56 s],
    table.hline(stroke: 1.1pt),
  ),
  caption: [生成器设计消融（Bank，不平衡比 $1:50$，逻辑回归，2 折均值）。训练耗时包含 $8{,}000$ 步（或指定步数）的完整训练。],
) <tab:ablation>

结果有两点值得记录。

*第一，生成器设计只影响下游的第三位小数。* 8 个变体的 AUC-PR 全部落在 $0.158$–$0.171$ 区间，相对 base 的偏移不超过 $0.009$；相比之下，把 $T$ 从 $200$ 调到 $500$、或把训练步数翻倍，都没有改变"中性"这一结论。因此前文的负结果*不能*被解释为"实现没调好"——在这个数据规模上，设计空间的移动幅度小于方法间差异一个数量级。

*第二，质量是必要条件而非充分条件。* 变体间的 MMD² 相差 $2.6$ 倍（$0.0038$–$0.0100$），但下游 AUC-PR 只差 $0.013$。去掉 EMA 与缩小网络都会同时恶化 MMD² 与 AUC-PR（$0.0052 -> 0.0074$ / $0.0100$，AP $0.1661 -> 0.1609$ / $0.1625$），方向与 @tab:corr 的负相关一致；但 `steps_16k` 的 MMD² 最低（$0.0038$）而 AUC-PR 并非最高（$0.1605$）——*质量超过某个门槛后，继续改善不再转化为收益*。这与 @sec:quality 的跨数据集结论并不矛盾：跨数据集时 MMD² 从 $0.0019$ 变到 $0.0627$（30 倍跨度），相关性很强；同一数据集内只在 $0.004$–$0.010$ 之间移动，就落进了噪声区。

需要说明的是，本消融只有 2 折，均值差在 $0.01$ 以内不应过度解读；它的作用是否定"没调好"这一解释，而非精确排序各变体。

#heading(level: 2)[失效边界的归纳]

把上述结果归纳成表 @tab:boundary。

#figure(
  table(
    columns: (auto, 1fr, 1fr),
    align: (left, left, left),
    stroke: none,
    table.hline(stroke: 1.1pt),
    table.header([*条件*], [*观察*], [*机制*]),
    table.hline(stroke: 0.5pt),
    [样本量 $< 10^4$ 且类别基数大（Adult）], [生成分布过分散：覆盖率 $0.05$、多样性 $2.4$；LR 上 $Delta$AUC-PR $-0.090$], [百维 one-hot、每维正例不足百个，$3$ 层 MLP 只能学到"摊开方差"],
    [线性分类器], [$Delta$AUC-PR 随合成量单调下降], [合成样本方差偏大，把线性边界推向错误方向],
    [树模型 + 自然比例], [$Delta$AUC-PR $approx 0$（$-0.001$ 至 $-0.006$）], [树模型对冗余样本鲁棒；合成样本不带来新信息],
    [任意分类器 + 极端不平衡], [$Delta$F1 / $Delta$G-mean 显著为正，$Delta$AUC-PR $<= 0$], [修复阈值退化，不是提升可分性],
    [插值类方法（SMOTE 族）], [$Delta$AUC-PR $-0.017$ 至 $-0.032$（树模型）], [插值点位置未必属于少数类，标签由端点继承],
    table.hline(stroke: 1.1pt),
  ),
  caption: [扩散过采样的失效边界。前四行是本文的主要发现，最后一行是对照组的现象。],
) <tab:boundary>

// === 结果章节结束 ===

// ============================================================
#heading[讨论]

#heading(level: 2)[与已有工作的差距从何而来]

本文的结论与 TabDDPM 一类工作报告的提升并不矛盾，但需要指出两者在设置上的差异，这些差异很可能就是结果分歧的全部来源。

*参数化方式。* TabDDPM 对类别列直接使用分类分布（多项式扩散），在结构上保证每个 one-hot 组恰好单热；本文为了在 NumPy 中手写反向传播，把所有列统一连续化，让模型自己学"组内互斥"这一约束。表 @tab:quality 显示，在 Bank 与 Credit 上这一约束学得不错（覆盖率 $0.79$–$0.92$），但在 Adult 这类高基数、低样本的设置上直接失效。*这提示"合法率"不是评价指标，而是参数化设计的直接后果*——一个用连续编码的模型永远需要 argmax，而一个用分类扩散的模型永远不需要。

*数据规模。* 已有工作通常在数万到数十万行、GPU 训练数十万步的设置下评估；本文每个生成器训练 $8{,}000$ 步、样本量 $4$–$6$ 千。在小样本条件下，生成模型的可学习信号本就不足，这与"生成式方法需要规模"的先验一致。

*基线选择。* 多数报告以 SMOTE 为唯一基线，且不把"不处理"作为对照。本文的结果说明这一选择会系统性夸大收益：SMOTE 在树模型上本身就是负收益（$-0.017$），任何"不比 SMOTE 差"的方法都会被读成"有效"。

#heading(level: 2)[对实践的启示]

+ *先做阈值与权重，再考虑生成。* 表 @tab:thresh 与表 @tab:grid 显示，全部"指标改善"都能被 `class_weight='balanced'` 复现，成本为零、无生成误差、无训练时间。生成式过采样应当是在这一步之后仍有余量时才考虑的手段。
+ *用 MMD² 做准入检查。* 表 @tab:corr 显示 MMD² 与逻辑回归上的下游损失高度相关（$rho = -0.889$）。在投入下游交叉验证之前，一次 MMD² 计算（秒级）就能筛掉明显不合格的生成器。本文中 Adult 的 MMD² 比另外两个数据集大一个数量级以上，这个信号在训练完成后立刻可见。
+ *树模型上不要期待收益。* 三类生成/插值方法在 HGB 上都没有超过"不处理"，且 HGB 本身对类别不平衡远比线性模型鲁棒（表 @tab:main 中 HGB 的基线 AUC-PR 全面高于 LR）。若下游是 GBDT，投入生成模型的期望回报很低。
+ *小样本 + 高基数类别是明确的禁区。* Adult 的失败不是调参能解决的：$108$ 维 one-hot、每维不足百个正例，信息量本身不支持学习一个 $108$ 维分布。

#heading(level: 2)[局限]

+ *统计功效。* 5 折交叉验证下 Wilcoxon 符号秩检验的最小可达 $p$ 值为 $0.0625$，本文因此只把 $p < 0.1$ 读作"有提示性"。要把"扩散与不处理等价"这一结论做成严格等价性检验，需要更多折或更多数据集。
+ *缺少"更多真实样本"这一基线。* 衡量生成式过采样真正价值的正确对照是：把"生成 $n$ 个样本"与"再标注 $n$ 个真实样本"相比。本文没有做这个实验（没有可扩增的标注预算），因此只能说明"生成不如不生成"，不能说明"生成的价值是真实样本的百分之几"。这是本工作最实质的缺口。
+ *单一实现。* 生成器是本文手写的 NumPy 版本，没有与 TabDDPM 官方实现在同一协议下对比。表 @tab:boundary 中"树模型中性"这一结论是否会在更强的生成器下改变，本文无法回答。
+ *未调优。* 分类器超参在所有臂间固定，未做任何针对方法的调优。这对"公平比较"是必要的，但意味着表 @tab:main 中的绝对值不代表各方法的最优表现。

// ============================================================
#heading[结论]

本文在三个真实表格数据集上，用统一协议（同一折划分、同一编码器、同一合成预算、$5$ 折交叉验证、$8$ 个对照臂、$2$ 类分类器）考察了扩散模型过采样的边际收益与失效边界。主要结论有五条：

+ *排序质量没有提升。* 扩散臂在树模型上的 $Delta$AUC-PR 为 $-0.001$ 至 $-0.006$（$p >= 0.12$），在逻辑回归上为 $-0.010$ 至 $-0.090$。八个臂中没有任何一个稳健优于"不处理"。
+ *观察到的指标改善来自阈值移动。* G-mean 可提升 $0.18$，而同一批实验的 AUC-PR 不动、Brier 校准恶化 $61%$。这一"收益"用类别加权零成本可得，不需要生成模型。
+ *不存在最优合成量。* 合成量从 $0.25$ 倍到 $4$ 倍，逻辑回归上的 AUC-PR 单调下降，树模型上持平但始终低于基线。最优合成量是 $0$。
+ *生成质量可预测下游损失，且 MMD² 是最强单一指标*（逻辑回归上 $rho = -0.889$）。这为"先筛生成器、再跑下游"提供了可操作的判据。
+ *失效边界可以写清楚*：小样本 + 高基数类别导致过分散（覆盖率 $0.05$）；线性模型上单调负收益；树模型上中性；极端不平衡下的正收益是修复阈值退化而非提升可分性。

一个方法论上的结论比上述五条更重要：*把"不处理"放进对照组，是这一领域最容易被省略、也最必要的一步*。本文初版曾把"one-hot 合法率 $100%$ vs $1.8%$"当作核心证据，最终发现那是定义差异而非方法优劣（@sec:onehot）。类似的混淆在生成式方法的报告中相当普遍——把实现细节的差异读成模型的胜利。把对照做对称、把指标拆成"排序"与"阈值"两类分别看，是识别这类混淆的两个具体手段。


// === 参考文献与附录（结果章节插入其前）===
#heading(numbering: none)[参考文献]

#set par(first-line-indent: (amount: 0em, all: true))
#set text(size: 9.3pt)

[1] J. Ho, A. Jain, P. Abbeel. Denoising Diffusion Probabilistic Models. *NeurIPS*, 2020. arXiv:2006.11239.

[2] J. Song, C. Meng, S. Ermon. Denoising Diffusion Implicit Models. *ICLR*, 2021. arXiv:2010.02502.

[3] A. Nichol, P. Dhariwal. Improved Denoising Diffusion Probabilistic Models. *ICML*, 2021.

[4] N. V. Chawla, K. W. Bowyer, L. O. Hall, W. P. Kegelmeyer. SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research*, 16: 321–357, 2002.

[5] H. He, Y. Bai, E. A. Garcia, S. Li. ADASYN: Adaptive Synthetic Sampling Approach for Imbalanced Learning. *IJCNN*, 2008.

[6] H. Han, W.-Y. Wang, B.-H. Mao. Borderline-SMOTE: A New Over-Sampling Method in Imbalanced Data Sets Learning. *ICIC*, 2005.

[7] A. Kotelnikov, D. Baranchuk, I. Rubachev, A. Babenko. TabDDPM: Modelling Tabular Data with Diffusion Models. *ICML*, 2023.

[8] L. Xu, M. Skoularidou, A. Cuesta-Infante, K. Veeramachaneni. Modeling Tabular Data using Conditional GAN. *NeurIPS*, 2019.

[9] T. Saito, M. Rehmsmeier. The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLoS ONE*, 10(3): e0118432, 2015.

[10] L. Grinsztajn, E. Oyallon, G. Varoquaux. Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS Datasets and Benchmarks*, 2022.

[11] R. Shwartz-Ziv, A. Armon. Tabular Data: Deep Learning is Not All You Need. *Information Fusion*, 81: 84–90, 2022.

[12] J. M. Johnson, T. M. Khoshgoftaar. Survey on deep learning with class imbalance. *Journal of Big Data*, 6: 27, 2019.

[13] B. Krawczyk. Learning from imbalanced data: open challenges and future directions. *Progress in Artificial Intelligence*, 5: 221–232, 2016.

#v(0.6em)
#set text(size: 10.5pt)
#set par(first-line-indent: (amount: 2em, all: true))

#heading(numbering: none)[附录　超参数与复现说明]

#heading(level: 2)[A.1　生成器与分类器超参数]

#figure(
  table(
    columns: (auto, auto, 1fr),
    align: (left, center, left),
    stroke: none,
    table.hline(stroke: 1.1pt),
    table.header([*组件*], [*取值*], [*说明*]),
    table.hline(stroke: 0.5pt),
    [噪声调度], [余弦，$T = 200$], [Nichol & Dhariwal 形式，$s = 0.008$],
    [去噪网络], [MLP 3 层，隐层 256], [输入 = 编码维度 + 32 维时间嵌入，SiLU],
    [训练], [8000 步，batch 256], [Adam，学习率 $2 times 10^(-3)$],
    [EMA], [衰减 0.995], [自第 10\% 步开始累积],
    [采样], [DDIM 50 步，$eta = 0$], [$hat(x)_0$ 裁剪至 $[-1.2, 1.2]$],
    [合成量上限], [少数类的 10 倍], [极端不平衡下控制计算量，两个臂同规则],
    [逻辑回归], [max_iter 3000], [无正则调优；类权重臂用 balanced],
    [梯度提升树], [300 轮，lr 0.06], [叶子 31，L2 1.0；类权重臂用 balanced],
    table.hline(stroke: 1.1pt),
  ),
  caption: [实验超参数。分类器超参在所有方法间完全一致，未针对任何方法单独调优。],
)

#heading(level: 2)[A.2　复现步骤]

#set par(first-line-indent: (amount: 0em, all: true))
#set text(size: 9.3pt)

```bash
git clone https://github.com/siqi-neu/tabular-diffusion-oversampling
cd tabular-diffusion-oversampling
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_data.sh     # 下载三个 UCI 数据集

make main        # 主基准（约 47 分钟）
make grid        # 不平衡比扫描（约 20 分钟）
make ablation    # 生成器消融（约 15 分钟）
python3 src/run_experiments.py --stage repair   # SMOTE 原始/投影对照（约 5 分钟）
python3 src/analyze.py                          # 汇总表与全部图
```

#set text(size: 10.5pt)
#set par(first-line-indent: (amount: 2em, all: true))

所有随机种子固定（折划分 42，生成器 42 + 折号）。生成器与分类器均为单线程 NumPy / scikit-learn 实现，不依赖 GPU；在 2020 款 Intel MacBook 上完成全部实验。

#heading(level: 2)[A.3　结果文件说明]

#set par(first-line-indent: (amount: 0em, all: true))
#set text(size: 9.3pt)

+ `results/main.csv`：主基准全部单元格（3 数据集 × 5 折 × 8 方法 × 2 分类器 + 合成量扫描），一行一个 (数据集, 折, 方法, 分类器, 倍数)。
+ `results/grid.csv`：不平衡比 1:25 / 1:100 的扫描结果。
+ `results/ablation.csv`：生成器设计消融。
+ `results/repair.csv`：SMOTE 原始输出 vs argmax 投影的对照。
+ `results/*_quality.csv`：每折的生成质量指标（1-NN 两样本准确率、MMD²、覆盖率、多样性）。
+ `results/summary_*.csv`：汇总表与配对检验结果，`analyze.py` 自动生成。
