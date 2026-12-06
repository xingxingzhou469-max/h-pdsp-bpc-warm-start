# 原图单车定价和阈值目录

`pricing.py` 暴露 `price(g, a, b, pi, ...)` 和 `catalog(g, a, b, pi, threshold, ...)`。输入可为映射或属性对象。图包含从 0 开始编号的 `supply`、`population`、`service`、`travel` 和整数 `limit`。0 是仓库。价格系数 `a,b` 为正整数，`pi` 为整数非负站租向量。定价直接使用传入的站点供给量，车队入口可预先按单次访问的车辆容量截取各站供给。

## 时间和价格

原始弧从 $u$ 到 $v$ 的耗时为 $d_{uv}=\operatorname{travel}_{uv}+\operatorname{service}_v$。大于时限的弧排除。分别在正、反向图上从仓库求最短时间，得到去程 $p_u$ 和返程 $q_u$。核心的首点 $u_1$ 有正供给，末点 $u_m$ 有正人口，每个站点至多出现一次。核心相邻点走原始弧，允许供给及人口都为零的中转点。核心时间为

\[
p_{u_1} + \sum_{i=1}^{m-1} d_{u_i,u_{i+1}} + q_{u_m}.
\]

去程和返程不计入核心价格。输出的 `walk` 把两段最短接驳和核心拼接为从仓库出发并回仓的原图站序，时间包含到站服务。线性净价 $w(P)$ 是 $P$ 上 $w_v=a\operatorname{supply}_v+b\operatorname{population}_v-\pi_v$ 的总和。空车价格取 0。无条件上界 $U_0=\sum_{v\ne0}\max(0,w_v)$ 只用节点不重复。

`metric="norm"` 在每条完整核心上评估 $\lceil\sqrt{4abE^\infty}\rceil-\sum_{v\in P}\pi_v$。按访问顺序把相邻机构前的供给累加至该机构形成块 $(Q,H)$，再合并相邻的逆序或等比块，直到 $Q/H$ 严格递增。以 $j>i$ 表示后续块，计算

\[
E^\infty=\sum_i Q_i\left(H_i+2\sum_{j>i}H_j\right).
\]

递增块率给出 $Q_iH_j\le Q_jH_i$，所以 $E^\infty\le s h$。整数线性总价 $as+bh$ 又至少等于 $\lceil\sqrt{4absh}\rceil$。线性后缀及前缀上界因此覆盖规范净价。路线记录提供 `linear_net`、`norm`、`norm_net`、`e_infty`，`net` 取当前度量的净价。

`metric="sector"` 另传 `sector=(z0_num,z0_den,z1_num,z1_den)`，表示半角的闭区间 $0\le z_0\le z_1\le1$。记 $n^2=4abE^\infty$、$p=2\sum_i\min(aQ_i,bH_i)$，则 $p$ 为同一规范分配在阈值 $b/a$ 的累计交付量乘 $2a$。按原序在各机构尽可能配送、最高配送率为 $b/a$，可得到相同累计量。$p$ 和 $\sqrt{n^2-p^2}$ 分别为单路线向公共矩形方向及其正交补的投影长度。对区间内任一方向，利用余弦单调下降、正弦单调上升和范数界，得整数工资

\[
\min\left(\lceil\sqrt{n^2}\rceil,
\left\lceil\frac{1-z_0^2}{1+z_0^2}p+
\frac{2z_1}{1+z_1^2}\sqrt{n^2-p^2}\right\rceil\right).
\]

工资扣站租即扇区净价，并受相同的线性前缀及后缀上界约束。整数实现先将第二项的平方根上取整，给出至多多 1 的工资。再用整数比较判断小 1 是否仍覆盖精确表达式。Python 使用任意精度整数，原生内核使用有界整数和双倍宽乘积比较。端点分母最大 65,536。路线的 `sector` 是整数总工资，`sector_net` 与 `net` 是净价，`projection` 为 $p$。证书的 `sector` 保存四个原始端点整数。

## 后缀动态规划

每轮声明站点记忆范围 $N(v)$ 和非负重复访问乘子 $\lambda_v$。状态 $F(t,u,M;z)$ 表示剩余时间 $t$、当前站 $u$、记忆 $M\subseteq N(u)$ 及前一站 $z$ 下的最大调整后缀分数。当前站奖励已计在前缀内。若 $u$ 有正人口且 $q_u\le t$，当前站允许结束，分数为 0。继续走到 $v\ne u,z$、$v\notin M$、$d_{uv}\le t$ 的分支分数为

\[
w_v-\lambda_v+F(t-d_{uv},v,(M\cup\{u\})\cap N(v);u).
\]

取允许结束和所有有效继续分支的最大值。无终点可达时取负无穷。核心弧耗时为正时，按时间从小到大计算。每个状态只需保存分数最高的两个不同下一站，前一站只排除其中一个。仓库作为前序哨兵，允许在合法终点结束。

任一合法核心都满足以上记忆及前序限制。其调整分数加 $\sum_v\lambda_v$ 是该核心原价的上界，因为每站至多被扣一次。因而本轮上界为

\[
U_\lambda=\max\left(0,\sum_v\lambda_v+
  \max_{u:\operatorname{supply}_u>0,\,p_u\le L}
  \{w_u-\lambda_u+F(L-p_u,u,\varnothing;0)\}\right).
\]

每一轮独立成立。取 $U_0$ 及已完成轮次上界的最小值。重复访问站点驱动下一轮乘子和短环记忆更新。证书核验只依赖各轮实际声明的参数与状态递推。原图存在零耗时核心弧或提前结束表构建时，可以使用无需时间递推的 $U_0$ 及已经计算完的其他轮次。

## 阈值搜索与终止

阈值目录从每个供给首点深搜原弧，携带已访问集合 $S$、线性前缀分数 $C$、剩余时间、前一站及同一记忆状态。这里使用完整的 $S$ 保证核心不重站。对任一完成路线，仍未访问的乘子最多计一次，所以该定向分支的两条上界为

\[
C+\sum_{v\notin S}\max(0,w_v)
\quad\text{和}\quad
C+F(t,u,M;z)+\sum_{v\notin S}\lambda_v.
\]

没有已完成的时间表时只使用第一条。取两条上界的最小值。上界严格小于门槛才能剪掉整枝，等于门槛的路线仍由搜索覆盖。直接回仓最短时间超过剩余时间也可剪掉。根分支和其后的实际原弧覆盖所有合法核心。对满足时间约束的完整核心按所选度量比较净价，因而穷尽递归即可列出所有净价至少为门槛的核心。达到时间、节点或目录容量上限时返回部分目录及 `complete=False`。空车不属于目录核心。

定价通过同一深搜尝试超过当前有效路线值。搜索中断时，沿递归栈计算尚未搜索的兄弟及剩余根分支上界。未搜索分支上界与已找到的最优路线值取最大值，给出 `frontier_bound`。再与无条件上界和动态规划上界取最小值。独立阈值搜索可验证不存在任何净价至少为报告上界加一的核心。

证书 `kind` 为 `original-arc-ng-v1`，含 `metric`、`positive_bound`、`rounds`、`active_round`、`frontier_bound`、`exhausted`、`search_nodes`。每轮列出 `lambda`、`neighborhoods`、`bound` 和若干条 `relaxed_walks`。其中第一条取到该轮原始动态规划最大值，允许重复节点，用于优化乘子及站租。精确定价证明应核对实际递推或阈值覆盖。

固定参数评估可传 `max_rounds=1, node_limit=0, neighborhoods=..., multipliers=...`。省略记忆与乘子则从全空和全零开始。用 `relaxed_walk_limit=None` 可保留所有有可行后缀的首供点对应的最优松弛体。阈值目录可直接携带 `pricing_certificate`，用其中最紧的动态规划参数重建后缀表。正式计时前可调用 `build_native()` 完成 C++17 内核编译。
