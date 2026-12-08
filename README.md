# H-PDSP 精确 BPC

从原始有向图构造一棵站点和原弧分支树。全局线性支撑、有序截流支撑与节点定价提供严格上界；每条下界见证都使用物理可行的原图路线和精确水填。求解器按墙钟预算发布可独立复验的区间，区间两端相等即为原图证优。

## 构建与运行

需要 Python 3.13，以及支持 C++17 和 128 位整数的 Clang 或 GCC。用具备 NumPy、SciPy 和 HiGHS 的 Python 运行求解器。独立核验只使用 Python 标准库与本目录内构建的独立 C++ 核。

```sh
python3 -m pip install -r requirements.txt
./build.sh
python3 -B tree.py bench/inputs/s08-sparse-k2.json --seconds 60 --output certificate.json
python3 -B -S verify_tree.py bench/inputs/s08-sparse-k2.json certificate.json --receipt replay.json
python3 -B test_primitives.py
```

输入 JSON 包含 `supply`、`population`、`service`、`travel`、`capacity` 和 `limit`。仓库为节点 0，禁止使用的原弧填 `null`。库存、人口和时间可用整数、十进制数或有理数字符串。车辆数取输入的 `vehicles`，缺省为 1。若由命令行提供 `--vehicles`，两端均须与图中已有车辆数一致。

`tree.py` 把最新证书原子写入 `--output`，并在标准输出给出证书和事件。根、子节点原生定价若超出整数或工作空间范围，事件 `pricing_unavailable` 记录原因。节点保留已经验证的界，精确分支继续。根网格最多 2500 万个点，16 字节每点，采用一次性计数预分配。两轴必须可用带符号 32 位整数表示，行系数在进入内核前检查。

## 库存粗化与证书含义

超出根网格库存预算时，先求最小正整数步长 (M)。用原库存单位向上取整每站的有效库存及车容，并对所得整数重新约分。人口、服务时间、原弧、限时、车辆数与其他输入字节均保留。人口轴或供应站数量使最小网格仍超限时，入口给出明确的范围错误。

同一棵树给开放叶提供粗库存上界，按库存单位的整数比例换算成原图界。目录闭合与固定原弧终端分别复算原库存叶值。候选车队以原图水填保留最佳原图见证。粗图上的最优值可以高于原图，仅当原图前沿上界等于原图见证值时写入 `optimal: true`。

独立核验从原始输入重算库存单位和最小合法步长，检查两份 SHA-256、获准替换的库存值、原图见证、粗图价格与树的每个叶。证书把 `catalogue_leaves` 和 `terminal_leaves` 分开计数。目录是预算受控的精确闭合，终端由互补分支固定原弧后直接重建。首次根移交界 `first_root_upper` 在随后证书中固定，`root_upper` 会随全局切波收紧。

## 冷启动复验

```sh
python3 -B bench/cold_run.py
python3 -B -S bench/verify_release.py
```

注册的 12 例输入和历史对照回执均在 `bench/`。实验按注册顺序单槽运行，每例使用新进程和单数值线程。外部监督器用墙钟和单调钟取较大值截取已收到的证书。要保留既有回执，给冷跑传入新的 `--out` 名称，并给核验传入对应的 `--run`。

源代码为统一精确 BPC 实现，集成强根线性/有序截流支撑、自适应 `P+C` 与分支树交替、工作集列管理、原弧/站点有限分支树、库存粗化以及无求解器独立精确核验。
