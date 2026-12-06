# 多车 H-PDSP 精确求解与独立证书

多辆车从同一个仓库出发，到供给站取货，再向不同人口规模的机构配送。求解器同时决定车辆路线和各站装卸量，最大化兼顾配送总量与人均公平性的分数 $Q(1-G)$。所有机构的人口都计入公平分数，包括没有收到货的机构。 [原问题](https://doi.org/10.1287/opre.2018.1751) · [多车模型](https://doi.org/10.1287/trsc.2019.0916)

求解结果给出可行分数 $L$、全局上界 $U$、实际车队和上界证书。$L=U$ 时严格证优。限时结束时若两端仍有差距，输出当前已证区间。

## 先复验一个五人例子

两支独立线路各由一辆车执行。其中一辆送 4 单位给 3 人，另一辆送 1 单位给 2 人。仅用 Python 3 标准库即可复算随仓库提供的证书，得到 `L = U = 4`。

```sh
python3 -B -S verify.py check examples/split-imbalance.json examples/split-imbalance.proof.json
```

核验器重新检查原图、每辆车的站序、时限、载重和装卸量，再按原始公平公式计算可行分数，并独立重建上界。

## 编译并求解一个新实例

以下命令使用 Python 3.13 和支持 C++17 的编译器。`CXX` 可指定编译器，默认使用 `c++`。

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
sh build.sh

python solve.py examples/open-B-k4.json --seconds 10 --out output/open-B-k4
python -B -S verify.py check examples/open-B-k4.json output/open-B-k4/current.json \
  --native audit_src/timed_core --native-flow audit_src/timed_flow
```

每次求解使用新的 `--out` 目录。`current.json` 保存最近完整发布的证书，`progress.jsonl` 保存搜索进度。`--seconds` 是协作式时限，正在执行的操作结束后才检查时限。省略该参数时继续搜索直至证优，稠密大图的时间和内存开销可能很高。核验时也可以省略两个 `--native` 参数，以纯 Python 运行。

## 输入和输出

- 输入为 JSON，仓库索引固定为 `0`。`supply`、`population`、`service` 是含仓库的数组，仓库对应项为 `0`。供给站和配送机构各承担一种角色，两项均为 `0` 的站可供中转。
- `travel[i][j]` 是原始有向弧耗时，`null` 表示无弧。`capacity` 是单车容量，`limit` 是单车时限，包含装卸服务和回仓时间。车辆同型、同仓，全车队每个非仓站最多访问一次，允许零量过站。
- `vehicles` 是最多使用的车辆数。原图未写车数时，可在求解和核验命令中都加 `--vehicles K`，求解默认使用一辆车。若要求首站取货、末站送货，可将仓库至非供给站和非机构至仓库的弧设为 `null`。 [两种端点约定](PROOF.md#1-原问题和计分单位)
- 证书的 `L` 和 `U` 是原题分数的精确分数字符串。`witness` 中的 `nodes` 省略仓库，`amounts` 以计算得到的库存公因子为单位，正数在供给站表示取货、在机构表示送货。`proof` 保存用来重建全局上界的证据。

## 算法与复现数据

固定一条路线后，用带车容的库存流最小割计算最优分配曲线。合并各车的曲线即可算出整支车队的公平分数。求解器针对仍可能提高分数的库存、人口组合，在原图上验证路线定价及站点互斥约束，并把找到的真实路线送回车队组合搜索。数学证明给出了每类上界、物理路线枚举的完备性和适用范围。 [数学推导](PROOF.md) · [主搜索](engine.py) · [独立核验](verify.py)

| 示例 | 非仓站 | 车辆上限 | 已复验区间 $[L,U]$ |
| --- | ---: | ---: | --- |
| [五人例子](examples/split-imbalance.json) | 4 | 2 | $[4,4]$ |
| [B 四车](examples/open-B-k4.json) | 100 | 4 | $[5884974/5885,5884974/5885]$ |
| [A 两车](examples/open-A-k2.json) | 100 | 2 | $[978609/2558,537466/1279]$ |

三张图均为自建数据。B 四车严格证优。A 两车的区间采用事后核验得到的上界，可证差距约为 9.84%。可直接复验两份归档证书。

```sh
python3 -B -S verify.py check examples/open-B-k4.json examples/open-B-k4.proof.json
python3 -B -S verify.py check examples/open-A-k2.json examples/open-A-k2.proof.json
```

`python3 -B -S truth_small.py` 用小规模真值枚举核对连续装卸、公平目标与证书逻辑。
