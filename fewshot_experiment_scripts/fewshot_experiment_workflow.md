# Few-shot 大规模检索实验与脚本说明

以 MATH 900 题全矩阵和 MathQA 300 题筛选、600 题复测为主，附 BoardgameQA 的建池与 prompt 示例。

## 1. 大规模检索对比结果

### MATH 900 题全矩阵

三批各 300 道，每批难度 1–5 各 60 道。两个模型都跑了 43 个条件。每种 300 例池各有 14 个条件，另设一组无示范。下表为同一模型在相同 900 题上的答对数，列出主要对照和领先组合。

| 配置 | Qwen3 4B | Qwen2.5 1.5B |
|---|---:|---:|
| 无示范 | 739 | 251 |
| 分层池固定三例 | 784 | 204 |
| 聚类池 BM25 前三 | 787 | 236 |
| 聚类池 BM25 + MMR | **789** | 245 |
| 聚类池向量前三 | 772 | 261 |
| 聚类池向量 + 模型重排 | 787 | 273 |
| 聚类池向量 + 模型重排 + MMR | 787 | **287** |
| 聚类池 RRF 前三 | 783 | 259 |
| 随机池 BM25 + MMR | 786 | 263 |

- **Qwen3 4B 的最高分是聚类池 BM25 + MMR。** 同池对照 BM25 前三，改对 5 题、改错 3 题，净多 2 题（+0.22 个百分点）。固定组三例也达到 784/900。
- **Qwen2.5 1.5B 的最高分是聚类池向量 + 重排 + MMR。** 同池对照向量前三，改对 145 题、改错 119 题，净多 26 题（+2.89 个百分点）。同一组合换到 Qwen3 4B 后与 BM25 前三同分。
- **建池和选法要一起读。** 同用 BM25 + MMR，4B 聚类池比随机池多答对 3 题，1.5B 则是随机池多答对 18 题。两模型的结果给出了不同的建池排序。

完整 43 条件及难度、无法判分、输出截断、配对改对和改错等字段见 [MATH 900 题原始汇总](results/math_retrieval_900_comparison.csv)。这里的名次按三批合计答对数计算。

### MathQA 300 题筛选 + 两批各 300 题复测

初轮比较 10 个选例条件及无示范。随后用两个新批次复测同一组条件。下表只汇总后两批的 600 道题，表中检索项均使用同一聚类候选池。

| 配置 | Qwen3 1.7B | Qwen3 4B | Qwen3 8B |
|---|---:|---:|---:|
| 无示范 | 388 | 459 | 428 |
| 分层池固定三例 | 392 | **472** | 473 |
| BM25 前三 | 378 | 464 | 471 |
| BM25 + MMR | 377 | 470 | 471 |
| 向量 + 模型重排 | 366 | 458 | 472 |
| RRF 前三 | 364 | 459 | **475** |
| RRF + 模型重排 | **396** | 455 | 463 |

- **4B 的动态组里，BM25 + MMR 在 600 题合计领先。** 相对同池 BM25 前三，初轮少 2 题，两批复测分别多 4、2 题。固定三例在 600 题合计仍高 2 题。
- **RRF 的表现随模型变化。** RRF 前三在 8B 的三批均高于无示范，两批复测合计比固定组三例多 2 题。1.7B 的 RRF 加重排相对固定组，初轮及两批复测分别多 9、4、0 题。4B 的对应差值为 +4、−5、−12 题。
- **比较整套配置与比较单个算法要用不同的对照。** 表中固定组来自分层池，动态组来自聚类池。BM25 前三与 BM25 + MMR 共用聚类池，这一比较只改变选例策略。

详见 [MathQA 初轮汇总](results/mathqa_retrieval_top10_dev300_summary.json) 和 [MathQA 复测汇总](results/mathqa_retrieval_repeat600_summary.json)。这些结果支持把 BM25 前三作为动态检索基线，把 BM25 + MMR 作为主要对照，并保留无示范和固定三例两组。向量重排和 RRF 可以在表现较好的模型上单独报告，领先幅度注明批次和模型。

## 2. 脚本怎么跑

1. **准备数据。** 保留原有数据划分，训练集提供例题，留出的题用于对照评估。去掉与评估题重复的候选，并检查示范题面、选项和答案格式。BoardgameQA 的训练证明经过自动筛选。
2. **确定选例方式。** 0-shot 不附示范。固定 3-shot 对该批每道题都使用同一组例题。动态 3-shot 则逐题检索，记录该题最终使用的三个例题 ID。
3. **组装提示并调用 Ollama。** 顺序是系统指令、例题题面和示范答案，再放当前待答题。模型接口收到训练例题的答案及对应实验所需的解析。当前题只传题面和任务所需输入，标准答案用于生成后的评分。
4. **保存和配对比较。** 记录题目 ID、例题 ID、预测、正确性、原始输出和生成设置。比较两组时使用同一批题，统计准确率、由错变对和由对变错的数量。脚本锁定数据、模型及运行设置，已完成的请求可在续跑时复用。

## 3. 固定 3 例怎么挑

| 实验 | 固定示范的选择 | 一批评估内如何使用 |
|---|---|---|
| BoardgameQA Main-depth2 | 先从训练集筛出合格候选，按 `proved / disproved / unknown` 各选 40 道，组成 120 例池。用固定随机种子 `2026111402`，每个标签从这个池中抽一例。 | 三例 ID 排序后锁定。仅标签和带证明两组使用同一批题、同一组三例及同一顺序。 |
| MathQA 固定 3-shot 对照 | 沿用已审核的三条例题 `train:9885`、`train:23750`、`train:18475`。分别涉及投资比例、百分数和正方形面积差，覆盖公式操作数 1、2–3、4+ 三档。 | 直接读冻结计划中的三个 ID。MathQA 检索矩阵用带解析的示范，与同格式的动态选例组对照。 |

这里的 MathQA 公式操作数来自数据集标注，用于分档。BoardgameQA 的固定组三个标签各一例，选择过程中不根据当前评估题的答案配标签。

## 4. 候选例题池怎么建

候选池是检索前冻结的训练题集合。固定 3-shot 从指定训练池或计划里定下一组三例。动态 3-shot 每收到一道题，再从指定池排序选例。比如 BoardgameQA 的 300 例池里，每道题最终仍然只展示三例。

| 建池方法 | 脚本里的做法 | 用过的实验 |
|---|---|---|
| 随机池 | 筛掉不合格和重复的训练候选，再按带固定种子的哈希顺序取前 300 条。 | MATH、MathQA |
| 分层池 | MATH 按学科 × 难度分组抽取。MathQA 按训练题公式操作数分档，先纳入冻结的固定三例，再补齐至 300。ProofWriter CWA 的一版按推理深度与 True/False 分层并控制背景重复。 | MATH、MathQA、ProofWriter |
| 嵌套平衡池 | BoardgameQA 按三个标签各取 40 条组成 120 池，每个标签再补 60 条组成 300 池。两个池共用原来的 120 条。 | BoardgameQA Main-depth2 120/300 |
| 聚类代表池 | MATH 和 MathQA 将候选题面编码后，用 MiniBatchKMeans 拟合 300 个中心，每个中心取距离最近且未选过的一道真实训练题。ProofWriter 的矩阵脚本另用归一化向量做迭代聚类，取各簇最贴近中心的一条。 | MATH、MathQA、ProofWriter |

看建池效果时，可以固定检索算法和提示，例如 MATH 用同一套向量相似度比较三种池。看选例算法时，则在同一池内比较。MathQA 历史表格中的「分层池固定三例」和「聚类池 RRF 三例」同时改变了池与选例方式，适合比较两套配置的最终表现。若要单独估计 RRF 相对固定选例的效果，需要在同一个候选池里做对照。

## 5. 检索与重排怎么选例

### 各任务用什么字段召回

| 实验 | 拿什么去匹配 | 排完以后怎么用 |
|---|---|---|
| BoardgameQA | 比较当前题和候选例题的 `goal` 字段，即待判断的目标陈述。题面的事实、规则和偏好会给生成模型阅读。 | 在 120 或 300 例训练候选池内排名，取前三例，再按例题 ID 排序展示。 |
| MATH／MathQA | 用当前题题干和候选题题干计算相似度。MathQA 选项会进入答题 prompt。 | BM25 前三直接取相关性最高的三例。有重排或 MMR 的组从召回前 20 选例。最终入选例题按 ID 排序后拼接。 |

BoardgameQA 的 BM25 用 `k1=1.5, b=0.75`，MATH／MathQA 的检索矩阵用 `k1=1.2, b=0.75`。对题面或目标陈述做分词后，统计每个词在候选池中的文档频率、在单条例题中的词频，再结合例题文本长度给分。分高的排前面，同分按例题 ID 排序。检索阶段只读取表中的文本字段。

BoardgameQA 同一份脚本还比较了**向量检索**和 **RRF**。向量检索用 `all-minilm:22m` 编码同一个 `goal` 字段，按余弦相似度排序。RRF 把 BM25 和向量检索的名次合成一个分数 `1/(60 + BM25名次) + 1/(60 + 向量名次)`，再取前三。

### 检索方法与组合

| 方法 | 脚本如何选例 |
|---|---|
| BM25 | 以候选池为统计范围，用词稀有度、题中词频和文本长度算相关性。常见条件直接取前三。BoardgameQA 用目标陈述，MathQA 用题干，ProofWriter CWA 用事实／规则文本加待判断陈述。具体分词和参数随脚本而异，例如 MATH 检索矩阵用 `k1=1.2, b=0.75`。 |
| 向量检索 | 将查询和候选编码成向量，按余弦相似度取前几名。MATH／MathQA 用 `bge-m3:latest` 编码题干。BoardgameQA 用 `all-minilm:22m` 编码 `goal`。 |
| RRF 名次融合 | 分别做 BM25 和向量排序，再按两份名次计算 `1/(60 + BM25名次) + 1/(60 + 向量名次)`。某例在两个榜单上都靠前，会得到较高的融合分。 |
| MMR 多样性选例 | 从召回名单逐条选三例，同时考虑它与查询的相关性、以及它与已选示范是否重复。MATH／MathQA 矩阵以召回名次转成的相关性乘 0.7，减去与已选例的最大正余弦相似度乘 0.3。ProofWriter CWA 200 那版从 BM25 前 30 取候选，相关性取归一化 BM25 分数。 |
| 模型重排（rerank） | MATH／MathQA 用 BM25、向量或 RRF 召回前 20，把查询和候选题面交给重排模型判断数学关系、操作与所求量是否相近，要求返回六个不重复的候选 ID。单独用 rerank 时取重排前三。与 MMR 串联时，先把重排的六例放到名单前面，其余保持原召回顺序，再用 MMR 选三例。无效重排回退到召回顺序，并记录回退。 |
| 结构特征检索 | MATH 的 `structure` 从题面提取分式、方程、不等式、计数、几何等特征，以交集大小除以并集大小排序。重合度相同时，用题面向量相似度打破平手。 |

MATH 矩阵在每种池内为 BM25、向量和 RRF 分别比较直接取前三、模型重排、MMR、模型重排后 MMR，并加上结构特征和固定示范条件。MathQA Top10 脚本只跑其中指定的组合，包括聚类池的 BM25／RRF 直接取三例，聚类池的 BM25／向量／RRF 重排，聚类池的 BM25／向量重排后 MMR，以及聚类池和随机池的 BM25+MMR。固定组用冻结的分层示范。各轮实际配置以脚本的 `CONDITIONS` 或冻结计划为准。

## 6. Prompt 与评分

### BoardgameQA 的系统指令

```text
Given the boardgame facts, rules, rule preferences and question, classify the target. proved: the target follows. disproved: its negation follows. unknown: neither can be established. Resolve conflicts using the stated rule preferences; a higher-priority rule only matters when applicable. For the final question output exactly one line: #### proved OR #### disproved OR #### unknown. Do not explain the final question. Examples may contain reference proofs.
```

固定示范的回答是 `#### proved`、`#### disproved` 或 `#### unknown`。带证明条件会在标签前加入 `Proof: <训练例题的原证明>`。0-shot 只发系统指令和当前题。评分读取约定的标签行，也接受脚本规定的单行裸标签。另行统计严格格式是否符合要求。

### MathQA 发给模型的消息示例

下面的三条训练示范来自冻结计划，按 MathQA Top10 矩阵调用的 `reasoning.messages()` 组装。示范回答是解析加答案对象。最后一条待答题用于展示输入格式。

```json
[
  {
    "role": "system",
    "content": "Solve the multiple-choice math problem. For the current question, write a brief calculation or explanation first, then select the answer. Return only a two-element JSON array. The first element is your brief calculation. Save the option letter for the second element. The second element must be one of \"A\", \"B\", \"C\", \"D\", or \"E\". Example format: [\"Brief calculation goes here.\",\"A\"]."
  },
  {
    "role": "user",
    "content": "x and y started a business investing rs . 50000 and rs 40000 respectively . in what ratio the profit earned after 2 years be divided between x and y respectively ?\n\nA) 3 : 2\nB) 9 : 2\nC) 5 : 4\nD) 1 : 4\nE) 18 : 4"
  },
  {
    "role": "assistant",
    "content": "x : y = 50000 : 40000 = 5 : 4 answer : c\n\n{\"answer\":\"C\"}"
  },
  {
    "role": "user",
    "content": "if 20 % of a number = 100 , then 120 % of that number will be ?\n\nA) 20\nB) 120\nC) 360\nD) 600\nE) 820"
  },
  {
    "role": "assistant",
    "content": "let the number x . then , 20 % of x = 100 x = ( 100 * 100 ) / 20 = 500 120 % of x = ( 120 / 100 * 500 ) = 600 . answer : d\n\n{\"answer\":\"D\"}"
  },
  {
    "role": "user",
    "content": "a gardener grows cabbages in her garden that is in the shape of a square . each cabbage takes 1 square feet of area in her garden . this year , she has increased her output by 199 cabbages as compared to last year . the shape of the area used for growing the cabbages has remained a square in both these years . how many cabbages did she produce this year ?\n\nA) 10,000\nB) 11,025\nC) 14,400\nD) 12,696\nE) can not be determined"
  },
  {
    "role": "assistant",
    "content": "\"let the side for growing cabbages this year be x ft . thus the area is x ^ 2 . let the side for growing cabbages last year be y ft . thus , the area was y ^ 2 . the area would have increased by 199 sq ft as each cabbage takes 1 sq ft space . x ^ 2 - y ^ 2 = 199 ( x + y ) ( x - y ) = 199 199 is a prime number and thus it will be ( 100 + 99 ) * ( 100 - 99 ) . thus x = 100 and y = 99 x ^ 2 = 100 ^ 2 = 10,000 the answer is a .\"\n\n{\"answer\":\"A\"}"
  },
  {
    "role": "user",
    "content": "If 15% of a number is 45, what is 40% of that number?\n\nA) 90\nB) 100\nC) 110\nD) 120\nE) 150"
  }
]
```

实际运行还会向 Ollama 传两元素 JSON 数组的输出约束。第一项为简短计算，第二项为 A–E 的选项字母。评分只比较数组第二项和标准答案。解析为空、JSON 不合法、选项不合规或生成因长度上限结束，分别记录并按该轮规则计错。该 MathQA 重排实验使用 `qwen3:4b-q4_K_M`，`temperature=0`、`seed=42`，上下文 16384，生成上限 2048。

实际运行向 Ollama 传两元素 JSON 数组的输出约束。当前题的第一项为简短计算，第二项为 A–E 的选项字母，评分比较第二项与标准答案。空解析、无效 JSON、选项不合规和输出超限记为失败。

## 7. 附带脚本与阅读入口

| 文件 | 建议先看 |
|---|---|
| [BoardgameQA 实验入口](boardgameqa/experiment_boardgameqa_poolsize_two_models_30.py) | `prepare()` 固定例题，`bm25()` 排名，`selections()` 向量和 RRF，`messages()` 拼接 prompt，`parse()` 评分。 |
| [MATH 建池](historical/math_retrieval/experiment_math_poolbuild_300.py) 与 [检索矩阵](historical/math_retrieval/experiment_math_retrieval_matrix.py) | `build_plan()` 看随机、分层和聚类。`Pool.rankings()`、`Pool.mmr()` 和 `rerank()` 看召回和重排。 |
| [MATH 900 题入口](historical/math_retrieval/experiment_math_retrieval_900.py) | `run_batch()` 跑三个批次，`combine()` 汇总各条件和难度计数。 |
| [MathQA Top10](historical/math_retrieval/experiment_mathqa_retrieval_top10.py) | `build_pools()` 看操作数分层、随机和聚类。`select_examples()` 看具体用过哪些池和排名方法。 |
| [MathQA 600 题复测](historical/math_retrieval/experiment_mathqa_retrieval_repeat600.py) 与 [冻结示范计划](mathqa/mathqa_qwen3_dev300_plan.json) | 复测原选例条件。计划保存固定三例 ID，`experiment_mathqa_reasoning_dev150_v2.py` 保存 prompt 和判分。 |
| [ProofWriter CWA 200](historical/proofwriter_matrix/experiment_proofwriter_cwa_dev200.py) 与 [检索矩阵](historical/proofwriter_matrix/experiment_proofwriter_matrix.py) | `make_pool()` 看平衡池和三例，`choose()` 看 BM25+MMR 与 RRF。矩阵中的 `cluster_representatives()` 和 `ranks()` 展示另一版聚类及排序。 |

代码包供老师阅读原脚本。复跑需要原实验目录、数据、计划和模型，有些历史脚本还依赖先前生成的缓存和基线。
