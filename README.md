# parallel-reasoning-aggregator · 并行推理聚合器

## 1. 项目介绍

多个推理分支独立给出答案时，如何汇聚成一个可靠结论？本项目实现并行推理聚合器：多个隔离的 reasoner 各自输出（答案+置信度+证据），聚合器用多数投票/置信度加权/最高置信三种策略汇聚，并量化共识度、分歧度、香农熵，高分歧时告警，还支持离群分支诊断和聚合历史稳定性追踪。

## 2. 核心架构

- **BranchResult**：单分支输出（答案、置信度、证据、耗时）。
- **BranchRunner / ParallelBranchRunner**：串行或线程池并发执行分支，保持顺序可审计。
- **Aggregator**：三种聚合策略 + 共识度/分歧度 + 95% 置信区间。
- **DisagreementAnalyzer**：离群分支诊断（投票+置信度差）、答案分布香农熵。
- **AggregationHistory**：多次查询结论稳定性追踪。

## 3. 目录结构

```
parallel-reasoning-aggregator/
  src/parallel_aggregator.py       # 核心实现（360 行）
  tests/test_parallel_aggregator.py# 19 项 unittest
  tests/make_screenshots.py        # 截图脚本
  screenshots/                     # 2 张真实截图
  README.md / .gitignore
```

## 4. 运行过程（真实实测）

```bash
python src/parallel_aggregator.py
```

实测输出节选：

```
=== 并行推理聚合器 · 真实运行 ===
[2] 多策略聚合:
    结论=approve 置信度=0.783 共5分支 共识=0.60 分歧=0.40 策略=majority
    结论=approve 置信度=0.651 共5分支 共识=0.60 分歧=0.40 策略=weighted
    结论=approve 置信度=0.850 共5分支 共识=0.60 分歧=0.40 策略=confidence
[3] 高分歧场景: 结论=yes 共识=0.33 分歧=0.67 [高分歧告警]
[4] 置信度区间: (0.6301, 0.8139)
[5] 分歧诊断: 答案分布熵=0.971 / 高分歧熵=1.585
```

测试：`python -m unittest discover -s tests` → Ran 19 tests, OK。

## 5. 截图说明

- `01-demo-output.png`：分支执行、多策略聚合、分歧诊断、并发、历史追踪的完整输出。
- `02-unittest-result.png`：19 项测试结果。

## 6. 与参考项目的差距

参考项目：
- **Octochains**（parallel isolated reasoning with an aggregator）：https://github.com/kaushikb11/awesome-llm-agents
- **Quorum**（structured multi-agent debate in the terminal）：https://github.com/kaushikb11/awesome-llm-agents
- **deer-flow**（长程 SuperAgent + subagents，字节）：https://github.com/bytedance/deer-flow

差距：本项目 reasoner 是纯函数模拟、无真实 LLM 调用；并发是线程池（非分布式）；无真实 debate 多轮交互。胜在聚合策略与分歧量化逻辑透明、可单文件复现。

## 许可

MIT License.
