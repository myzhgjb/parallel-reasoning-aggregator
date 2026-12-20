"""并行推理聚合器 (Parallel Reasoning Aggregator).

参考 Octochains (parallel isolated reasoning with an aggregator) 与 Quorum
(structured multi-agent debate) 的思想，用纯标准库实现功能聚焦版本：
多个推理分支"隔离"地给出答案（含置信度），聚合器用多种策略（多数投票、加权投票、
置信门槛）汇聚成最终结论，并量化分歧程度。

设计目标：
- 每个分支是一个纯函数 reasoner(input) -> (answer, confidence, evidence)。
- 隔离性：分支之间不共享状态，用一个 BranchResult 记录，便于审计。
- 三种聚合策略可切换，分歧度高时给出低置信度告警。
- 纯标准库，Windows + Python 3.13 直接运行。
"""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple


class Strategy(str, Enum):
    MAJORITY = "majority"     # 多数投票
    WEIGHTED = "weighted"     # 置信度加权投票
    CONFIDENCE = "confidence" # 取最高置信度分支


class AggregationError(Exception):
    pass


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class BranchResult:
    """一个推理分支的输出。"""

    branch_id: str
    answer: str
    confidence: float
    evidence: List[str] = field(default_factory=list)
    latency_ms: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence 必须在 [0,1]")
        if not self.answer.strip():
            raise ValueError("answer 不能为空")


@dataclass
class AggregatedResult:
    """聚合结果。"""

    answer: str
    confidence: float
    strategy: str
    vote_distribution: Dict[str, int]
    consensus: float          # 最大票占比
    disagreement: float       # 分歧度 0-1
    branch_count: int
    warned: bool = False

    def describe(self) -> str:
        warn = " [高分歧告警]" if self.warned else ""
        return (f"结论={self.answer} 置信度={self.confidence:.3f} "
                f"共{self.branch_count}分支 共识={self.consensus:.2f} "
                f"分歧={self.disagreement:.2f} 策略={self.strategy}{warn}")


# ---------------------------------------------------------------------------
# 推理分支
# ---------------------------------------------------------------------------

Reasoner = Callable[[str], Tuple[str, float, List[str]]]


class BranchRunner:
    """运行多个隔离的推理分支，记录耗时。"""

    def __init__(self) -> None:
        self.branches: List[Tuple[str, Reasoner]] = []

    def add(self, branch_id: str, reasoner: Reasoner) -> None:
        if any(bid == branch_id for bid, _ in self.branches):
            raise AggregationError(f"分支 id 重复: {branch_id}")
        self.branches.append((branch_id, reasoner))

    def run(self, query: str) -> List[BranchResult]:
        results: List[BranchResult] = []
        for bid, reasoner in self.branches:
            start = time.perf_counter()
            answer, conf, evidence = reasoner(query)
            latency = (time.perf_counter() - start) * 1000
            results.append(BranchResult(bid, answer, conf, evidence, round(latency, 3)))
        return results


# ---------------------------------------------------------------------------
# 聚合器
# ---------------------------------------------------------------------------

class Aggregator:
    """把多路分支结果聚合成一个结论。"""

    def __init__(self, disagreement_threshold: float = 0.6) -> None:
        self.disagreement_threshold = disagreement_threshold

    def aggregate(self, results: List[BranchResult], strategy: Strategy) -> AggregatedResult:
        if not results:
            raise AggregationError("没有可聚合的分支结果")
        strategy = Strategy(strategy) if isinstance(strategy, str) else strategy

        if strategy == Strategy.MAJORITY:
            answer = self._majority(results)
            conf = sum(r.confidence for r in results if r.answer == answer) / \
                   max(1, sum(1 for r in results if r.answer == answer))
        elif strategy == Strategy.WEIGHTED:
            answer = self._weighted(results)
            total_w = sum(r.confidence for r in results if r.answer == answer)
            all_w = sum(r.confidence for r in results)
            conf = total_w / all_w if all_w else 0.0
        elif strategy == Strategy.CONFIDENCE:
            best = max(results, key=lambda r: r.confidence)
            answer = best.answer
            conf = best.confidence
        else:
            raise AggregationError(f"未知策略: {strategy}")

        votes: Dict[str, int] = {}
        for r in results:
            votes[r.answer] = votes.get(r.answer, 0) + 1
        top_votes = max(votes.values())
        consensus = top_votes / len(results)
        disagreement = 1.0 - consensus
        warned = disagreement >= self.disagreement_threshold
        return AggregatedResult(
            answer=answer, confidence=round(conf, 4), strategy=strategy.value,
            vote_distribution=votes, consensus=round(consensus, 4),
            disagreement=round(disagreement, 4), branch_count=len(results),
            warned=warned,
        )

    @staticmethod
    def _majority(results: List[BranchResult]) -> str:
        votes: Dict[str, int] = {}
        for r in results:
            votes[r.answer] = votes.get(r.answer, 0) + 1
        # 平票时取置信度总和最高者
        return max(votes, key=lambda a: (votes[a], sum(r.confidence for r in results if r.answer == a)))

    @staticmethod
    def _weighted(results: List[BranchResult]) -> str:
        weights: Dict[str, float] = {}
        for r in results:
            weights[r.answer] = weights.get(r.answer, 0.0) + r.confidence
        return max(weights, key=lambda a: weights[a])

    def confidence_interval(self, results: List[BranchResult]) -> Tuple[float, float]:
        """用分支置信度的标准误给出 95% 近似区间。"""
        confs = [r.confidence for r in results]
        if len(confs) < 2:
            return (confs[0] if confs else 0.0, confs[0] if confs else 0.0)
        mean = statistics.mean(confs)
        stderr = statistics.stdev(confs) / math.sqrt(len(confs))
        return (round(mean - 1.96 * stderr, 4), round(mean + 1.96 * stderr, 4))


# ---------------------------------------------------------------------------
# 并发执行 + 分歧诊断 + 历史
# ---------------------------------------------------------------------------

class ParallelBranchRunner(BranchRunner):
    """用线程池真实并发执行分支（对 I/O 型 reasoner 有意义）。"""

    def __init__(self, max_workers: int = 4) -> None:
        super().__init__()
        self.max_workers = max_workers

    def run(self, query: str, parallel: bool = True) -> List[BranchResult]:
        if not parallel:
            return super().run(query)
        from concurrent.futures import ThreadPoolExecutor

        def invoke(item):
            bid, reasoner = item
            start = time.perf_counter()
            answer, conf, evidence = reasoner(query)
            latency = (time.perf_counter() - start) * 1000
            return BranchResult(bid, answer, conf, evidence, round(latency, 3))

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            results = list(pool.map(invoke, self.branches))
        # 保持原始分支顺序，便于审计对齐
        order = {bid: idx for idx, (bid, _) in enumerate(self.branches)}
        return sorted(results, key=lambda r: order[r.branch_id])


@dataclass
class OutlierReport:
    """离群分支诊断结果。"""

    outlier_ids: List[str]
    majority_answer: str
    method: str

    def describe(self) -> str:
        ids = ",".join(self.outlier_ids) if self.outlier_ids else "无"
        return f"多数答案={self.majority_answer} 离群分支={ids} 方法={self.method}"


class DisagreementAnalyzer:
    """诊断分歧来源：找出与多数答案不一致、且置信度明显偏低的分支。"""

    def find_outliers(self, results: List[BranchResult], conf_gap: float = 0.15) -> OutlierReport:
        if not results:
            raise AggregationError("没有可诊断的分支结果")
        votes: Dict[str, int] = {}
        for r in results:
            votes[r.answer] = votes.get(r.answer, 0) + 1
        majority = max(votes, key=lambda a: votes[a])
        avg_conf = statistics.mean(r.confidence for r in results)
        outliers = [
            r.branch_id for r in results
            if r.answer != majority and avg_conf - r.confidence > conf_gap
        ]
        return OutlierReport(outliers, majority, "vote+confidence-gap")

    def entropy(self, results: List[BranchResult]) -> float:
        """答案分布的香农熵，越高说明分歧越分散。"""
        votes: Dict[str, int] = {}
        for r in results:
            votes[r.answer] = votes.get(r.answer, 0) + 1
        n = len(results)
        h = 0.0
        for count in votes.values():
            p = count / n
            h -= p * math.log2(p)
        return round(h, 4)


@dataclass
class HistoryEntry:
    """一次聚合的历史记录。"""

    query: str
    result: AggregatedResult
    ts: float = field(default_factory=time.time)


class AggregationHistory:
    """聚合历史：追踪多次查询的结论稳定性。"""

    def __init__(self) -> None:
        self.entries: List[HistoryEntry] = []

    def record(self, query: str, result: AggregatedResult) -> None:
        self.entries.append(HistoryEntry(query, result))

    def stability(self) -> float:
        """结论一致率：最常见答案占比。"""
        if not self.entries:
            return 0.0
        answers = [e.result.answer for e in self.entries]
        top = max(set(answers), key=answers.count)
        return round(answers.count(top) / len(answers), 4)

    def avg_disagreement(self) -> float:
        if not self.entries:
            return 0.0
        return round(statistics.mean(e.result.disagreement for e in self.entries), 4)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def build_demo_branches() -> BranchRunner:
    """构造 5 个分支：3 个认为 'approve'，2 个认为 'reject'。"""
    runner = BranchRunner()

    def make(answer, conf, keyword):
        def reasoner(q):
            hit = 1 if keyword.lower() in q.lower() else 0
            c = conf * (0.9 + 0.1 * hit)
            return answer, min(c, 1.0), [f"规则命中{keyword}", f"基础置信度{conf}"]
        return reasoner

    runner.add("b1-optimist", make("approve", 0.85, "good"))
    runner.add("b2-optimist", make("approve", 0.80, "good"))
    runner.add("b3-pragmatist", make("approve", 0.70, "safe"))
    runner.add("b4-skeptic", make("reject", 0.75, "risk"))
    runner.add("b5-auditor", make("reject", 0.65, "compliance"))
    return runner


def demo() -> None:
    print("=== 并行推理聚合器 · 真实运行 ===")
    runner = build_demo_branches()
    results = runner.run("This request looks good and safe")
    print(f"[1] 分支数: {len(results)}")
    for r in results:
        print(f"    {r.branch_id}: answer={r.answer} conf={r.confidence:.3f} "
              f"latency={r.latency_ms}ms evidence={r.evidence}")

    agg = Aggregator(disagreement_threshold=0.6)
    print("\n[2] 多策略聚合:")
    for strategy in [Strategy.MAJORITY, Strategy.WEIGHTED, Strategy.CONFIDENCE]:
        out = agg.aggregate(results, strategy)
        print("   ", out.describe())
        print(f"       票分布={out.vote_distribution}")

    print("\n[3] 高分歧场景:")
    tied = [
        BranchResult("x", "yes", 0.8),
        BranchResult("y", "no", 0.8),
        BranchResult("z", "maybe", 0.8),
    ]
    out = agg.aggregate(tied, Strategy.MAJORITY)
    print("   ", out.describe())

    print(f"\n[4] 置信度区间: {agg.confidence_interval(results)}")

    print("\n[5] 分歧诊断:")
    analyzer = DisagreementAnalyzer()
    print("   ", analyzer.find_outliers(results).describe())
    print(f"    答案分布熵={analyzer.entropy(results)}")
    print("   ", analyzer.find_outliers(tied).describe())
    print(f"    高分歧熵={analyzer.entropy(tied)}")

    print("\n[6] 并发执行:")
    prunner = ParallelBranchRunner(max_workers=3)
    prunner.add("p1", lambda q: ("approve", 0.9, ["good"]))
    prunner.add("p2", lambda q: ("reject", 0.6, ["risk"]))
    prunner.add("p3", lambda q: ("approve", 0.7, ["good"]))
    presults = prunner.run("This looks good")
    print(f"    并发分支数={len(presults)} 顺序={[r.branch_id for r in presults]}")

    print("\n[7] 聚合历史:")
    hist = AggregationHistory()
    for q in ["looks good", "looks good again", "has risk"]:
        res = agg.aggregate(build_demo_branches().run(q), Strategy.MAJORITY)
        hist.record(q, res)
    print(f"    记录数={len(hist.entries)} 结论一致率={hist.stability()} "
          f"平均分歧={hist.avg_disagreement()}")

    print("\n[8] 空结果拦截:")
    try:
        agg.aggregate([], Strategy.MAJORITY)
    except AggregationError as e:
        print(f"    已拦截: {e}")


if __name__ == "__main__":
    demo()
