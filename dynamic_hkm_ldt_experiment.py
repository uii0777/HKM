
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Dynamic-HKM Resource-Aware Joint Strategy Experiment

策略参数：
    L: 密钥长度
    D: 密钥派生层级
    T: 密钥更新周期

优化指标：
    CPU 开销
    通信开销
    存储开销
    操作时延

硬约束：
    1. 安全等级要求
    2. 最大密钥有效周期
    3. 最大允许操作时延

注意：
    1. CPU 开销目前只统计密钥生成和派生开销。
    2. AES-GCM 数据加密时延单独测量，不混入每小时密钥管理 CPU 开销。
    3. 通信开销是逻辑估算，不是实际抓包字节数。
    4. 存储开销是简化估算，不包含完整元数据。
    5. 联合策略模式可使用评分换算预算或按实测剩余资源分配预算。评分也可用于动态加权。
"""

import argparse
import csv
import math
import os
import random
import statistics
import time
from dataclasses import dataclass, asdict
from itertools import combinations
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
except ImportError:
    raise SystemExit(
        "缺少 cryptography 库，请执行：\n"
        "pip3 install cryptography"
    )


# ============================================================
# 1. 实验参数
# ============================================================

KEY_LENGTHS = [128, 192, 256]
HIERARCHY_DEPTHS = [1, 2, 3]
UPDATE_PERIODS = [5, 10, 30, 60]

SECURITY_REQUIREMENTS = {
    "low": {
        "min_key_length": 128,
        "min_depth": 1,
    },
    "medium": {
        "min_key_length": 192,
        "min_depth": 2,
    },
    "high": {
        "min_key_length": 256,
        "min_depth": 3,
    },
}

# 固定归一化参考值。
# 这些值只用于综合代价归一化，不是资源硬约束。
NORMALIZATION_REFERENCES = {
    "cpu_ms_hour": 10.0,
    "comm_bytes_hour": 2000.0,
    "storage_bytes": 256.0,
    "latency_ms": 100.0,
}

# 时延权重参考范围
LATENCY_REFERENCE_MS = 100.0
LATENCY_MIN_MS = 1.0


# ============================================================
# 2. 数据结构
# ============================================================

@dataclass
class Measurement:
    key_length: int
    depth: int

    key_management_latency_ms: float

    aes_1kb_latency_ms: float
    aes_4kb_latency_ms: float
    aes_16kb_latency_ms: float

    combined_latency_ms: float
    key_management_throughput: float


@dataclass
class StrategyResult:
    key_length: int
    depth: int
    update_period: int

    key_management_latency_ms: float
    aes_1kb_latency_ms: float
    aes_4kb_latency_ms: float
    aes_16kb_latency_ms: float

    combined_latency_ms: float
    key_management_throughput: float

    cpu_cost_ms_hour: float
    communication_cost_bytes_hour: float
    storage_cost_bytes: float

    feasible: bool
    reject_reason: str

    weight_cpu: float
    weight_comm: float
    weight_storage: float
    weight_latency: float

    normalized_cpu: float
    normalized_comm: float
    normalized_storage: float
    normalized_latency: float

    comprehensive_cost: Optional[float]


# ============================================================
# 3. 密钥生成与层次化派生
# ============================================================

def derive_hierarchical_key(
    key_length: int,
    depth: int
) -> bytes:
    """
    生成根密钥，并按照指定层级进行 HKDF-SHA256 派生。

    depth=1:
        K_root -> K_device

    depth=2:
        K_root -> K_group -> K_device

    depth=3:
        K_root -> K_service -> K_group -> K_device
    """

    key_bytes = key_length // 8

    root_key = os.urandom(key_bytes)
    current_key = root_key

    for level in range(1, depth + 1):
        info = (
            f"Dynamic-HKM-Level-{level}-"
            f"Depth-{depth}-Key-{key_length}"
        ).encode("utf-8")

        hkdf = HKDF(
            algorithm=hashes.SHA256(),
            length=key_bytes,
            salt=None,
            info=info,
        )

        current_key = hkdf.derive(current_key)

    return current_key


def derive_scoped_key(key_length, depth, root_key, device, group, service="iot"):
    """Derive a device key within a named group and service under a KMS root."""
    if key_length not in KEY_LENGTHS or depth not in HIERARCHY_DEPTHS or len(root_key) != key_length // 8:
        raise ValueError("密钥长度、派生层级或根密钥长度无效")
    labels = [("service", service), ("group", group), ("device", device)][-depth:]
    key = root_key
    for layer, identity in labels:
        info = f"Dynamic-HKM/v2/{depth}/{layer}/{identity}".encode()
        key = HKDF(hashes.SHA256(), key_length // 8, None, info).derive(key)
    return key


# ============================================================
# 4. 性能测量
# ============================================================

def measure_key_management(
    key_length: int,
    depth: int,
    repetitions: int
) -> float:
    """
    测量根密钥生成 + 层次化密钥派生的平均时延。
    """

    start = time.perf_counter_ns()

    for _ in range(repetitions):
        derive_hierarchical_key(key_length, depth)

    end = time.perf_counter_ns()

    total_ms = (end - start) / 1_000_000

    return total_ms / repetitions


def measure_aes_encryption(
    key_length: int,
    payload_size: int,
    repetitions: int
) -> float:
    """
    测量 AES-GCM 加密时延。

    AES-128 / AES-192 / AES-256
    分别对应 16 / 24 / 32 字节密钥。
    """

    key = os.urandom(key_length // 8)
    aesgcm = AESGCM(key)

    plaintext = os.urandom(payload_size)

    # 预先生成 nonce，避免将随机数生成时间计入加密时延。
    nonces = [
        i.to_bytes(12, byteorder="big")
        for i in range(repetitions)
    ]

    # 预热
    warmup_count = min(20, repetitions)

    for i in range(warmup_count):
        aesgcm.encrypt(nonces[i], plaintext, None)

    start = time.perf_counter_ns()

    for i in range(repetitions):
        aesgcm.encrypt(nonces[i], plaintext, None)

    end = time.perf_counter_ns()

    total_ms = (end - start) / 1_000_000

    return total_ms / repetitions


# ============================================================
# 5. 单个候选策略的实验测量
# ============================================================

def benchmark_candidate(
    key_length: int,
    depth: int,
    repetitions: int
) -> Measurement:

    # 密钥管理操作预热
    for _ in range(min(20, repetitions)):
        derive_hierarchical_key(key_length, depth)

    key_management_latency = measure_key_management(
        key_length,
        depth,
        repetitions
    )

    aes_1kb = measure_aes_encryption(
        key_length,
        1024,
        repetitions
    )

    aes_4kb = measure_aes_encryption(
        key_length,
        4096,
        repetitions
    )

    aes_16kb = measure_aes_encryption(
        key_length,
        16384,
        repetitions
    )

    combined_latency = key_management_latency + aes_1kb

    throughput = (
        1000.0 / key_management_latency
        if key_management_latency > 0
        else 0.0
    )

    return Measurement(
        key_length=key_length,
        depth=depth,

        key_management_latency_ms=key_management_latency,

        aes_1kb_latency_ms=aes_1kb,
        aes_4kb_latency_ms=aes_4kb,
        aes_16kb_latency_ms=aes_16kb,

        combined_latency_ms=combined_latency,
        key_management_throughput=throughput,
    )


# ============================================================
# 6. 动态权重计算
# ============================================================

def clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


def calculate_dynamic_weights(
    cpu_score: float,
    comm_score: float,
    storage_score: float,
    max_latency_ms: float,
    freshness_priority: float = 0.0,
) -> Dict[str, float]:
    """
    根据资源能力和业务时延要求计算动态权重。

    资源能力越低，对应资源开销权重越高。
    业务最大允许时延越严格，时延权重越高。

    总体资源评分不参与权重计算，避免重复计权。
    """

    cpu_urgency = 1.0 - cpu_score / 100.0
    comm_urgency = 1.0 - comm_score / 100.0
    storage_urgency = 1.0 - storage_score / 100.0

    latency_urgency = clip(
        (
            LATENCY_REFERENCE_MS - max_latency_ms
        ) / (
            LATENCY_REFERENCE_MS - LATENCY_MIN_MS
        ),
        0.0,
        1.0,
    )

    raw_weights = {
        "cpu": 1.0 + cpu_urgency,
        "comm": 1.0 + comm_urgency,
        "storage": 1.0 + storage_urgency,
        "latency": 1.0 + latency_urgency,
    }
    if freshness_priority > 0:
        raw_weights["freshness"] = freshness_priority

    total = sum(raw_weights.values())

    return {
        name: value / total
        for name, value in raw_weights.items()
    }


# ============================================================
# 7. 硬约束判断
# ============================================================

def check_hard_constraints(
    key_length: int,
    depth: int,
    update_period: int,
    combined_latency_ms: float,
    security: str,
    max_key_lifetime: int,
    max_latency_ms: float,
) -> Tuple[bool, str]:

    requirements = SECURITY_REQUIREMENTS[security]

    reasons = []

    # 安全等级约束
    if key_length < requirements["min_key_length"]:
        reasons.append(
            f"密钥长度不足({key_length}<{requirements['min_key_length']})"
        )

    if depth < requirements["min_depth"]:
        reasons.append(
            f"派生层级不足({depth}<{requirements['min_depth']})"
        )

    # 密钥有效周期约束
    if update_period > max_key_lifetime:
        reasons.append(
            f"密钥有效周期超限({update_period}>{max_key_lifetime}min)"
        )

    # 业务最大允许时延约束
    if combined_latency_ms > max_latency_ms:
        reasons.append(
            f"操作时延超限({combined_latency_ms:.4f}>{max_latency_ms}ms)"
        )

    if reasons:
        return False, "; ".join(reasons)

    return True, "满足硬约束"


# ============================================================
# 8. 候选策略代价计算
# ============================================================

def build_strategy_result(
    measurement: Measurement,
    update_period: int,
    device_count: int,
    security: str,
    max_key_lifetime: int,
    max_latency_ms: float,
    weights: Dict[str, float],
) -> StrategyResult:

    key_length = measurement.key_length
    depth = measurement.depth

    key_bytes = key_length // 8

    # 每小时密钥更新次数
    updates_per_hour = 60.0 / update_period

    # --------------------------------------------------------
    # CPU 开销
    # 只计算密钥生成和层次化派生。
    # 暂不包含持续 AES-GCM 数据加密的 CPU 开销。
    # --------------------------------------------------------

    cpu_cost = (
        measurement.key_management_latency_ms
        * updates_per_hour
    )

    # --------------------------------------------------------
    # 通信开销
    #
    # 逻辑估算：
    # 每个设备收到一次密钥数据及 16B 附加认证数据。
    #
    # 不是实际抓包字节数。
    # --------------------------------------------------------

    communication_cost = (
        (key_bytes + 16)
        * device_count
        * updates_per_hour
    )

    # --------------------------------------------------------
    # 存储开销
    #
    # 简化模型：
    # 根密钥 + 设备侧密钥。
    #
    # 中间派生密钥不持久化。
    # --------------------------------------------------------

    storage_cost = 2 * key_bytes

    # --------------------------------------------------------
    # 硬约束
    # --------------------------------------------------------

    feasible, reject_reason = check_hard_constraints(
        key_length=key_length,
        depth=depth,
        update_period=update_period,
        combined_latency_ms=measurement.combined_latency_ms,
        security=security,
        max_key_lifetime=max_key_lifetime,
        max_latency_ms=max_latency_ms,
    )

    # --------------------------------------------------------
    # 固定参考值归一化
    #
    # 这些值只用于不同量纲之间的比较。
    # 不再作为硬预算。
    # --------------------------------------------------------

    normalized_cpu = (
        cpu_cost / NORMALIZATION_REFERENCES["cpu_ms_hour"]
    )

    normalized_comm = (
        communication_cost
        / NORMALIZATION_REFERENCES["comm_bytes_hour"]
    )

    normalized_storage = (
        storage_cost
        / NORMALIZATION_REFERENCES["storage_bytes"]
    )

    normalized_latency = (
        measurement.combined_latency_ms
        / NORMALIZATION_REFERENCES["latency_ms"]
    )

    # --------------------------------------------------------
    # 综合代价
    # --------------------------------------------------------

    comprehensive_cost = None

    if feasible:
        comprehensive_cost = (
            weights["cpu"] * normalized_cpu
            + weights["comm"] * normalized_comm
            + weights["storage"] * normalized_storage
            + weights["latency"] * normalized_latency
        )

    return StrategyResult(
        key_length=key_length,
        depth=depth,
        update_period=update_period,

        key_management_latency_ms=(
            measurement.key_management_latency_ms
        ),

        aes_1kb_latency_ms=measurement.aes_1kb_latency_ms,
        aes_4kb_latency_ms=measurement.aes_4kb_latency_ms,
        aes_16kb_latency_ms=measurement.aes_16kb_latency_ms,

        combined_latency_ms=measurement.combined_latency_ms,
        key_management_throughput=(
            measurement.key_management_throughput
        ),

        cpu_cost_ms_hour=cpu_cost,
        communication_cost_bytes_hour=communication_cost,
        storage_cost_bytes=storage_cost,

        feasible=feasible,
        reject_reason=reject_reason,

        weight_cpu=weights["cpu"],
        weight_comm=weights["comm"],
        weight_storage=weights["storage"],
        weight_latency=weights["latency"],

        normalized_cpu=normalized_cpu,
        normalized_comm=normalized_comm,
        normalized_storage=normalized_storage,
        normalized_latency=normalized_latency,

        comprehensive_cost=comprehensive_cost,
    )


# ============================================================
# 9. CSV 保存
# ============================================================

def save_results(
    results: List[StrategyResult],
    output_file: str
):

    if not results:
        return

    fieldnames = list(asdict(results[0]).keys())

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for result in results:
            writer.writerow(asdict(result))


# ============================================================
# 10. 结果展示
# ============================================================

def longest_allowed_period(max_key_lifetime):
    return max((period for period in UPDATE_PERIODS if period <= max_key_lifetime), default=None)


def print_summary(
    results: List[StrategyResult],
    weights: Dict[str, float],
    security: str,
    max_key_lifetime: int,
    max_latency_ms: float,
):

    feasible_results = [
        r for r in results
        if r.feasible
    ]

    print("\n" + "=" * 70)
    print("Dynamic-HKM Joint Strategy Decision")
    print("=" * 70)

    print(f"Security level       : {security.upper()}")
    print(f"Maximum key lifetime : {max_key_lifetime} min")
    print(f"Maximum latency      : {max_latency_ms:.2f} ms")

    print("\n[Dynamic Weights]")

    print(f"CPU      : {weights['cpu']:.4f}")
    print(f"COMM     : {weights['comm']:.4f}")
    print(f"STORAGE  : {weights['storage']:.4f}")
    print(f"LATENCY  : {weights['latency']:.4f}")

    print("\n[Feasibility]")

    print(f"Total candidate strategies : {len(results)}")
    print(f"Feasible strategies        : {len(feasible_results)}")
    print(f"Infeasible strategies      : {len(results) - len(feasible_results)}")

    if not feasible_results:
        print("\n[Warning] No feasible strategy found.")
        print("请检查安全等级、最大密钥有效周期和最大允许时延。")
        return

    feasible_results.sort(
        key=lambda x: x.comprehensive_cost
    )

    period = longest_allowed_period(max_key_lifetime)
    best = next(result for result in feasible_results if result.update_period == period)

    print("\n" + "-" * 70)
    print("[Selected Strategy]")
    print("-" * 70)

    print(f"Key length              : AES-{best.key_length}")
    print(f"Hierarchy depth         : {best.depth}")
    print(f"Update period           : {best.update_period} min")

    print(f"Comprehensive cost      : {best.comprehensive_cost:.6f}")

    print("\n[Performance]")

    print(
        f"Key management latency : "
        f"{best.key_management_latency_ms:.6f} ms"
    )

    print(
        f"AES-GCM 1KB latency    : "
        f"{best.aes_1kb_latency_ms:.6f} ms"
    )

    print(
        f"AES-GCM 4KB latency    : "
        f"{best.aes_4kb_latency_ms:.6f} ms"
    )

    print(
        f"AES-GCM 16KB latency   : "
        f"{best.aes_16kb_latency_ms:.6f} ms"
    )

    print(
        f"Combined latency       : "
        f"{best.combined_latency_ms:.6f} ms"
    )

    print(
        f"Key management throughput : "
        f"{best.key_management_throughput:.2f} ops/s"
    )

    print("\n[Resource Costs]")

    print(
        f"CPU cost/hour          : "
        f"{best.cpu_cost_ms_hour:.6f} ms"
    )

    print(
        f"Communication/hour     : "
        f"{best.communication_cost_bytes_hour:.2f} Bytes"
    )

    print(
        f"Storage                : "
        f"{best.storage_cost_bytes:.2f} Bytes"
    )

    print("\n[Top 5 Feasible Strategies]")

    print(
        f"{'Rank':<6}"
        f"{'L':<8}"
        f"{'D':<8}"
        f"{'T(min)':<10}"
        f"{'Latency(ms)':<16}"
        f"{'Cost':<12}"
    )

    for index, item in enumerate(feasible_results[:5], 1):
        print(
            f"{index:<6}"
            f"{item.key_length:<8}"
            f"{item.depth:<8}"
            f"{item.update_period:<10}"
            f"{item.combined_latency_ms:<16.6f}"
            f"{item.comprehensive_cost:<12.6f}"
        )

    print("\n" + "=" * 70)


# ============================================================
# 11. 主程序
# ============================================================

def exit_weight_profiles(args):
    """Rank two measured rekey scopes with fixed costs and a fixed exit rate."""
    scenarios = (('通信紧张', 10.0, 90.0), ('存储紧张', 90.0, 10.0))
    strategies = {"global": 1, "group_local": 2}
    dimensions = ("cpu", "comm", "storage", "latency")
    measurements = {strategy: [] for strategy in strategies}
    try:
        with open(args.exit_costs, encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                strategy = row["strategy"]
                if int(row["depth"]) != strategies[strategy]:
                    raise ValueError(f"{strategy} 的派生层级与换钥范围不一致")
                measurements[strategy].append(row)
        if not all(measurements.values()):
            raise ValueError("CSV 必须包含全局换钥和群组局部换钥两组测量")
        contexts = {
            (int(row["key_length_bits"]), row["exit_device"], row["benchmark_host"])
            for rows in measurements.values() for row in rows
        }
        if len(contexts) != 1:
            raise ValueError("两组测量必须使用相同的密钥长度、退出设备和基准设备")
        key_length, exit_device, host = contexts.pop()
        constraints = SECURITY_REQUIREMENTS[args.security]
        costs = {}
        for strategy, rows in measurements.items():
            def median(field):
                values = [float(row[field]) for row in rows]
                if any(not math.isfinite(value) or value < 0 for value in values):
                    raise ValueError(f"{field} 包含无效的成本")
                return statistics.median(values)

            depth = strategies[strategy]
            latency_ms = median("exit_wall_us") / 1000
            if (key_length < constraints["min_key_length"]
                    or depth < constraints["min_depth"]
                    or latency_ms > args.max_latency):
                print(f"{strategy} (D={depth}) 超出当前长度、层级或时延约束")
                continue
            costs[strategy] = {
                "cpu": median("exit_process_cpu_us") / 1000 * args.exit_events_per_hour
                / NORMALIZATION_REFERENCES["cpu_ms_hour"],
                "comm": median("total_protocol_bytes") * args.exit_events_per_hour
                / NORMALIZATION_REFERENCES["comm_bytes_hour"],
                "storage": median("kms_key_material_bytes") / NORMALIZATION_REFERENCES["storage_bytes"],
                "latency": latency_ms / NORMALIZATION_REFERENCES["latency_ms"],
            }
    except (OSError, KeyError, ValueError) as error:
        raise SystemExit(f"无法读取退出实验成本：{error}") from error

    if len(costs) != 2:
        raise SystemExit("权重切换实验需要两种换钥方案同时满足当前业务约束。")
    profiles = []
    for label, comm_score, storage_score in scenarios:
        weights = calculate_dynamic_weights(args.cpu_score, comm_score, storage_score, args.max_latency)
        scores = {strategy: sum(weights[name] * cost[name] for name in dimensions)
                  for strategy, cost in costs.items()}
        winner = min(scores, key=scores.get)
        tied = math.isclose(scores["global"], scores["group_local"], rel_tol=0, abs_tol=1e-12)
        profiles.append({"label": label, "comm_score": comm_score, "storage_score": storage_score,
                         "scores": scores, "strategy": None if tied else winner,
                         "depth": None if tied else strategies[winner]})
    return {"key_length": key_length, "exit_device": exit_device, "host": host}, profiles


def compare_exit_weights(args):
    context, profiles = exit_weight_profiles(args)
    print(f"固定条件 {context['host']} 测量 {context['exit_device']} 退出 | {context['key_length']} bit | "
          f"每小时退出 {args.exit_events_per_hour:.6g} 次 | CPU 评分 {args.cpu_score:g}")
    for profile in profiles:
        scores = profile["scores"]
        selected = (f"{profile['strategy']} (D={profile['depth']})" if profile["strategy"] else "并列")
        print(f"{profile['label']} | 一级 {scores['global']:.6f} | 二级 {scores['group_local']:.6f} | 选中 {selected}")
    winners = [profile["strategy"] for profile in profiles]
    switched = all(winners) and winners[0] != winners[1]
    print(f"仅改变权重是否触发派生层级切换：{'是' if switched else '否'}")


def audit_device_runs(directory):
    """Freeze each online phase's measured costs and vary only resource weights."""
    phases = ("low", "high_cpu", "recovery")
    dimensions = ("cpu", "comm", "storage", "latency")
    totals = {"fixed": 0, "switch": 0, "tie": 0, "incomplete": 0}
    summaries = sorted(directory.glob("joint_online_*/phase_summary.csv"))
    if not summaries:
        raise SystemExit(f"{directory} 中没有找到单设备在线阶段汇总。")
    for path in summaries:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            summaries_by_phase = {row["phase"]: row for row in csv.DictReader(handle)}
        for index, phase in enumerate(phases, start=1):
            case = f"{path.parent.name}/{phase}"
            candidate_path = path.parent / f"{index}_{phase}_candidates.csv"
            if phase not in summaries_by_phase or not candidate_path.is_file():
                print(f"{case} 缺少阶段数据")
                totals["incomplete"] += 1
                continue
            summary = summaries_by_phase[phase]
            period = longest_allowed_period(int(summary["max_key_lifetime_min"]))
            deadline = float(summary["operation_deadline_ms"])
            with candidate_path.open(encoding="utf-8-sig", newline="") as handle:
                costs = {
                    (int(row["key_length"]), int(row["depth"])):
                    tuple(float(row["normalized_" + name]) for name in dimensions)
                    for row in csv.DictReader(handle)
                    if row["feasible"].lower() == "true" and int(row["update_period"]) == period
                }
            if not costs:
                print(f"{case} T={period} 无可行 L,D")
                totals["incomplete"] += 1
                continue
            winners = {}
            for resources in product((0, 100), repeat=3):
                weights = calculate_dynamic_weights(*resources, deadline)
                scores = {policy: sum(weights[name] * value for name, value in zip(dimensions, values))
                          for policy, values in costs.items()}
                minimum = min(scores.values())
                winners[resources] = {policy for policy, score in scores.items() if score - minimum <= 1e-12}
            common = set.intersection(*winners.values())
            unique = {next(iter(policies)): resources for resources, policies in winners.items()
                      if len(policies) == 1}
            if common:
                totals["fixed"] += 1
                print(f"{case} T={period} 始终最优的 L,D {sorted(common)}")
            elif len(unique) > 1:
                totals["switch"] += 1
                print(f"{case} T={period} L,D 随权重切换 {unique}")
            else:
                totals["tie"] += 1
                print(f"{case} T={period} 存在并列，极端评分下未找到两个不同的唯一最优解")
    print(f"汇总：始终最优 {totals['fixed']} 个阶段，明确反转 {totals['switch']} 个阶段，"
          f"并列待判 {totals['tie']} 个阶段，数据不足 {totals['incomplete']} 个阶段")


def read_joint_measurements(device_path, exit_path, prefer_operation_latency=False):
    with device_path.open(encoding="utf-8-sig", newline="") as handle:
        device = {}
        for row in csv.DictReader(handle):
            pair = int(row["key_length"]), int(row["depth"])
            latency = row["combined_latency_ms"]
            if prefer_operation_latency:
                latency = row.get("key_management_operation_latency_ms") or row["key_management_latency_ms"]
            measurement = (float(row["key_management_latency_ms"]), float(latency))
            if pair in device and device[pair] != measurement:
                raise ValueError("单设备成本文件包含同一 L,D 的多份测量，请只选择一个阶段。")
            device[pair] = measurement

    with exit_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    contexts = {(int(row["key_length_bits"]), row["exit_device"], row["benchmark_host"]) for row in rows}
    if len(contexts) != 1:
        raise ValueError("退出测量必须来自同一密钥长度、退出设备和基准设备。")
    measured_length, _, _ = contexts.pop()
    by_scope = {}
    for depth, strategy in ((1, "global"), (2, "group_local"), (3, "service_local")):
        selected = [row for row in rows if row["strategy"] == strategy and int(row["depth"]) == depth]
        if not selected and depth == 3:
            continue
        if not selected:
            raise ValueError(f"退出成本文件缺少 {strategy} 的测量。")
        by_scope[depth] = {
            name: statistics.median(float(row[name]) for row in selected)
            for name in ("recipients", "total_protocol_bytes", "kms_key_material_bytes", "exit_process_cpu_us")
        }
        encodings = {row.get("cost_encoding", "") for row in selected}
        if len(encodings) != 1 or not encodings <= {"", "policy_hex"}:
            raise ValueError(f"{strategy} 的密钥分发编码不一致或不受支持")
        if encodings == {"policy_hex"}:
            by_scope[depth]["policy_hex"] = True
    if any(not math.isfinite(cost) or cost < 0 for pair in device.values() for cost in pair) or any(
            not math.isfinite(cost) or cost < 0 for scope in by_scope.values() for cost in scope.values()):
        raise ValueError("测量成本必须是非负有限数值。")
    if not 0 < by_scope[2]["recipients"] <= by_scope[1]["recipients"]:
        raise ValueError("两种换钥范围的接收设备数无效。")
    if 3 in by_scope and not 0 < by_scope[3]["recipients"] <= by_scope[1]["recipients"]:
        raise ValueError("三级换钥范围的接收设备数无效。")
    return device, by_scope, measured_length


def joint_device_candidates(device, scope, measured_length, args, exit_rate=None):
    # Amortize one deployment's measured exit cost over all surviving devices.
    cohort = scope[1]["recipients"]
    refs = NORMALIZATION_REFERENCES
    rate_per_device = (args.exit_events_per_hour if exit_rate is None else exit_rate) / cohort
    for (length, depth), (derive_ms, latency_ms) in sorted(device.items()):
        if depth not in scope:
            continue
        exit_cost = scope[depth]
        # The measured JSON messages contain one Base64 ciphertext per receiver.
        # AES-GCM adds 16 bytes to the key payload. All other fields are held fixed.
        payload_delta = 4 * (math.ceil((length // 8 + 16) / 3)
                             - math.ceil((measured_length // 8 + 16) / 3))
        if exit_cost.get("policy_hex"):
            payload_delta = 4 * (length - measured_length) // 8
        exit_bytes = exit_cost["total_protocol_bytes"] + payload_delta * exit_cost["recipients"]
        for period in UPDATE_PERIODS:
            feasible, _ = check_hard_constraints(length, depth, period, latency_ms, args.security,
                                                  args.max_key_lifetime, args.max_latency)
            if not feasible:
                continue
            updates = 60 / period
            yield (length, depth, period), {
                "cpu": (derive_ms * updates + exit_cost["exit_process_cpu_us"] / 1000 * rate_per_device)
                       / refs["cpu_ms_hour"],
                "comm": ((length // 8 + 16) * updates + exit_bytes * rate_per_device)
                        / refs["comm_bytes_hour"],
                "storage": (length // 8 + exit_cost["kms_key_material_bytes"] * length / measured_length / cohort)
                           / refs["storage_bytes"],
                "latency": latency_ms / refs["latency_ms"],
                # In a regular periodic rotation, mean age is T/2. Normalize
                # against half of the business maximum lifetime.
                "freshness": period / args.max_key_lifetime,
            }


def strict_rate_intervals(lines):
    """Find rates where each affine cost line is strictly below all others."""
    tolerance = 1e-12
    for policy, (intercept, slope) in lines.items():
        lower, upper = 0.0, math.inf
        for other, (other_intercept, other_slope) in lines.items():
            if policy == other:
                continue
            difference = slope - other_slope
            budget = other_intercept - intercept
            if abs(difference) <= tolerance:
                if budget <= tolerance:
                    break
                continue
            crossing = budget / difference
            if difference > 0:
                upper = min(upper, crossing)
            else:
                lower = max(lower, crossing)
        else:
            if upper > lower + tolerance:
                yield policy, lower, upper


def scan_joint_exit_rate(args, device, scopes, measured_length):
    zero = dict(joint_device_candidates(device, scopes, measured_length, args, exit_rate=0))
    one = dict(joint_device_candidates(device, scopes, measured_length, args, exit_rate=1))
    intervals = []
    for resources in product((10, 50, 90), repeat=3):
        weights = calculate_dynamic_weights(*resources, args.max_latency, args.freshness_priority)
        lines = {}
        for policy, costs in zero.items():
            intercept = sum(weights[name] * value for name, value in costs.items())
            slope = sum(weights[name] * (one[policy][name] - value) for name, value in costs.items())
            lines[policy] = intercept, slope
        for policy, lower, upper in strict_rate_intervals(lines):
            intervals.append((policy, resources, lower, upper))
    overlaps = []
    for (first, first_scores, start, end), (second, second_scores, other_start, other_end) in combinations(intervals, 2):
        if first_scores == second_scores or first[1] == second[1] or first[2] == second[2]:
            continue
        lower, upper = max(start, other_start), min(end, other_end)
        if upper > lower + 1e-12:
            overlaps.append((lower, upper, first_scores, first, second_scores, second))
    if not overlaps:
        print("退出频率分析：这 27 组评分内，没有能让 D、T 同时切换的退出频率。")
        return
    lower, upper, first_scores, first, second_scores, second = min(overlaps)
    upper_label = "无上限" if math.isinf(upper) else f"{upper:.6g}"
    print(f"最早观察到 D、T 同时切换的频率区间 ({lower:.6g}, {upper_label}) 次/小时")
    print(f"在该区间内固定同一个退出频率，评分 {first_scores} 选 {first}，评分 {second_scores} 选 {second}。")


RESOURCE_LIMIT_DIMENSIONS = (
    ("cpu", "cpu_ms_hour", "CPU ms/h"),
    ("comm", "comm_bytes_hour", "通信 B/h"),
    ("storage", "storage_bytes", "存储 B"),
)


def decide_from_scores(candidates, scores, args, limits=None):
    if limits is None:
        limits = {name: capacity * score / 100 for (name, _, _), capacity, score
                  in zip(RESOURCE_LIMIT_DIMENSIONS, args.resource_capacity, scores)}
    feasible, rejected = {}, {}
    for policy, costs in candidates.items():
        exceeded = [f"{unit} {costs[name] * NORMALIZATION_REFERENCES[reference]:.4g}>{limits[name]:.4g}"
                    for name, reference, unit in RESOURCE_LIMIT_DIMENSIONS
                    if costs[name] * NORMALIZATION_REFERENCES[reference] > limits[name] + 1e-12]
        if exceeded:
            rejected[policy] = exceeded
        else:
            feasible[policy] = costs
    weights = calculate_dynamic_weights(*scores, args.max_latency, args.freshness_priority)
    return limits, feasible, rejected, weights


def rank_joint_costs(candidates, weights):
    return sorted((sum(weights[name] * value for name, value in costs.items()), policy)
                  for policy, costs in candidates.items())


def lowest_joint_policies(candidates, weights):
    ranking = rank_joint_costs(candidates, weights)
    if not ranking:
        return [], None
    best_cost = ranking[0][0]
    return [policy for cost, policy in ranking if cost - best_cost <= 1e-12], best_cost


def ldt_switch_type(before, after):
    if before is None or after is None:
        return None
    return "".join(name for name, first, second in zip("LDT", before, after) if first != second)


def report_switch_coverage(profiles, results):
    # One witness per policy is enough to establish each difference mask.
    examples = {}
    for (label, _, _), (_, _, winners) in zip(profiles, results):
        if len(winners) == 1:
            examples.setdefault(winners[0], label)
    found = {}
    for first, second in combinations(examples, 2):
        kind = ldt_switch_type(first, second)
        found.setdefault(kind, (first, second))
    print("\n状态两两对比：以下为可复测的状态对")
    for kind in ("L", "D", "T", "LD", "LT", "DT", "LDT"):
        if kind in found:
            first, second = found[kind]
            print(f"{kind} | {first} → {second} | {examples[first]} → {examples[second]}")
        else:
            print(f"{kind} | 本批实测状态未找到")


def report_decision_transition(before, after):
    first, first_weights, first_winners = before
    second, second_weights, second_winners = after
    print(f"可行集合变化：{'是' if first.keys() != second.keys() else '否'}")
    print(f"最优配置变化：{first_winners} → {second_winners}")
    if len(first_winners) == len(second_winners) == 1:
        kind = ldt_switch_type(first_winners[0], second_winners[0])
        print(f"切换类型 {kind or '保持原策略'}")
    shared = {policy: first[policy] for policy in first.keys() & second.keys()}
    if shared:
        first_shared, _ = lowest_joint_policies(shared, first_weights)
        second_shared, _ = lowest_joint_policies(shared, second_weights)
        print(f"固定共同可行候选，只改变权重：{first_shared} → {second_shared}")
    else:
        print("两组没有共同可行候选，无法单独比较权重效果。")


def report_score_decisions(args, candidates):
    first = (args.cpu_score, args.comm_score, args.storage_score)
    profiles = args.mlp_profiles or [("状态 1", first, None)]
    if args.compare_scores:
        profiles.append(("状态 2", tuple(args.compare_scores), None))
    brief = len(profiles) > 2
    results = []
    if args.resource_shares:
        print("实测预算 = CPU 剩余核数、TCP 实测吞吐、密钥存储剩余分别按单位换算后乘以分配比例。")
        print(f"CPU / 通信 / 存储分配比例 {tuple(args.resource_shares)}")
    else:
        print("资源预算计算：评分 / 100 × 对应资源满分时分配给密钥管理的预算。")
    for label, scores, measured_limits in profiles:
        limits, feasible, rejected, weights = decide_from_scores(candidates, scores, args, measured_limits)
        winners, cost = lowest_joint_policies(feasible, weights)
        budget = " | ".join(f"{unit}={limits[name]:.4g}" for name, _, unit in RESOURCE_LIMIT_DIMENSIONS)
        results.append((feasible, weights, winners))
        if brief:
            selection = f"最优 {winners} | 综合成本 {cost:.6f}" if winners else "无可行配置"
            print(f"{label} | 预算 {budget} | 可行 {len(feasible)}/{len(candidates)} | {selection}")
            continue
        print(f"\nCPU / 通信 / 存储评分 {scores}")
        print(f"资源预算 {budget}")
        for policy, reasons in sorted(rejected.items()):
            print(f"排除 {policy} | " + "，".join(reasons))
        print(f"资源筛选后可行 {len(feasible)}/{len(candidates)} 项")
        print("权重 " + " | ".join(f"{name}={value:.4f}" for name, value in weights.items()))
        for total, policy in rank_joint_costs(feasible, weights):
            costs = feasible[policy]
            quantities = " | ".join(f"{unit}={costs[name] * NORMALIZATION_REFERENCES[reference]:.4g}"
                                     for name, reference, unit in RESOURCE_LIMIT_DIMENSIONS)
            print(f"{policy} | {quantities} | 时延 ms={costs['latency'] * NORMALIZATION_REFERENCES['latency_ms']:.4g}"
                  f" | 平均密钥年龄 min={policy[2] / 2:g} | 综合成本 {total:.6f}")
        if winners:
            print(f"最优 {winners} | 综合成本 {cost:.6f}")
        else:
            print("无可行配置，详见上述资源超限原因。")

    if len(results) == 2:
        print()
        report_decision_transition(*results)
    elif brief:
        for index, (before, after) in enumerate(zip(results, results[1:])):
            print(f"\n{profiles[index][0]} → {profiles[index + 1][0]}")
            report_decision_transition(before, after)
    if args.mlp_profiles and len(results) >= 2:
        report_switch_coverage(profiles, results)


def compare_joint_device(args):
    if args.freshness_priority is None or not math.isfinite(args.freshness_priority) or args.freshness_priority <= 0:
        raise SystemExit("联合实验需要指定正数 --freshness-priority，表示业务对密钥新鲜度的偏好。")
    try:
        device, scopes, measured_length = read_joint_measurements(args.joint_device_costs, Path(args.exit_costs))
        candidates = dict(joint_device_candidates(device, scopes, measured_length, args))
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"无法读取联合实验成本：{error}") from error
    if not candidates:
        raise SystemExit("没有满足业务约束的联合候选。")
    print(f"固定候选 {len(candidates)} 项 | 实测支持 D=1、2 | 退出频率 {args.exit_events_per_hour:g}/h"
          f" | 新鲜度偏好 {args.freshness_priority:g}")
    print(f"退出 CPU 使用 {measured_length} bit 的测量值；通信与存储按密钥长度换算后分摊到设备。")
    if args.resource_capacity or args.resource_shares:
        report_score_decisions(args, candidates)
        return
    winners = {}
    for resources in product((10, 50, 90), repeat=3):
        weights = calculate_dynamic_weights(*resources, args.max_latency, args.freshness_priority)
        ranking = rank_joint_costs(candidates, weights)
        score, policy = ranking[0]
        if len(ranking) == 1 or ranking[1][0] - score > 1e-12:
            winners.setdefault(policy, (resources, score))
    for policy, (resources, score) in sorted(winners.items()):
        print(f"CPU/通信/存储评分 {resources} → L,D,T {policy} | 综合成本 {score:.6f}")
    pairs = [(first, second) for first, second in combinations(winners, 2)
             if first[1] != second[1] and first[2] != second[2]]
    if pairs:
        first, second = pairs[0]
        print(f"仅改资源权重，D、T 同时切换：是，{first} → {second}")
    else:
        print("仅改资源权重，D、T 同时切换：这 27 组评分中未观察到")
    if args.scan_exit_rate:
        scan_joint_exit_rate(args, device, scopes, measured_length)


def parse_args():

    parser = argparse.ArgumentParser(
        description="Dynamic-HKM Resource-Aware Joint Strategy Experiment"
    )

    parser.add_argument(
        "--security",
        type=str,
        choices=["low", "medium", "high"],
        default="medium"
    )

    parser.add_argument(
        "--cpu-score",
        type=float
    )

    parser.add_argument(
        "--comm-score",
        type=float
    )

    parser.add_argument(
        "--storage-score",
        type=float
    )

    parser.add_argument(
        "--max-latency",
        type=float,
        default=50
    )

    parser.add_argument(
        "--max-key-lifetime",
        type=int,
        default=30
    )

    parser.add_argument(
        "--device-count",
        type=int,
        default=1
    )

    parser.add_argument(
        "--rounds",
        type=int,
        default=5
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=300
    )

    parser.add_argument(
        "--output",
        type=str,
        default="dynamic_hkm_ldt_results.csv"
    )

    parser.add_argument("--exit-costs", help="读取成员退出成本 CSV，比较两组资源权重。")
    parser.add_argument("--exit-events-per-hour", type=float, help="权重对比使用的固定每小时退出频率。")
    parser.add_argument("--audit-device-runs", type=Path, help="检查已有单设备在线候选，固定 T 后只改变资源权重。")
    parser.add_argument("--joint-device-costs", type=Path,
                        help="用一份单设备候选 CSV 和退出实测数据重新搜索 L,D,T。")
    parser.add_argument("--freshness-priority", type=float, help="联合实验中密钥平均年龄的未归一化权重。")
    parser.add_argument("--scan-exit-rate", action="store_true", help="计算两组评分能同时改变 D、T 的退出频率区间。")
    budgets = parser.add_mutually_exclusive_group()
    budgets.add_argument("--resource-capacity", type=float, nargs=3, metavar=("CPU", "COMM", "STORAGE"),
                         help="满分时的密钥管理预算，单位依次为 CPU ms/h、通信 B/h、存储 B。")
    budgets.add_argument("--resource-shares", type=float, nargs=3, metavar=("CPU", "COMM", "STORAGE"),
                         help="将实测剩余资源分给密钥管理的比例，三项取值均为 0 到 1。")
    parser.add_argument("--compare-scores", type=float, nargs=3, metavar=("CPU", "COMM", "STORAGE"),
                        help="在同一组成本和业务约束下再评估一组三项资源评分。")
    parser.add_argument("--mlp-model", type=Path, help="使用资源 MLP 提供 CPU 评分或三项评分。")
    parser.add_argument("--resource-state", type=Path, nargs="+", metavar="CSV",
                        help="按输入行顺序评估同一设备的一份或多份资源状态 CSV。")

    return parser.parse_args()


def validate_args(args):

    scores = [
        args.cpu_score,
        args.comm_score,
        args.storage_score,
    ]

    if any(not math.isfinite(score) or not 0 <= score <= 100 for score in scores):
        raise SystemExit("资源能力评分必须在 0 到 100 之间。")

    if not math.isfinite(args.max_latency) or args.max_latency <= 0:
        raise SystemExit("--max-latency 必须大于 0。")

    if args.max_key_lifetime <= 0:
        raise SystemExit("--max-key-lifetime 必须大于 0。")

    if args.device_count <= 0:
        raise SystemExit("--device-count 必须大于 0。")

    if args.rounds <= 0 or args.repetitions <= 0:
        raise SystemExit("--rounds 和 --repetitions 必须大于 0。")


MEASURED_LIMIT_COLUMNS = (
    "cpu_quota_cores", "cpu_quota_usage_pct", "measured_goodput_mbps", "key_store_available_bytes",
)


def budgets_from_measurements(values, shares):
    quota, usage_pct, goodput_mbps, storage_bytes = values
    if quota <= 0 or any(value < 0 for value in (usage_pct, goodput_mbps, storage_bytes)):
        raise ValueError("实测 CPU 配额必须为正，CPU 使用率、吞吐和剩余存储必须为非负数。")
    capacity = (quota * max(0.0, 1 - usage_pct / 100) * 3_600_000,
                goodput_mbps * 1_000_000 / 8 * 3600, storage_bytes)
    return {dimension[0]: value * share
            for dimension, value, share in zip(RESOURCE_LIMIT_DIMENSIONS, capacity, shares)}


def apply_mlp_scores(args):
    args.mlp_profiles = []
    if not (args.mlp_model or args.resource_state):
        return
    if not (args.mlp_model and args.resource_state
            and args.joint_device_costs and args.exit_costs and (args.resource_capacity or args.resource_shares)):
        raise SystemExit("MLP 决策需要模型、资源测量 CSV、候选成本、退出成本和一种资源预算方式。")
    if args.compare_scores:
        raise SystemExit("MLP 决策使用 --resource-state 指定需要比较的资源记录。")
    from resource_mlp import SCORES, load_model, predict_values, read_csv, read_numbers

    try:
        model = load_model(args.mlp_model)
        cpu_only = model["outputs"] == [SCORES[0]]
        if cpu_only and (args.comm_score is None or args.storage_score is None):
            raise ValueError("使用 CPU 单输出模型时，请同时指定 --comm-score 和 --storage-score。")
        columns = list(model["features"])
        if args.resource_shares:
            columns.extend(MEASURED_LIMIT_COLUMNS)
        devices = set()
        for path in args.resource_state:
            rows = read_csv(path, columns)
            for line, row in rows:
                location = f"{path} 第 {line} 行"
                descriptor = " / ".join(row[key] for key in ("device", "phase") if row.get(key))
                label = f"{location} [{descriptor}]" if descriptor else location
                if row.get("device"):
                    devices.add(row["device"])
                    if len(devices) > 1:
                        raise ValueError("一份单设备候选成本只能用于同一台设备的资源状态。")
                features = read_numbers(row, model["features"], location)
                predicted = predict_values(model, features)
                limits = None
                if args.resource_shares:
                    physical = read_numbers(row, MEASURED_LIMIT_COLUMNS, location)
                    limits = budgets_from_measurements(physical, args.resource_shares)
                if cpu_only:
                    scores = [predicted[0], args.comm_score, args.storage_score]
                    detail = (f"CPU 评分={scores[0]:.4f}（MLP） | 通信评分={scores[1]:g}（输入）"
                              f" | 存储评分={scores[2]:g}（输入）")
                else:
                    scores = predicted
                    detail = " | ".join(f"{key}={value:.4f}" for key, value in zip(SCORES, scores))
                    detail += f" | overall_score={statistics.fmean(scores):.4f}"
                if any(not math.isfinite(value) or not 0 <= value <= 100 for value in scores):
                    raise ValueError(f"{location} 的评分必须在 0 到 100 之间。")
                if not cpu_only and all(row.get(key) for key in SCORES):
                    observed = read_numbers(row, SCORES, location)
                    detail += f" | 实测标签 CPU/通信/存储 {tuple(round(value, 4) for value in observed)}"
                print(f"资源 {label} | {detail}")
                args.mlp_profiles.append((label, scores, limits))
        args.cpu_score, args.comm_score, args.storage_score = args.mlp_profiles[0][1]
    except (OSError, ValueError, OverflowError) as error:
        raise SystemExit(f"无法从资源状态生成 MLP 评分：{error}") from error


def main():

    args = parse_args()
    if args.resource_shares:
        if not args.mlp_model or args.scan_exit_rate:
            raise SystemExit("--resource-shares 需要 MLP 资源状态，并与退出频率分析分开运行。")
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in args.resource_shares):
            raise SystemExit("三项资源分配比例必须在 0 到 1 之间。")
    apply_mlp_scores(args)
    for name in ("cpu_score", "comm_score", "storage_score"):
        if getattr(args, name) is None:
            setattr(args, name, 90.0)
    validate_args(args)
    if args.resource_capacity:
        if not args.joint_device_costs or args.scan_exit_rate:
            raise SystemExit("资源预算筛选需要 --joint-device-costs，并与退出频率分析分开运行。")
        if any(not math.isfinite(value) or value <= 0 for value in args.resource_capacity):
            raise SystemExit("三个满分资源预算必须为正数。")
    if args.compare_scores:
        if not (args.resource_capacity or args.resource_shares) or any(not math.isfinite(value) or not 0 <= value <= 100
                                             for value in args.compare_scores):
            raise SystemExit("对比评分必须在 0 到 100 之间，并提供资源预算。")
    if args.scan_exit_rate and not args.joint_device_costs:
        raise SystemExit("--scan-exit-rate 需要与 --joint-device-costs 一起运行。")
    if args.audit_device_runs:
        if args.exit_costs:
            raise SystemExit("单设备审计和退出换钥对比需要分开运行。")
        audit_device_runs(args.audit_device_runs)
        return
    if args.exit_costs:
        rate = args.exit_events_per_hour
        if rate is None or not math.isfinite(rate) or rate <= 0:
            raise SystemExit("--exit-costs 需要指定正数 --exit-events-per-hour。")
        if args.joint_device_costs:
            compare_joint_device(args)
        else:
            compare_exit_weights(args)
        return
    if args.joint_device_costs:
        raise SystemExit("--joint-device-costs 需要同时提供 --exit-costs。")

    print("=" * 70)
    print("Dynamic-HKM Resource-Aware Joint Strategy Experiment")
    print("=" * 70)

    print("\n[Input Configuration]")

    print(f"Security level       : {args.security}")
    print(f"CPU resource score   : {args.cpu_score}")
    print(f"COMM resource score  : {args.comm_score}")
    print(f"STORAGE score        : {args.storage_score}")
    print(f"Maximum latency      : {args.max_latency} ms")
    print(f"Maximum key lifetime : {args.max_key_lifetime} min")
    print(f"Device count         : {args.device_count}")
    print(f"Benchmark rounds     : {args.rounds}")
    print(f"Repetitions/round    : {args.repetitions}")

    weights = calculate_dynamic_weights(
        cpu_score=args.cpu_score,
        comm_score=args.comm_score,
        storage_score=args.storage_score,
        max_latency_ms=args.max_latency,
    )

    # 先测量每种 L-D 组合。
    # 更新周期 T 不影响单次密钥生成和派生时延，
    # 因此同一 L-D 组合只需要测量一次。
    ld_combinations = list(
        product(KEY_LENGTHS, HIERARCHY_DEPTHS)
    )

    measurements: Dict[Tuple[int, int], List[Measurement]] = {
        combination: []
        for combination in ld_combinations
    }

    print("\n" + "=" * 70)
    print("[Stage 1] Benchmarking L-D combinations")
    print("=" * 70)

    for round_index in range(args.rounds):

        print(
            f"\n[Round {round_index + 1}/{args.rounds}]"
        )

        shuffled = ld_combinations.copy()
        random.shuffle(shuffled)

        for key_length, depth in shuffled:

            measurement = benchmark_candidate(
                key_length=key_length,
                depth=depth,
                repetitions=args.repetitions,
            )

            measurements[(key_length, depth)].append(
                measurement
            )

            print(
                f"AES-{key_length} | Depth {depth} | "
                f"KeyMgmt {measurement.key_management_latency_ms:.6f} ms | "
                f"AES-1KB {measurement.aes_1kb_latency_ms:.6f} ms"
            )

    # 对多轮结果取中位数，降低偶发调度波动的影响。
    aggregated: Dict[Tuple[int, int], Measurement] = {}

    for combination, records in measurements.items():

        def median_of(field: str) -> float:
            return statistics.median(
                getattr(record, field)
                for record in records
            )

        key_length, depth = combination

        key_management_latency = median_of(
            "key_management_latency_ms"
        )

        aes_1kb = median_of("aes_1kb_latency_ms")
        aes_4kb = median_of("aes_4kb_latency_ms")
        aes_16kb = median_of("aes_16kb_latency_ms")

        aggregated[combination] = Measurement(
            key_length=key_length,
            depth=depth,

            key_management_latency_ms=key_management_latency,

            aes_1kb_latency_ms=aes_1kb,
            aes_4kb_latency_ms=aes_4kb,
            aes_16kb_latency_ms=aes_16kb,

            combined_latency_ms=(
                key_management_latency + aes_1kb
            ),

            key_management_throughput=(
                1000.0 / key_management_latency
                if key_management_latency > 0
                else 0.0
            ),
        )

    # --------------------------------------------------------
    # Stage 2：构造 36 种候选策略
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("[Stage 2] Joint Strategy Evaluation")
    print("=" * 70)

    results: List[StrategyResult] = []

    for key_length, depth, update_period in product(
        KEY_LENGTHS,
        HIERARCHY_DEPTHS,
        UPDATE_PERIODS,
    ):

        measurement = aggregated[(key_length, depth)]

        result = build_strategy_result(
            measurement=measurement,
            update_period=update_period,
            device_count=args.device_count,
            security=args.security,
            max_key_lifetime=args.max_key_lifetime,
            max_latency_ms=args.max_latency,
            weights=weights,
        )

        results.append(result)

    # --------------------------------------------------------
    # Stage 3：选择综合代价最低的可行策略
    # --------------------------------------------------------

    feasible_results = [
        result for result in results
        if result.feasible
    ]

    print("\n[Evaluation Summary]")

    print(f"Candidate strategies : {len(results)}")
    print(f"Feasible strategies  : {len(feasible_results)}")

    # --------------------------------------------------------
    # Stage 4：保存全部实验数据
    # --------------------------------------------------------

    save_results(
        results,
        args.output
    )

    print(f"\n[Saved] {args.output}")

    # --------------------------------------------------------
    # Stage 5：输出最终策略
    # --------------------------------------------------------

    print_summary(
        results=results,
        weights=weights,
        security=args.security,
        max_key_lifetime=args.max_key_lifetime,
        max_latency_ms=args.max_latency,
    )

    print("\n[Important Notes]")
    print(
        "1. CPU cost/hour 仅统计密钥生成与派生，不包含持续数据加密。"
    )
    print(
        "2. Communication cost/hour 是逻辑估算，不是实际抓包数据。"
    )
    print(
        "3. Storage cost 是根密钥和设备密钥的简化估算。"
    )
    print(
        "4. 资源评分影响动态权重，不再生成 CPU/通信/存储硬预算。"
    )
    print(
        "5. AES-GCM 1KB 时延参与综合操作时延；4KB、16KB 时延单独报告。"
    )


if __name__ == "__main__":
    main()
