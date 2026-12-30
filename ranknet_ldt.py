#!/usr/bin/env python3
"""Train and evaluate the shared RankNet scoring network on measured groups."""

import argparse
import json
import math
import random
import statistics
from collections import Counter
from itertools import combinations, product
from pathlib import Path


LENGTHS = (128, 192, 256)
DEPTHS = (1, 2, 3)
PERIODS = (5, 10, 30, 60)
POLICIES = tuple(product(LENGTHS, DEPTHS, PERIODS))
SECURITY = ("low", "medium", "high")
CONTINUOUS = ("cpu_score", "comm_score", "storage_score", "request_rate",
              "request_deadline_ms", "max_operation_ms", "max_timeout_rate", "max_lifetime_min")
INPUT_DIM = len(CONTINUOUS) + len(SECURITY) + 2 * 10 + 3
LAYER_SIZES = (INPUT_DIM, 32, 16, 1)
GUARDED_LAYERS = (INPUT_DIM, 16, 8, 1)
POLICY_DIMENSIONS = ("L", "D", "T")
POLICY_LEVELS = (LENGTHS, DEPTHS, PERIODS)
FEATURE_NAMES = (CONTINUOUS + tuple(f"security:{name}" for name in SECURITY)
                 + tuple(f"{prefix}:{name}={value}" for prefix in ("current", "candidate")
                         for name, levels in zip(POLICY_DIMENSIONS, POLICY_LEVELS) for value in levels)
                 + tuple(f"changed:{name}" for name in POLICY_DIMENSIONS))
AGE_AND_UPDATE_METRICS = ("policy_switch_count", "confirmed_rotation_count",
                          "rotation_count", "observed_mean_confirmed_key_age_s")


def policy_key(value):
    key = tuple(value)
    if any(type(item) is not int for item in key) or key not in POLICIES:
        raise ValueError(f"无效的 L-D-T 策略 {value}")
    return key


def policy_vector(policy):
    length, depth, period = policy_key(policy)
    return [float(value == choice) for value, choices in
            ((length, LENGTHS), (depth, DEPTHS), (period, PERIODS)) for choice in choices]


def raw_features(context, current, candidate):
    security = [float(context["security"] == name) for name in SECURITY]
    if sum(security) != 1:
        raise ValueError("安全等级应为 low、medium 或 high")
    return ([context[name] for name in CONTINUOUS] + security
            + policy_vector(current) + policy_vector(candidate)
            + [float(a != b) for a, b in zip(current, candidate)])


def encode(model, context, current, candidate):
    raw = raw_features(context, current, candidate)
    size = len(CONTINUOUS)
    if model["version"] == 1:
        numeric = [(raw[i] - model["means"][i]) / model["scales"][i] for i in range(size)]
        return numeric + raw[size:]

    vector = []
    for i, (value, (lo, hi)) in enumerate(zip(raw, model["input_bounds"])):
        if lo == hi:
            vector.append(0.0)
        elif i < size:
            z = (min(hi, max(lo, value)) - model["means"][i]) / model["scales"][i]
            vector.append(min(4.0, max(-4.0, z)))
        else:
            vector.append(value)
    return vector


def context_ood(model, context, current):
    if model["version"] == 1:
        return None
    flags = [name for name, (lo, hi) in zip(CONTINUOUS, model["input_bounds"])
             if not lo <= context[name] <= hi]
    if context["security"] not in model["seen_security"]:
        flags.append("security")
    if list(current) not in model["seen_current"]:
        flags.append("current")
    return flags


def forward(layers, features):
    activations = [features]
    for index, layer in enumerate(layers):
        values = [weights[-1] + sum(weight * value for weight, value in zip(weights, activations[-1]))
                  for weights in layer]
        activations.append([max(0.0, value) for value in values] if index < len(layers) - 1 else values)
    return activations


def scores_for(model, context, current, candidates):
    return {policy: forward(model["layers"], encode(model, context, current, policy))[-1][0]
            for policy in sorted(map(policy_key, candidates))}


def select(scores, current):
    if not scores:
        return None
    highest = max(scores.values())
    tied = [policy for policy, score in scores.items() if score == highest]
    current = policy_key(current)
    return current if current in tied else min(tied)


def sample_candidates(weighted_order, current, limit, top_k, rng):
    chosen = [current] if current in weighted_order else []
    chosen.extend(policy for policy in weighted_order[:top_k] if policy not in chosen)
    if len(chosen) > limit:
        raise ValueError("每组测量上限须能覆盖旧加权前 k 名和可行的当前策略")
    remaining = [policy for policy in weighted_order if policy not in chosen]
    rng.shuffle(remaining)
    counts = [Counter(policy[index] for policy in chosen) for index in range(3)]
    while remaining and len(chosen) < limit:
        chosen_policy = min(remaining, key=lambda policy: sum(counts[i][value] for i, value in enumerate(policy)))
        remaining.remove(chosen_policy)
        chosen.append(chosen_policy)
        for index, value in enumerate(chosen_policy):
            counts[index][value] += 1
    return chosen


def measured_candidates(group):
    results = {}
    for candidate in group["measurements"]:
        policy = policy_key(candidate["policy"])
        runs = candidate["repetitions"]
        requests = sum(run["requests"] for run in runs)
        misses = sum(run["misses"] for run in runs)
        if policy in results or not requests or any(
            not 0 <= run["misses"] <= run["requests"]
            or min(run["run_cpu_ns"], run["switch_cpu_ns"]) < 0
            or not run["device_confirmed"] for run in runs
        ):
            raise ValueError(f"{group['group_id']} 的候选实测记录无效")
        timeout = misses / requests
        results[policy] = {
            "timeout_rate": timeout,
            "ok": timeout <= group["context"]["max_timeout_rate"],
            "cpu_ns": statistics.median(run["run_cpu_ns"] + run["switch_cpu_ns"] for run in runs),
            "nominal_mean_key_age_min": policy[2] / 2,
        }
        for name in AGE_AND_UPDATE_METRICS:
            if all(name in run for run in runs):
                results[policy][name] = statistics.median(run[name] for run in runs)
    return results


def candidate_pairs(results, tolerance_ns):
    pairs = []
    for a, b in combinations(sorted(results), 2):
        left, right = results[a], results[b]
        if left["ok"] != right["ok"]:
            pairs.append((a, b, int(left["ok"])))
        elif left["ok"] and abs(left["cpu_ns"] - right["cpu_ns"]) > tolerance_ns:
            pairs.append((a, b, int(left["cpu_ns"] < right["cpu_ns"])))
    return pairs


def read_groups(path):
    groups = {"train": [], "validation": [], "test": []}
    rounds, ids = {}, set()
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, 1):
            if not line.strip():
                continue
            group = json.loads(line)
            split, round_id, group_id = group["split"], group["round_id"], group["group_id"]
            if split not in groups or not round_id or not group_id or group_id in ids:
                raise ValueError(f"{path} 第 {index} 行有无效的分集、轮次或组名")
            if rounds.setdefault(round_id, split) != split:
                raise ValueError(f"同一实验轮次 {round_id} 跨训练、验证或测试集")
            values = [group["context"][name] for name in CONTINUOUS]
            if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
                raise ValueError(f"{group_id} 的上下文含无效数值")
            current = policy_key(group["current"])
            if list(current) != group["current"]:
                raise ValueError(f"{group_id} 的当前策略应使用 JSON 数组")
            ids.add(group_id)
            results = measured_candidates(group)
            feasible = set(map(policy_key, group["feasible"]))
            if set(results) - feasible or group["full"] and set(results) != feasible:
                raise ValueError(f"{group_id} 的实测候选与可行集合不一致")
            groups[split].append((group, results))
    return groups


def make_model(train, rng, layout=LAYER_SIZES):
    columns = [[group["context"][name] for group, _ in train] for name in CONTINUOUS]
    layers = []
    for source, target in zip(layout, layout[1:]):
        scale = math.sqrt(2 / source)
        layers.append([[rng.gauss(0, scale) for _ in range(source)] + [0.0] for _ in range(target)])
    return {"version": 1, "features": list(CONTINUOUS), "means": [statistics.mean(col) for col in columns],
            "scales": [statistics.pstdev(col) or 1.0 for col in columns], "layers": layers}


def make_guarded_model(train, rng, tolerance_ns):
    supervised = []
    samples = []
    labeled_policies = set()
    for group, results in train:
        pairs = candidate_pairs(results, tolerance_ns)
        if pairs:
            supervised.append((group, results))
            candidates = {policy for a, b, _ in pairs for policy in (a, b)}
            labeled_policies.update(candidates)
            samples.extend(raw_features(group["context"], group["current"], policy)
                           for policy in sorted(candidates))
    if not samples:
        raise ValueError("训练集没有有效候选对")
    model = make_model(supervised, rng, GUARDED_LAYERS)
    model.update(
        version=2,
        input_bounds=[(min(col), max(col)) for col in zip(*samples)],
        seen_security=sorted({group["context"]["security"] for group, _ in supervised}),
        seen_current=[list(policy) for policy in sorted(
            {tuple(group["current"]) for group, _ in supervised})],
    )
    model["training_coverage"] = {
        "groups": len(supervised),
        "rounds": len({group.get("round_id") for group, _ in supervised
                       if group.get("round_id") is not None}),
        "devices": sorted({group["device"] for group, _ in supervised if group.get("device")}),
        "phases": sorted({group["phase"] for group, _ in supervised if group.get("phase")}),
        "security": model["seen_security"],
        "current": model["seen_current"],
        "max_lifetime_min": sorted({group["context"]["max_lifetime_min"] for group, _ in supervised}),
        "zeroed_features": [name for name, (lo, hi) in zip(FEATURE_NAMES, model["input_bounds"])
                            if lo == hi],
        "candidate_values": {
            name: sorted({p[i] for p in labeled_policies}) for i, name in enumerate(POLICY_DIMENSIONS)
        },
        "unseen_candidate_values": {
            name: sorted(set(levels) - {p[i] for p in labeled_policies})
            for i, (name, levels) in enumerate(zip(POLICY_DIMENSIONS, POLICY_LEVELS))
        },
    }
    return model


def loss_term(difference, label):
    return max(difference, 0.0) - label * difference + math.log1p(math.exp(-abs(difference)))


def sigmoid(value):
    magnitude = math.exp(-abs(value))
    return 1 / (1 + magnitude) if value >= 0 else magnitude / (1 + magnitude)


def backpropagate(layers, activation, slope, gradients):
    delta = [slope]
    for index in range(len(layers) - 1, -1, -1):
        previous = activation[index]
        for gradient, node_delta in zip(gradients[index], delta):
            for source, value in enumerate(previous):
                gradient[source] += node_delta * value
            gradient[-1] += node_delta
        if index > 0:
            delta = [sum(weights[source] * node_delta for weights, node_delta in zip(layers[index], delta))
                     if value > 0 else 0.0 for source, value in enumerate(previous)]


def prepare_groups(model, split, tolerance_ns):
    prepared = []
    for group, results in split:
        pairs = candidate_pairs(results, tolerance_ns)
        if not pairs:
            continue
        features = {policy: encode(model, group["context"], group["current"], policy) for policy in results}
        prepared.append((features, pairs))
    return prepared


def group_loss(layers, prepared, step=0):
    features, pairs = prepared
    activation = {policy: forward(layers, vector) for policy, vector in features.items()}
    slopes = dict.fromkeys(features, 0.0)
    loss = 0.0
    for a, b, label in pairs:
        difference = activation[a][-1][0] - activation[b][-1][0]
        loss += loss_term(difference, label)
        if step:
            slope = (sigmoid(difference) - label) / len(pairs)
            slopes[a] += slope
            slopes[b] -= slope
    if step:
        gradients = [[[0.0] * len(weights) for weights in layer] for layer in layers]
        for policy, slope in slopes.items():
            if slope:
                backpropagate(layers, activation[policy], slope, gradients)
        for layer, gradient in zip(layers, gradients):
            for weights, gradient_row in zip(layer, gradient):
                for index, value in enumerate(gradient_row):
                    weights[index] -= step * value
    return loss / len(pairs)


def evaluate(model, groups):
    rows = []
    for group, results in groups:
        if not results:
            rows.append({"group_id": group["group_id"], "full": group["full"], "measured": 0})
            continue
        scores = scores_for(model, group["context"], group["current"], results)
        chosen = select(scores, group["current"])
        weighted = next(policy for policy in map(policy_key, group["weighted_order"]) if policy in results)
        qualifying = [policy for policy in results if results[policy]["ok"]]
        best = min(qualifying, key=lambda policy: (results[policy]["cpu_ns"], policy)) if qualifying else None
        rows.append({
            "group_id": group["group_id"], "round_id": group.get("round_id"),
            "full": group["full"], "measured": len(results),
            "valid_pairs": len(candidate_pairs(results, model["cpu_tolerance_ns"])),
            "candidates": [{"policy": policy, "score": score, **results[policy]}
                           for policy, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))],
            "ranknet": chosen, "weighted": weighted, "measured_best": best,
            "context_ood": context_ood(model, group["context"], group["current"]),
            "best_outside_weighted_top_k": best is not None and list(best) not in
            group["weighted_order"][:group["top_k"]],
            "ranknet_ok": results[chosen]["ok"], "weighted_ok": results[weighted]["ok"],
            "ranknet_cpu_regret_ns": results[chosen]["cpu_ns"] - results[best]["cpu_ns"]
            if results[chosen]["ok"] else None,
            "weighted_cpu_regret_ns": results[weighted]["cpu_ns"] - results[best]["cpu_ns"]
            if results[weighted]["ok"] else None,
        })
        rows[-1]["selected_policy_metrics"] = {
            "ranknet": results[chosen], "weighted": results[weighted],
            "measured_best": results[best] if best is not None else None,
        }
        alternatives = {}
        for name in ("weighted_no_freshness", "predicted_cpu"):
            policy = next((policy for policy in map(policy_key, group.get(name + "_order", ()))
                           if policy in results), None)
            if policy is not None:
                ok = results[policy]["ok"]
                alternatives[name] = {
                    "policy": policy, "ok": ok, "metrics": results[policy],
                    "cpu_regret_ns": results[policy]["cpu_ns"] - results[best]["cpu_ns"] if ok else None,
                }
        if alternatives:
            rows[-1]["alternate_baselines"] = alternatives
    return rows


def load_model(path):
    with Path(path).open(encoding="utf-8") as handle:
        model = json.load(handle)
    layouts = {1: LAYER_SIZES, 2: GUARDED_LAYERS}
    layout = layouts.get(model["version"])
    if (layout is None or model["features"] != list(CONTINUOUS)
        or len(model["means"]) != len(CONTINUOUS) or len(model["scales"]) != len(CONTINUOUS)
        or any(not math.isfinite(value) for value in model["means"])
        or any(not math.isfinite(value) or value <= 0 for value in model["scales"])
        or len(model["layers"]) != len(layout) - 1
        or any(len(layer) != target or any(len(row) != source + 1 or
               not all(math.isfinite(weight) for weight in row) for row in layer)
               for layer, source, target in zip(model["layers"], layout, layout[1:]))):
        raise ValueError("RankNet 模型参数无效")
    if model["version"] == 2:
        bounds = model.get("input_bounds", [])
        if (len(bounds) != INPUT_DIM or any(len(pair) != 2 or
            not all(math.isfinite(x) for x in pair) or pair[0] > pair[1] for pair in bounds)
            or not model.get("seen_security") or not model.get("seen_current")):
            raise ValueError("RankNet v2 训练覆盖信息无效")
    return model


def fit(args, groups, seed):
    if not groups["train"] or not any(group["full"] and results for group, results in groups["test"]):
        raise ValueError("需要训练轮次和至少一个有可行候选的全测测试组")
    if not args.fixed_epochs and not groups["validation"]:
        raise ValueError("按验证集选轮次需要独立验证轮次")
    rng = random.Random(seed)
    tolerance = args.cpu_tolerance_ms * 1e6
    model = make_guarded_model(groups["train"], rng, tolerance)
    model["cpu_tolerance_ns"] = tolerance
    training = prepare_groups(model, groups["train"], model["cpu_tolerance_ns"])
    validation = prepare_groups(model, groups["validation"], model["cpu_tolerance_ns"])
    if not training or (not args.fixed_epochs and not validation):
        raise ValueError("训练集须有有效候选对；按验证集选轮次时验证集也须有有效候选对")
    best_loss, best_layers, best_epoch = math.inf, None, 0
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(training)
        for group in training:
            group_loss(model["layers"], group, args.learning_rate)
        if args.fixed_epochs:
            continue
        loss = statistics.mean(group_loss(model["layers"], group) for group in validation)
        if math.isfinite(loss) and loss < best_loss:
            best_loss = loss
            best_layers = [[row[:] for row in layer] for layer in model["layers"]]
            best_epoch = epoch
    if args.fixed_epochs:
        best_epoch, best_loss = args.epochs, None
    else:
        if best_layers is None:
            raise ValueError("训练未得到有效模型，请检查数据和学习率")
        model["layers"] = best_layers
    if not all(math.isfinite(weight) for layer in model["layers"]
               for row in layer for weight in row):
        raise ValueError("训练得到非有限参数，请检查数据和学习率")
    model["evaluation"] = {
        "method": "fixed_epoch_pilot" if args.fixed_epochs else "validation_selected",
        "selected_epoch": best_epoch, "validation_loss": best_loss, "seed": seed,
        "training_coverage": model["training_coverage"],
        "validation_context_ood": [
            {"group_id": group["group_id"],
             "flags": context_ood(model, group["context"], group["current"])}
            for group, results in groups["validation"] if candidate_pairs(results, tolerance)
        ],
        "groups_with_pairs": {"train": len(training), "validation": len(validation)},
        "test": evaluate(model, groups["test"]),
    }
    return model


def seed_summary(evaluations):
    by_seed = []
    for evaluation in evaluations:
        comparable = [row for row in evaluation["test"] if row["measured"]]
        achieved = [row for row in comparable if row["ranknet_ok"]]
        regrets = [row["ranknet_cpu_regret_ns"] / 1e6 for row in achieved]
        by_seed.append({
            "seed": evaluation["seed"], "selected_epoch": evaluation["selected_epoch"],
            "eligible_test_groups": len(comparable),
            "business_ok_fraction": len(achieved) / len(comparable),
            "cpu_regret_ms_mean_if_ok": statistics.fmean(regrets) if regrets else None,
        })

    def spread(name):
        values = [row[name] for row in by_seed if row[name] is not None]
        return {"seeds_used": len(values), "mean": statistics.fmean(values) if values else None,
                "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
                "range": [min(values), max(values)] if values else None}

    return {"kind": "training_seed_variation", "by_seed": by_seed,
            "business_ok_fraction": spread("business_ok_fraction"),
            "cpu_regret_ms_mean_if_ok": spread("cpu_regret_ms_mean_if_ok")}


def train(args):
    groups = read_groups(args.data)
    if args.seeds:
        evaluations = [fit(args, groups, seed)["evaluation"] for seed in args.seeds]
        result = seed_summary(evaluations)
        result["training_coverage"] = evaluations[0]["training_coverage"]
    else:
        model = fit(args, groups, args.seed)
        if not args.report_only:
            with args.model.open("x", encoding="utf-8") as handle:
                json.dump(model, handle, indent=2, ensure_ascii=False, allow_nan=False)
        result = model["evaluation"]
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--model", type=Path, help="新模型路径，已有文件不会覆盖")
    output.add_argument("--report-only", action="store_true", help="只打印结果，不保存模型")
    parser.add_argument("--fixed-epochs", action="store_true",
                        help="联调模式，固定轮数，不用验证数据选轮次")
    parser.add_argument("--cpu-tolerance-ms", type=float, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, default=42)
    seeds.add_argument("--seeds", nargs="+", type=int, help="同一分集上的多初始种子只读评估")
    args = parser.parse_args()
    if args.seeds and (not args.report_only or len(set(args.seeds)) < 3
                       or len(set(args.seeds)) != len(args.seeds)):
        parser.error("--seeds 须与 --report-only 一起使用，并提供至少三个不同的种子")
    if args.epochs < 1 or not math.isfinite(args.cpu_tolerance_ms) or args.cpu_tolerance_ms < 0 or (
        not math.isfinite(args.learning_rate) or args.learning_rate <= 0
    ):
        parser.error("训练轮数和学习率须为正，CPU 容差须为非负")
    try:
        train(args)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
