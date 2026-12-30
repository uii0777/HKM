#!/usr/bin/env python3
"""Train and apply a multi-output MLP for resource capability scoring."""

import argparse
import csv
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path


FEATURES = (
    "cpu_quota_cores", "cpu_quota_usage_pct", "available_bw_mbps", "rtt_ms",
    "jitter_ms", "loss_pct", "available_storage_bytes",
)
COLLECTED_FEATURES = (
    "cpu_quota_cores", "cpu_quota_usage_pct", "configured_bandwidth_mbps", "tx_rate_mbps",
    "rx_rate_mbps", "rtt_ms", "jitter_ms", "loss_pct", "key_store_budget_bytes", "key_store_used_bytes",
)
SCORES = ("cpu_score", "comm_score", "storage_score")
CPU_FEATURES = ("cpu_quota_cores", "background_quota_pct")
CPU_THROUGHPUT = "key_derivation_throughput"


def read_csv(path, columns):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        if len(header) != len(set(header)):
            raise ValueError(f"{path} 包含重复列名")
        missing = sorted(set(columns) - set(header))
        if missing:
            raise ValueError(f"{path} 缺少列 {', '.join(missing)}")
        rows = [(reader.line_num, row) for row in reader]
    if not rows:
        raise ValueError(f"{path} 没有数据行")
    return rows


def read_numbers(row, columns, location):
    values = []
    for column in columns:
        try:
            value = float(row[column])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{location} 的 {column} 必须是数字") from error
        if not math.isfinite(value):
            raise ValueError(f"{location} 的 {column} 必须是有限数值")
        values.append(value)
    return values


def forward(parameters, features):
    hidden_weights, output_weights = parameters
    biased_features = [*features, 1.0]
    hidden = [math.tanh(sum(weight * value for weight, value in zip(row, biased_features)))
              for row in hidden_weights]
    biased_hidden = [*hidden, 1.0]
    output = []
    for row in output_weights:
        logit = sum(weight * value for weight, value in zip(row, biased_hidden))
        output.append(1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit)))))
    return hidden, output


def train_mlp(samples, width, epochs, learning_rate, seed):
    rng = random.Random(seed)
    inputs = len(samples[0][0])
    parameters = []
    for fan_in, fan_out in ((inputs, width), (width, len(samples[0][1]))):
        bound = math.sqrt(6 / (fan_in + fan_out))
        parameters.append([[rng.uniform(-bound, bound) for _ in range(fan_in)] + [0.0]
                           for _ in range(fan_out)])
    batch_size = 32
    order = list(range(len(samples)))
    for _ in range(epochs):
        rng.shuffle(order)
        for offset in range(0, len(order), batch_size):
            batch = order[offset:offset + batch_size]
            gradients = [[[0.0] * len(row) for row in layer] for layer in parameters]
            for index in batch:
                features, targets = samples[index]
                hidden, output = forward(parameters, features)
                errors = [predicted - target for predicted, target in zip(output, targets)]
                # Sigmoid outputs and cross-entropy support fractional labels in [0, 1].
                for gradient, error in zip(gradients[1], errors):
                    for j, value in enumerate([*hidden, 1.0]):
                        gradient[j] += error * value
                for i, activation in enumerate(hidden):
                    error = sum(row[i] * delta for row, delta in zip(parameters[1], errors))
                    error *= 1.0 - activation ** 2
                    for j, value in enumerate([*features, 1.0]):
                        gradients[0][i][j] += error * value
            step = learning_rate / len(batch)
            for layer, layer_gradients in zip(parameters, gradients):
                for weights, gradient in zip(layer, layer_gradients):
                    for j, change in enumerate(gradient):
                        weights[j] -= step * change
    return parameters


def predict_values(model, features):
    means, scales = model["means"], model["scales"]
    scaled = [(value - mean) / scale for value, mean, scale in zip(features, means, scales)]
    values = [100 * value for value in forward(model["parameters"], scaled)[1]]
    # Compatibility for older models exported with a communication ratio target.
    reference = model.get("comm_ratio_reference_mbps")
    if reference is not None:
        bandwidth = float(features[model["features"].index("configured_bandwidth_mbps")])
        if not math.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError("配置带宽必须为有限正数")
        index = model["outputs"].index("comm_score")
        values[index] = min(100.0, values[index] * bandwidth / reference)
    return values


def fit_model(fitted, feature_names, score_names, args):
    columns = zip(*(features for features, _ in fitted))
    moments = [(statistics.fmean(column), statistics.pstdev(column) or 1.0) for column in columns]
    means, scales = map(list, zip(*moments))
    samples = [([(value - mean) / scale for value, mean, scale in zip(features, means, scales)],
                [value / 100 for value in labels]) for features, labels in fitted]
    parameters = train_mlp(samples, args.hidden_units, args.epochs, args.learning_rate, args.seed)
    return {"version": 1, "features": feature_names, "outputs": score_names, "means": means,
            "scales": scales, "parameters": parameters}


def score_metrics(model, fitted, held_out):
    baseline = [statistics.median(column) for column in zip(*(labels for _, labels in fitted))]
    errors, baseline_errors = [], []
    for features, labels in held_out:
        errors.append([abs(actual - predicted) for actual, predicted in zip(labels, predict_values(model, features))])
        baseline_errors.append([abs(actual - center) for actual, center in zip(labels, baseline)])
    metrics = {}
    for name, error, reference in zip(model["outputs"], zip(*errors), zip(*baseline_errors)):
        metrics[name] = dict(
            mae=statistics.fmean(error),
            median_baseline_mae=statistics.fmean(reference),
        )
    return metrics


def normalize_cpu_samples(samples, reference):
    return [(features, [100 * min(1.0, target[0] / reference)]) for features, target in samples]


def fit_cpu_model(samples, args):
    reference = args.throughput_reference or max(target[0] for _, target in samples)
    fitted = normalize_cpu_samples(samples, reference)
    model = fit_model(fitted, list(CPU_FEATURES), [SCORES[0]], args)
    return model, fitted, reference


def train_cpu(by_group, group_column, args):
    folds = []
    for group, held_out in by_group.items():
        training = [sample for name, rows in by_group.items() if name != group for sample in rows]
        model, fitted, reference = fit_cpu_model(training, args)
        metrics = score_metrics(model, fitted, normalize_cpu_samples(held_out, reference))[SCORES[0]]
        baseline = statistics.median(target[0] for _, target in training)
        throughput_errors = []
        for features, target in held_out:
            predicted = predict_values(model, features)[0] / 100 * reference
            throughput_errors.append(abs(target[0] - predicted))
        folds.append({
            "held_out_group": group,
            "test_rows": len(held_out),
            "throughput_reference_ops_per_s": reference,
            **metrics,
            "throughput_mae_ops_per_s": statistics.fmean(throughput_errors),
            "median_baseline_throughput_mae_ops_per_s": statistics.fmean(
                abs(target[0] - baseline) for _, target in held_out),
        })
    all_samples = [sample for rows in by_group.values() for sample in rows]
    model, _, reference = fit_cpu_model(all_samples, args)
    metric_names = ("mae", "median_baseline_mae", "throughput_mae_ops_per_s",
                    "median_baseline_throughput_mae_ops_per_s")
    evaluation = {"method": "leave_one_group_out", "group_column": group_column,
                  "evaluated_rows": len(all_samples), "final_training_rows": len(all_samples),
                  "metrics": {SCORES[0]: {name: sum(fold[name] * fold["test_rows"] for fold in folds)
                                         / len(all_samples) for name in metric_names}},
                  "folds": folds, "target": CPU_THROUGHPUT, "key_hierarchy_depth": args.depth,
                  "throughput_reference_ops_per_s": reference}
    return model, evaluation


def train(args):
    cpu_only = args.command == "train-cpu"
    labels_names = [CPU_THROUGHPUT] if cpu_only else args.labels
    score_names = [SCORES[0]] if cpu_only else list(SCORES)
    if args.csv.resolve() == args.model.resolve():
        raise ValueError("模型输出路径需要和训练数据路径不同")
    required = [*labels_names, "key_hierarchy_depth"] if cpu_only else labels_names
    rows = read_csv(args.csv, required)
    header = rows[0][1]
    features_names = list(CPU_FEATURES) if cpu_only else args.features
    if features_names is None:
        collected = set(COLLECTED_FEATURES) <= header.keys()
        features_names = list(COLLECTED_FEATURES if collected else FEATURES)
        if collected:
            # A varied reference is part of the input because it changes the score target.
            for name in ("cpu_reference_ops", "comm_reference_mbps"):
                if name in header and len({float(row[name]) for _, row in rows}) > 1:
                    features_names.append(name)
    if len(set(features_names)) != len(features_names) or set(features_names) & set(labels_names):
        raise ValueError("特征列不能重复，也不能包含标签列")
    if len(set(labels_names)) != len(score_names):
        raise ValueError("CPU、通信、存储必须使用三个独立标签列")
    missing = sorted(set(features_names) - header.keys())
    if missing:
        raise ValueError(f"{args.csv} 缺少列 {', '.join(missing)}")
    columns = [*features_names, *required]
    group_column = args.group_column or ("run_id" if "run_id" in rows[0][1] else None)
    if group_column and (group_column not in rows[0][1] or group_column in columns):
        raise ValueError("分组列必须存在且独立于特征和标签")
    by_group = {}
    for line, row in rows:
        location = f"{args.csv} 第 {line} 行"
        if cpu_only and read_numbers(row, ["key_hierarchy_depth"], location)[0] != args.depth:
            continue
        features = read_numbers(row, features_names, location)
        labels = read_numbers(row, labels_names, location)
        if cpu_only:
            if labels[0] <= 0:
                raise ValueError(f"{location} 的派生吞吐量必须为正数")
        elif any(not 0 <= value <= 100 for value in labels):
            raise ValueError(f"{location} 的能力评分标签必须在 0 到 100 之间")
        group = row[group_column] if group_column else line
        if group_column and not (group or "").strip():
            raise ValueError(f"{location} 的分组标识不能为空")
        by_group.setdefault(group, []).append((features, labels))
    groups = list(by_group)
    if len(groups) < 2:
        if cpu_only:
            raise ValueError(f"层级 {args.depth} 只有 {len(groups)} 个分组，至少需要两组才能留出评估")
        raise ValueError("留出评估至少需要两组独立记录，或两条无分组记录")
    if cpu_only:
        model, evaluation = train_cpu(by_group, group_column, args)
    else:
        random.Random(args.seed).shuffle(groups)
        holdout_count = min(len(groups) - 1, max(1, round(len(groups) * 0.2)))
        held_out = [sample for group in groups[:holdout_count] for sample in by_group[group]]
        fitted = [sample for group in groups[holdout_count:] for sample in by_group[group]]
        model = fit_model(fitted, features_names, score_names, args)
        evaluation = {"group_column": group_column, "training_rows": len(fitted),
                      "holdout_rows": len(held_out), "metrics": score_metrics(model, fitted, held_out)}
    model["evaluation"] = evaluation
    args.model.write_text(json.dumps(model, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(evaluation, ensure_ascii=False, indent=2))


def load_model(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        model = json.load(handle)
    try:
        features = model["features"]
        means, scales = model["means"], model["scales"]
        hidden, output = model["parameters"]
        outputs = model.setdefault("outputs", list(SCORES))
        if (model["version"] != 1 or not features or not hidden
                or outputs not in (list(SCORES), [SCORES[0]]) or len(output) != len(outputs)
                or not len(features) == len(means) == len(scales) or any(scale <= 0 for scale in scales)
                or any(len(weights) != len(features) + 1 for weights in hidden)
                or any(len(weights) != len(hidden) + 1 for weights in output)
                or any(not math.isfinite(value)
                       for row in (means, scales, *hidden, *output) for value in row)):
            raise ValueError("模型维度或参数无效")
    except (KeyError, TypeError) as error:
        raise ValueError("模型文件结构无效") from error
    return model


def predict_csv(model, path):
    results = []
    for line, row in read_csv(path, model["features"]):
        features = read_numbers(row, model["features"], f"{path} 第 {line} 行")
        values = predict_values(model, features)
        scores = {"row": line, **dict(zip(model["outputs"], values))}
        if model["outputs"] == list(SCORES):
            scores["overall_score"] = statistics.fmean(values)
        results.append(scores)
    return results


def cpu_quota_cores(host):
    for names in (("cfs_quota_us", "cfs_period_us"), ("max",)):
        try:
            quota, period = map(int, " ".join(host.cgroupGet(name, "cpu") for name in names).split())
            if quota > 0 and period > 0:
                return quota / period
        except (AttributeError, OSError, TypeError, ValueError):
            continue
    raise ValueError(f"无法读取 {host.name} 的实际 CPU 配额")


@contextmanager
def cpu_background(host, stress_code, requested_cores):
    workers = []
    try:
        if requested_cores > 0:
            count = math.ceil(requested_cores)
            for _ in range(count):
                workers.append(host.popen([sys.executable, "-B", "-c", stress_code, str(requested_cores / count)],
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            time.sleep(0.5)
        yield workers
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
        for worker in workers:
            try:
                worker.wait(timeout=3)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()


def background_usage(v4, host, workers, quota, seconds):
    for worker in workers:
        if worker.poll() is not None:
            raise ValueError(f"{host.name} 的背景负载进程提前退出")
    started = time.perf_counter()
    first = v4.read_cpu_ns(host)
    time.sleep(seconds)
    last = v4.read_cpu_ns(host)
    elapsed = time.perf_counter() - started
    if first is None or last is None or last < first or elapsed <= 0:
        raise ValueError(f"无法测量 {host.name} 的 CPU 使用量")
    return 100 * (last - first) / (elapsed * 1e9 * quota)


def benchmark_cpu(host, depth, iterations):
    probe = (
        "import sys; from dynamic_hkm_ldt_experiment import measure_key_management; "
        "print(measure_key_management(192, int(sys.argv[1]), int(sys.argv[2])))"
    )
    process = host.popen([sys.executable, "-B", "-c", probe, str(depth), str(iterations)],
                         cwd=str(Path(__file__).resolve().parent), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        stdout, stderr = process.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        raise ValueError(f"{host.name} 的 CPU 基准测试超时")
    if process.returncode:
        raise ValueError(f"{host.name} 的 CPU 基准测试失败：{stderr.decode(errors='replace').strip()}")
    average_ms = float(stdout)
    if not math.isfinite(average_ms) or average_ms <= 0:
        raise ValueError(f"{host.name} 返回无效的派生耗时")
    return 1000 / average_ms


def collect_cpu(args):
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        raise ValueError("请在 Ubuntu 使用 sudo python3 运行 Mininet 采集")
    import iot_dynamic_key_benchmark_v4 as v4

    names = ("run_id", "phase", "device", *CPU_FEATURES, "key_hierarchy_depth", "key_length_bits",
             "target_background_quota_pct", CPU_THROUGHPUT)
    with args.csv.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        net = v4.Mininet(topo=v4.IoTTopo(), host=v4.CPULimitedHost, link=v4.TCLink, switch=v4.OVSBridge,
                         controller=None, autoSetMacs=True, autoStaticArp=True, build=False)
        try:
            net.build()
            net.start()
            hosts = {device: net.get(device) for device in v4.DEVICES}
            quotas = {device: cpu_quota_cores(host) for device, host in hosts.items()}
            for repeat in range(1, args.repeats + 1):
                for phase, target in v4.PHASES:
                    for device, host in hosts.items():
                        quota = quotas[device]
                        with cpu_background(host, v4.STRESS_CODE, quota * target) as workers:
                            usage = background_usage(v4, host, workers, quota, args.sample_seconds)
                            throughput = benchmark_cpu(host, args.depth, args.iterations)
                        writer.writerow({
                            "run_id": repeat, "phase": phase, "device": device, "cpu_quota_cores": quota,
                            "background_quota_pct": usage, "key_hierarchy_depth": args.depth,
                            "key_length_bits": 192, "target_background_quota_pct": target * 100,
                            CPU_THROUGHPUT: throughput,
                        })
                        handle.flush()
                    print(f"第 {repeat} 轮 {phase} 已采集 {len(hosts)} 台设备", flush=True)
        finally:
            net.stop()
    print(f"固定层级 CPU 样本已保存 {args.csv}")


def add_training_options(parser):
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--group-column", help="同批次记录的分组列")
    parser.add_argument("--hidden-units", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    fit = modes.add_parser("train", help="从带标签的资源测量 CSV 训练 MLP")
    add_training_options(fit)
    fit.add_argument("--features", nargs="+", help="指定特征列，默认按采集表的列名识别")
    fit.add_argument("--labels", nargs=3, default=list(SCORES), metavar=("CPU", "COMM", "STORAGE"))
    fit_cpu = modes.add_parser("train-cpu", help="用固定派生层级的实测吞吐量训练 CPU 评分")
    add_training_options(fit_cpu)
    fit_cpu.set_defaults(group_column="device")
    fit_cpu.add_argument("--depth", type=int, choices=(1, 2, 3), default=2)
    fit_cpu.add_argument("--throughput-reference", type=float, help="对应满分的派生吞吐量，默认用训练集最大值")
    collection = modes.add_parser("collect-cpu", help="在 Mininet 中补采固定密钥长度和派生层级的 CPU 数据")
    collection.add_argument("--csv", required=True, type=Path, help="输出新的采集 CSV")
    collection.add_argument("--depth", type=int, choices=(1, 2, 3), default=2)
    collection.add_argument("--repeats", type=int, default=3)
    collection.add_argument("--iterations", type=int, default=300)
    collection.add_argument("--sample-seconds", type=float, default=2)
    prediction = modes.add_parser("predict", help="从资源测量 CSV 预测能力评分")
    prediction.add_argument("--csv", required=True, type=Path)
    prediction.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.command in ("train", "train-cpu"):
            if (args.hidden_units < 1 or args.epochs < 1
                    or not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
                raise ValueError("隐藏层宽度、训练轮数和学习率必须为正数")
            if args.command == "train-cpu" and args.throughput_reference is not None and (
                    not math.isfinite(args.throughput_reference) or args.throughput_reference <= 0):
                raise ValueError("满分吞吐量必须为正数")
            train(args)
        elif args.command == "collect-cpu":
            if (args.repeats < 1 or args.iterations < 1 or not math.isfinite(args.sample_seconds)
                    or args.sample_seconds <= 0):
                raise ValueError("轮数、操作次数和采样秒数必须为正数")
            collect_cpu(args)
        else:
            print(json.dumps(predict_csv(load_model(args.model), args.csv), ensure_ascii=False, indent=2,
                             allow_nan=False))
    except (OSError, ValueError, OverflowError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
