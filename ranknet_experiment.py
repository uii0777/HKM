#!/usr/bin/env python3
"""Measure same-context candidates and replay RankNet decisions in Mininet."""

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import collect_resource_mlp_data as collector
import dynamic_hkm_ldt_experiment as costs
import ranknet_ldt as ranknet
import resource_mlp


HERE = Path(__file__).resolve().parent
ZERO_STATE = {"version": 0, "ldt": None, "key": None}
DEFAULTS = {
    "cpu_fraction": 0.0, "bandwidth_fraction": 1.0, "storage_fraction": 0.1,
    "seconds_per_minute": 60.0, "key_age_seconds": 1.0, "startup_lead_seconds": 0.5,
    "top_k": 2, "measurement_limit": 6, "repetitions": 3, "state_attempts": 3,
    "score_tolerance": 8.0, "exit_events_per_hour": 1.2, "freshness_priority": 0.6,
    "sample_seconds": 2.0, "probe_seconds": 1.5, "iterations": 300, "depth": 2,
}


def number(settings, key, lower, upper=math.inf, integer=False):
    value = settings[key]
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
        or not lower <= value <= upper or integer and not isinstance(value, int)):
        raise ValueError(f"{settings.get('group_id', '配置')} 的 {key} 无效")
    return value


def read_config(path, mode, matrix='example', device_references=None):
    with path.open(encoding="utf-8") as handle:
        configuration = json.load(handle)
    settings_list, rounds, ids = [], {}, set()
    if mode == "replay":
        if matrix != "example":
            raise ValueError("扩展矩阵只用于 measure")
        entries = configuration.get("replay_scenarios", configuration["scenarios"])
    else:
        name = "expanded_scenarios" if matrix == "expanded" else "scenarios"
        if name not in configuration:
            raise ValueError(f"配置缺少 {name}")
        entries = configuration[name]
    for entry in entries:
        settings = {**DEFAULTS, **configuration["defaults"], **entry}
        settings.update((device_references or {}).get(settings["device"], {}))
        group_id, round_id = settings["group_id"], settings["round_id"]
        if (not isinstance(group_id, str) or not group_id.strip() or group_id in ids
            or not isinstance(round_id, str) or not round_id.strip()):
            raise ValueError("实验轮次和组名须为非空字符串，组名须唯一")
        ids.add(group_id)
        if mode == "measure":
            split = settings["split"]
            if split not in ("train", "validation", "test") or rounds.setdefault(round_id, split) != split:
                raise ValueError(f"{round_id} 的训练、验证或测试分集无效")
        settings.setdefault("full", False)
        if not isinstance(settings["full"], bool) or settings["full"] and settings.get("split") != "test":
            raise ValueError(f"{group_id} 的全候选测量只用于测试组")
        current = ranknet.policy_key(settings["current"])
        if settings["security"] not in ranknet.SECURITY:
            raise ValueError(f"{group_id} 的安全等级无效")
        for name in ("cpu_fraction", "storage_fraction", "max_timeout_rate"):
            number(settings, name, 0, 1)
        number(settings, "bandwidth_fraction", 1e-6, 1)
        for name in ("seconds_per_minute", "window_seconds", "startup_lead_seconds",
                     "request_rate", "request_deadline_ms", "max_operation_ms", "max_lifetime_min",
                     "cpu_reference_ops", "comm_reference_mbps", "sample_seconds", "probe_seconds",
                     "freshness_priority"):
            number(settings, name, 1e-6)
        for name in ("key_store_budget_bytes", "repetitions", "state_attempts", "iterations"):
            number(settings, name, 1, integer=True)
        number(settings, "depth", 1, 3, integer=True)
        number(settings, "score_tolerance", 0, 100)
        number(settings, "exit_events_per_hour", 0)
        number(settings, "top_k", 0, len(ranknet.POLICIES), integer=True)
        number(settings, "measurement_limit", 1, len(ranknet.POLICIES), integer=True)
        age = number(settings, "key_age_seconds", settings["startup_lead_seconds"])
        if age >= current[2] * settings["seconds_per_minute"]:
            raise ValueError(f"{group_id} 的初始密钥年龄必须小于初始策略的换钥周期")
        if settings["window_seconds"] * settings["request_rate"] < 1:
            raise ValueError(f"{group_id} 的观测窗口须覆盖至少一个业务请求")
        budget_fields = {"resource_capacity", "resource_shares"} & settings.keys()
        if len(budget_fields) != 1:
            raise ValueError("每个场景需要选择一种预算配置 resource_capacity 或 resource_shares")
        budget_field = next(iter(budget_fields))
        values = settings[budget_field]
        ceiling = 1 if budget_field == "resource_shares" else math.inf
        if len(values) != 3 or any(not isinstance(value, (int, float)) or not math.isfinite(value)
                                    or not 0 <= value <= ceiling for value in values):
            raise ValueError(f"{group_id} 的资源预算配置无效")
        for name in ("device_costs", "exit_costs"):
            settings[name] = (path.parent / settings[name]).resolve()
        settings_list.append(SimpleNamespace(**settings, max_latency=settings["max_operation_ms"],
                                             max_key_lifetime=settings["max_lifetime_min"]))
    if not settings_list:
        raise ValueError("配置至少需要一个实验场景")
    return settings_list


def state_snapshot(settings, row, mlp):
    features = resource_mlp.read_numbers(row, mlp["features"], settings.group_id)
    scores = resource_mlp.predict_values(mlp, features)
    return {"cpu_score": scores[0], "comm_score": scores[1], "storage_score": scores[2],
            "request_rate": settings.request_rate, "request_deadline_ms": settings.request_deadline_ms,
            "max_operation_ms": settings.max_operation_ms, "max_timeout_rate": settings.max_timeout_rate,
            "max_lifetime_min": settings.max_lifetime_min, "security": settings.security}


def eligibility(settings, row, context, measurements):
    device, scopes, key_length = measurements
    candidates = dict(costs.joint_device_candidates(device, scopes, key_length, settings))
    scores = tuple(context[name] for name in ("cpu_score", "comm_score", "storage_score"))
    limits = None
    if hasattr(settings, "resource_shares"):
        physical = resource_mlp.read_numbers(row, costs.MEASURED_LIMIT_COLUMNS, settings.group_id)
        limits = costs.budgets_from_measurements(physical, settings.resource_shares)
    limits, feasible, rejected, weights = costs.decide_from_scores(candidates, scores, settings, limits)
    reasons = []
    for policy in ranknet.POLICIES:
        length, depth, period = policy
        if policy in feasible:
            continue
        if policy in rejected:
            reasons.append({"policy": policy, "kind": "resource_budget", "reasons": rejected[policy]})
            continue
        valid, explanation = costs.check_hard_constraints(
            length, depth, period, 0.0, settings.security, settings.max_lifetime_min, settings.max_operation_ms)
        if not valid:
            reasons.append({"policy": policy, "kind": "security_or_lifetime", "reasons": [explanation]})
            continue
        missing = []
        if (length, depth) not in device:
            missing.append("缺少 L-D 设备基准成本")
        if depth not in scopes:
            missing.append("缺少该派生层级的重密钥成本")
        if missing:
            reasons.append({"policy": policy, "kind": "missing_cost", "reasons": missing})
            continue
        _, explanation = costs.check_hard_constraints(
            length, depth, period, device[length, depth][1], settings.security,
            settings.max_lifetime_min, settings.max_operation_ms)
        reasons.append({"policy": policy, "kind": "operation_latency", "reasons": [explanation]})
    ordered = [policy for _, policy in costs.rank_joint_costs(feasible, weights)]
    return limits, feasible, reasons, ordered


def publish_state(process, state, valid_until):
    message = json.dumps({**state, "valid_until": valid_until}).encode("ascii") + b"\n"
    process.stdin.write(message)
    process.stdin.flush()


def prepare_policy(peer, endpoint, current):
    state = collector.apply_at_kms(peer, {**endpoint, "previous": ZERO_STATE, "selected": list(current)})
    return state, time.monotonic()


def install(peer, endpoint, state, selected, rotate=False):
    dispatched = time.monotonic()
    result = collector.apply_at_kms(peer, {**endpoint, "previous": state, "selected": list(selected),
                                         "rotate": rotate, "trace": True})
    confirmed = time.monotonic()
    trace = result["metrics"]
    trace["elapsed_ns"] = round((confirmed - dispatched) * 1e9)
    trace["cpu_ns"] = trace["kms_cpu_ns"] + trace["device_processing_ns"]
    trace["version_before"] = state["version"]
    trace["version_after"] = result["state"]["version"]
    return result["state"], confirmed, trace


def wait_until(target):
    time.sleep(max(0.0, target - time.monotonic()))


def mean_confirmed_key_age(initial_age, duration, confirmed_offsets):
    age, previous, integral = initial_age, 0.0, 0.0
    for offset in [*sorted(t for t in confirmed_offsets if 0 <= t < duration), duration]:
        elapsed = offset - previous
        integral += elapsed * (age + elapsed / 2)
        age, previous = 0.0, offset
    return integral / duration


def observe(settings, peer, endpoint, state, confirmed_at, selected, start, current_feasible):
    current = ranknet.policy_key(state["ldt"])
    initial_version = state["version"]
    initial_age = start - confirmed_at
    current_deadline = confirmed_at + current[2] * settings.seconds_per_minute
    command = [sys.executable, "-B", str(HERE / "ranknet_workload.py"), endpoint["ip"],
               str(endpoint["business_port"]), str(start), str(settings.window_seconds),
               str(settings.request_rate), str(settings.request_deadline_ms / 1000)]
    process = peer.popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    end = start + settings.window_seconds
    switch, rotations = None, []
    interval = selected[2] * settings.seconds_per_minute
    try:
        publish_state(process, state, current_deadline if current_feasible else 0)
        wait_until(start)
        if selected != current:
            state, confirmed_at, switch = install(peer, endpoint, state, selected)
            switch["confirmed_offset_seconds"] = confirmed_at - start
            switch["confirmed_inside_window"] = confirmed_at <= end
            if not switch["confirmed_inside_window"]:
                raise ValueError("设备未在观测窗口内确认策略切换，请增大窗口或检查链路")
            publish_state(process, state, confirmed_at + interval)
        due = max(start, confirmed_at + interval)
        while due < end and time.monotonic() < end:
            wait_until(due)
            if time.monotonic() >= end:
                break
            state, confirmed_at, trace = install(peer, endpoint, state, selected, rotate=True)
            if confirmed_at <= end:
                publish_state(process, state, confirmed_at + interval)
            trace["confirmed_offset_seconds"] = confirmed_at - start
            trace["confirmed_inside_window"] = confirmed_at <= end
            rotations.append(trace)
            due = confirmed_at + interval
        remaining = max(0.0, end + settings.request_deadline_ms / 1000 - time.monotonic())
        stdout, stderr = process.communicate(timeout=remaining + 10)
        if process.returncode:
            raise ValueError(f"业务请求进程失败: {stderr.decode(errors='replace').strip()}")
        traffic = json.loads(stdout)
    finally:
        process.stdin.close()
        collector.stop(process)
    wait_until(end)
    collector.apply_at_kms(peer, {**endpoint, "previous": state, "selected": None})
    completed = [trace["confirmed_offset_seconds"] for trace in rotations
                 if trace["confirmed_inside_window"]]
    resets = ([switch["confirmed_offset_seconds"]] if switch else []) + completed
    stats = {
        **traffic,
        "policy_switch_count": int(switch is not None),
        "confirmed_rotation_count": len(completed),
        "nominal_mean_key_age_min": selected[2] / 2,
        "observed_mean_confirmed_key_age_s": mean_confirmed_key_age(
            initial_age, settings.window_seconds, resets), "timeout_rate": traffic["misses"] / traffic["requests"],
        "run_cpu_ns": sum(trace["cpu_ns"] for trace in rotations), "switch_cpu_ns": switch["cpu_ns"] if switch else 0,
        "switch": switch, "rotations": rotations, "rotation_count": len(rotations),
        "operation_protocol_bytes": sum(trace["protocol_bytes"] for trace in rotations)
        + (switch["protocol_bytes"] if switch else 0),
        "device_key_bytes": len(bytes.fromhex(state["key"])), "key_age_seconds_at_start": initial_age,
        "device_confirmed": True, "version_before": initial_version, "version_after": state["version"],
        "applied": state["ldt"], "window_seconds": settings.window_seconds,
    }
    return state, confirmed_at, stats


@contextmanager
def pressure(settings, v4, host, quota, nominal):
    interface = host.defaultIntf()
    bandwidth = nominal * settings.bandwidth_fraction
    link = collector.limited_link(host, interface, nominal, bandwidth) if bandwidth != nominal else nullcontext()
    with link, resource_mlp.cpu_background(host, v4.STRESS_CODE, quota * settings.cpu_fraction):
        yield interface.name, bandwidth


def sample(settings, v4, host, peer, ports, quota, phase, nominal, store, attempt):
    interface, bandwidth = phase
    row = collector.collect_sample(settings, v4, host, peer, ports, quota, interface, bandwidth, nominal,
                                   store, attempt, settings.phase, 0, 0, settings.storage_fraction)
    row["cpu_target_quota_pct"] = settings.cpu_fraction * 100
    return row


def within_tolerance(settings, reference, observed):
    return all(abs(reference[name] - observed[name]) <= settings.score_tolerance
               for name in ("cpu_score", "comm_score", "storage_score"))


def make_group(settings, current, row, context, limits, feasible, rejected, weighted):
    no_freshness = costs.calculate_dynamic_weights(
        context["cpu_score"], context["comm_score"], context["storage_score"],
        settings.max_latency, freshness_priority=0.0)
    return {
        "weighted_no_freshness_order": sorted(
            feasible, key=lambda p: (sum(w * feasible[p][key] for key, w in no_freshness.items()), p)),
        "predicted_cpu_order": sorted(feasible, key=lambda p: (feasible[p]["cpu"], p)),
        "group_id": settings.group_id, "round_id": settings.round_id, "device": settings.device,
        "phase": settings.phase, "resource": row, "context": context, "current": current,
        "budgets": limits, "feasible": sorted(feasible), "rejected": rejected, "weighted_order": weighted,
        "seconds_per_minute": settings.seconds_per_minute, "window_seconds": settings.window_seconds,
    }


def measure_group(settings, v4, host, peer, ports, quota, nominal, directory, mlp, measurements, rng):
    current = ranknet.policy_key(settings.current)
    store = directory / "key_store.bin"
    with pressure(settings, v4, host, quota, nominal) as phase:
        row = sample(settings, v4, host, peer, ports, quota, phase, nominal, store, 0)
        context = state_snapshot(settings, row, mlp)
        limits, feasible, rejected, weighted = eligibility(settings, row, context, measurements)
        group = make_group(settings, current, row, context, limits, feasible, rejected, weighted)
        policies = weighted if settings.full else ranknet.sample_candidates(
            weighted, current, settings.measurement_limit, settings.top_k, rng)
        if policies and settings.window_seconds <= max(policy[2] for policy in policies) * settings.seconds_per_minute:
            raise ValueError(f"{settings.group_id} 的窗口须长于所测候选中的最长换钥间隔")
        runs = {policy: [] for policy in policies}
        for repeat in range(1, settings.repetitions + 1):
            order = list(policies)
            rng.shuffle(order)
            for index, policy in enumerate(order):
                print(f"{settings.group_id} 第 {repeat} 次 {policy} ({index + 1}/{len(order)})", flush=True)
                for attempt in range(1, settings.state_attempts + 1):
                    observed = sample(settings, v4, host, peer, ports, quota, phase, nominal, store, repeat)
                    observed_context = state_snapshot(settings, observed, mlp)
                    trial_feasible = eligibility(settings, observed, observed_context, measurements)[1]
                    if within_tolerance(settings, context, observed_context) and policy in trial_feasible:
                        break
                else:
                    raise ValueError(f"{settings.group_id} 的候选 {policy} 无法复现参考资源状态或已不可行")
                with tempfile.TemporaryDirectory(dir=directory) as trial:
                    trial = Path(trial)
                    with collector.policy_receiver(host, trial / "ports.json", enable_business=True) as endpoint:
                        state, initial_confirmation = prepare_policy(peer, endpoint, current)
                        start = initial_confirmation + settings.key_age_seconds
                        _, _, result = observe(settings, peer, endpoint, state, initial_confirmation, policy,
                                               start, current in trial_feasible)
                runs[policy].append({**result, "resource": observed, "context": observed_context,
                                     "repetition": repeat, "order": index + 1, "state_attempts": attempt})
        group.update(split=settings.split, full=settings.full, top_k=settings.top_k,
                     outside_weighted_top_k=[policy for policy in policies if policy not in weighted[:settings.top_k]],
                     measurements=[{"policy": policy, "repetitions": runs[policy]} for policy in policies])
        return group


def replay_stage(settings, v4, host, peer, ports, quota, nominal, directory, mlp, measurements, model, live):
    endpoint, state, confirmed_at = live
    current = ranknet.policy_key(state["ldt"])
    with pressure(settings, v4, host, quota, nominal) as phase:
        started = time.perf_counter_ns()
        row = sample(settings, v4, host, peer, ports, quota, phase, nominal, directory / "key_store.bin", 0)
        sampled = time.perf_counter_ns()
        context = state_snapshot(settings, row, mlp)
        assessed = time.perf_counter_ns()
        sampling_ns, assessment_ns = sampled - started, assessed - sampled
        started = time.perf_counter_ns()
        limits, feasible, rejected, weighted = eligibility(settings, row, context, measurements)
        scores = ranknet.scores_for(model, context, current, feasible)
        selected = ranknet.select(scores, current)
        decision_ns = time.perf_counter_ns() - started
        record = make_group(settings, current, row, context, limits, feasible, rejected, weighted)
        record.update(resource_sampling_ns=sampling_ns, resource_assessment_ns=assessment_ns,
                      resource_total_ns=sampling_ns + assessment_ns, measurement_schema=2,
                      policy_decision_ns=decision_ns, selected=selected,
                      context_ood=ranknet.context_ood(model, context, current),
                      scores=[{"policy": policy, "score": score} for policy, score in scores.items()])
        if selected is None:
            collector.apply_at_kms(peer, {**endpoint, "previous": state, "selected": None})
            record.update(status="no_feasible_policy", business_dispatched=False, applied=state["ldt"],
                          version_before=state["version"], version_after=state["version"],
                          device_confirmed=True, selected_confirmed=None)
        else:
            start = time.monotonic() + settings.startup_lead_seconds
            try:
                state, confirmed_at, observed = observe(settings, peer, endpoint, state, confirmed_at,
                                                       selected, start, current in feasible)
            except (OSError, ValueError, subprocess.TimeoutExpired) as error:
                record.update(status="window_failed", error=str(error), device_confirmed=False,
                              version_before=state["version"], version_after=None, applied=None)
            else:
                record.update(status="observed", business_dispatched=True, selected_confirmed=True, **observed)
        return record, (endpoint, state, confirmed_at)


def execute(args):
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        raise ValueError("候选实测和在线回放需要在 Ubuntu 以 sudo 运行 Mininet")
    import iot_dynamic_key_benchmark_v4 as v4

    references = collector.read_device_references(args.device_references) if args.device_references else None
    settings_list = read_config(args.config, args.mode, args.matrix, references)
    mlp = resource_mlp.load_model(args.resource_mlp)
    if mlp["outputs"] != list(resource_mlp.SCORES):
        raise ValueError("需要同时输出 CPU、通信、存储评分的资源评估模型")
    model = ranknet.load_model(args.ranknet_model) if args.mode == "replay" else None
    measurements = {}
    for settings in settings_list:
        key = settings.device_costs, settings.exit_costs
        if key not in measurements:
            measurements[key] = costs.read_joint_measurements(*key, prefer_operation_latency=True)
    rng = random.Random(args.seed)
    net = v4.Mininet(topo=v4.IoTTopo(), host=v4.CPULimitedHost, link=v4.TCLink, switch=v4.OVSBridge,
                     controller=None, autoSetMacs=True, autoStaticArp=True, build=False)
    with args.output.open("x", encoding="utf-8") as output, tempfile.TemporaryDirectory() as scratch, ExitStack() as stack:
        stack.callback(net.stop)
        net.build()
        net.start()
        root = Path(scratch)
        peer = net.get("kms")
        ports = stack.enter_context(collector.probe_receiver(peer, root / "probe.json"))
        live, directories = {}, {}
        for settings in settings_list:
            if settings.device not in v4.DEVICES:
                raise ValueError(f"未知的 IoT 设备 {settings.device}")
            host = net.get(settings.device)
            quota = resource_mlp.cpu_quota_cores(host)
            nominal = float(host.defaultIntf().params["bw"])
            key = settings.device_costs, settings.exit_costs
            if settings.device not in directories:
                directories[settings.device] = root / settings.device
                directories[settings.device].mkdir()
            directory = directories[settings.device]
            if model is None:
                record = measure_group(settings, v4, host, peer, ports, quota, nominal, directory,
                                       mlp, measurements[key], rng)
            else:
                if settings.device not in live:
                    endpoint = stack.enter_context(collector.policy_receiver(
                        host, directory / "ports.json", enable_business=True))
                    state, confirmed_at = prepare_policy(peer, endpoint, settings.current)
                    live[settings.device] = endpoint, state, confirmed_at
                record, live[settings.device] = replay_stage(
                    settings, v4, host, peer, ports, quota, nominal, directory, mlp, measurements[key], model,
                    live[settings.device])
            output.write(json.dumps(record, allow_nan=False, ensure_ascii=False) + "\n")
            output.flush()
            if record.get("status") == "window_failed":
                raise ValueError(f"{settings.group_id} 的回放失败，已保存失败记录: {record['error']}")
            print(f"{settings.group_id} 已记录，{len(record['feasible'])} 个可行候选", flush=True)


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def audit_costs(config, matrix, device):
    names = costs.RESOURCE_LIMIT_DIMENSIONS
    candidate_costs = {name: [] for name, _, _ in names}
    cache = {}
    for settings in read_config(config, "measure", matrix):
        if settings.device != device:
            continue
        pair = settings.device_costs, settings.exit_costs
        if pair not in cache:
            cache[pair] = costs.read_joint_measurements(*pair, prefer_operation_latency=True)
        device_costs, scopes, length = cache[pair]
        for _, values in costs.joint_device_candidates(device_costs, scopes, length, settings):
            for name, ref, _ in names:
                candidate_costs[name].append(values[name] * costs.NORMALIZATION_REFERENCES[ref])
    print("\n候选模型成本 P95（预算筛选前，仅用于敏感性分析）")
    for name, _, unit in names:
        if candidate_costs[name]:
            p95 = percentile(candidate_costs[name], .95)
            print(f"{unit} | P95 {p95:.3g} | 2–5 倍试算 {2*p95:.3g}–{5*p95:.3g}")
        else:
            print(f"{unit} | 无满足安全和时延约束的成本记录")


def audit(args):
    from collections import Counter

    score_names = tuple(resource_mlp.SCORES)
    rows = resource_mlp.read_csv(args.resource_csv, ("device", "phase", *score_names))
    measurements, healthy = {}, []
    healthy_phases = set(args.healthy_phase or ("normal", "cpu_normal", "link_normal", "storage_normal", "idle"))
    cpu_throughput = "key_derivation_throughput"
    nominal_bandwidth = "nominal_bandwidth_mbps"
    for line, row in rows:
        if row["device"] == args.device:
            location = f"{args.resource_csv} 第 {line} 行"
            values = resource_mlp.read_numbers(row, score_names, location)
            measurements.setdefault(row["phase"], []).append(values)
            if row["phase"] in healthy_phases and {cpu_throughput, nominal_bandwidth} <= row.keys():
                healthy.append(resource_mlp.read_numbers(row, (cpu_throughput, nominal_bandwidth), location))
    if not measurements:
        raise ValueError(f"资源表中找不到设备 {args.device}")
    print(f"{args.device} 原始评分（每项为最低 / 中位 / 最高，括号内为 100 分次数）")
    for phase, samples in measurements.items():
        report = []
        for name, column in zip(score_names, zip(*samples)):
            saturation = sum(math.isclose(value, 100, rel_tol=0, abs_tol=1e-8) for value in column)
            report.append(f"{name} {min(column):.1f}/{statistics.median(column):.1f}/"
                          f"{max(column):.1f} ({saturation}/{len(column)})")
        print(phase, " " + " | ".join(report))

    if healthy:
        throughput, bandwidth = zip(*healthy)
        print(f"健康参考值试算 | CPU 吞吐 P90 {percentile(throughput, .90):.1f} ops/s"
              f" | 标称带宽中位数 {statistics.median(bandwidth):.2f} Mbps")
    print(f"\n{args.device} 候选预算淘汰（单个候选可同时触发多个维度）")
    with args.groups.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            group = json.loads(line)
            if group.get("device") != args.device:
                continue
            rejected = [row for row in group["rejected"] if row["kind"] == "resource_budget"]
            dims = Counter()
            for row in rejected:
                dims.update({reason.split()[0] for reason in row["reasons"] if reason.split()})
            print(f'{group["group_id"]} 可行 {len(group["feasible"])} | 预算淘汰 {len(rejected)}'
                  f' | CPU {dims["CPU"]} 通信 {dims["通信"]} 存储 {dims["存储"]}')
    if args.config is not None:
        audit_costs(args.config, args.matrix, args.device)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "audit":
        audit_parser = argparse.ArgumentParser(description="只读检查资源评分和预算淘汰")
        audit_parser.add_argument("--resource-csv", type=Path, required=True)
        audit_parser.add_argument("--groups", type=Path, required=True)
        audit_parser.add_argument("--device", default="sensor1")
        audit_parser.add_argument("--healthy-phase", action="append",
                                  help="可重复指定健康阶段，用于估算评分参考值")
        audit_parser.add_argument("--config", type=Path,
                                  help="额外读取成本表，按现有成本口径试算 P95")
        audit_parser.add_argument("--matrix", choices=("example", "expanded"), default="example")
        try:
            audit(audit_parser.parse_args(sys.argv[2:]))
        except (KeyError, OSError, ValueError) as error:
            audit_parser.exit(1, f"{error}\n")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("measure", "replay"))
    parser.add_argument("--matrix", choices=("example", "expanded"), default="example",
                        help="只在显式选择 expanded 时运行扩展实测矩阵")
    parser.add_argument("--device-references", type=Path, help="按设备读取与资源采集一致的参考值 JSON")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resource-mlp", type=Path, required=True)
    parser.add_argument("--ranknet-model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.mode == "replay" and args.ranknet_model is None:
        parser.error("在线回放需要 --ranknet-model")
    try:
        execute(args)
    except (KeyError, OSError, ValueError, TypeError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
