#!/usr/bin/env python3
"""Collect the device and membership-exit costs required by the RankNet experiment."""

import argparse
import csv
import os
import secrets
import statistics
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import collect_resource_mlp_data as collector
from ranknet_experiment import ZERO_STATE, install
from ranknet_ldt import DEPTHS, LENGTHS


EXIT_FIELDS = ("key_length_bits", "exit_device", "benchmark_host", "strategy", "depth", "recipients",
               "total_protocol_bytes", "kms_key_material_bytes", "exit_process_cpu_us", "cost_encoding")


def measure_device(args, host, peer, endpoint, directory):
    original = directory / f"{host.name}-benchmark.csv"
    settings = SimpleNamespace(joint_device_costs=original, security="low", max_key_lifetime=60,
                               max_latency=1e6, iterations=args.iterations)
    collector.benchmark_device_costs(settings, host)
    state, latencies = ZERO_STATE, {}
    for length in LENGTHS:
        for depth in DEPTHS:
            policy = (length, depth, 5)
            state, _, _ = install(peer, endpoint, state, policy)
            samples = []
            for _ in range(args.repeats):
                state, _, trace = install(peer, endpoint, state, policy, rotate=True)
                samples.append((trace["derivation_ns"] + trace["redistribution_ns"]) / 1e6)
            latencies[length, depth] = statistics.median(samples)
    with original.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        output = args.output_dir / f"{host.name}_ld.csv"
        with output.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[*reader.fieldnames, "key_management_operation_latency_ms"])
            writer.writeheader()
            for row in reader:
                key = int(row["key_length"]), int(row["depth"])
                writer.writerow({**row, "key_management_operation_latency_ms": latencies[key]})
    return state


def measure_exit(args, peer, endpoints, states):
    results = []
    byte_length = args.key_length // 8
    group = collector.device_identity(args.exit_device)["group"]
    remaining = set(endpoints) - {args.exit_device}
    for depth, strategy in ((1, "global"), (2, "group_local")):
        affected = sorted(name for name in remaining if depth == 1 or collector.device_identity(name)["group"] == group)
        if not affected:
            raise ValueError("该退出设备所在组需要至少一个保留成员")
        policy = (args.key_length, depth, 5)
        initial_root = secrets.token_hex(byte_length)
        for name, endpoint in endpoints.items():
            states[name], _, _ = install(peer, {**endpoint, "root_key": initial_root}, states[name],
                                         policy, rotate=True)
        for _ in range(args.repeats):
            new_root = secrets.token_hex(byte_length)
            traces = []
            retained = {name: states[name] for name in endpoints if name not in affected}
            for name in affected:
                previous = states[name]
                states[name], _, trace = install(peer, {**endpoints[name], "root_key": new_root},
                                                  previous, policy, rotate=True)
                if states[name]["version"] != previous["version"] + 1 or states[name]["key"] == previous["key"]:
                    raise ValueError(f"{name} 未确认退出后的新密钥")
                traces.append(trace)
            for name, state in retained.items():
                collector.apply_at_kms(peer, {**endpoints[name], "previous": state, "selected": None})
            retained_keys = sum(len(bytes.fromhex(states[name]["key"])) for name in remaining)
            results.append({
                "key_length_bits": args.key_length, "exit_device": args.exit_device, "benchmark_host": peer.name,
                "strategy": strategy, "depth": depth, "recipients": len(affected),
                "total_protocol_bytes": sum(trace["protocol_bytes"] for trace in traces),
                "kms_key_material_bytes": retained_keys + byte_length * (1 if depth == 1 else 2),
                "exit_process_cpu_us": sum(trace["cpu_ns"] for trace in traces) / 1000,
                "cost_encoding": "policy_hex",
            })
    return results


def run(args):
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        raise ValueError("成本基准需要在 Ubuntu 以 sudo 运行 Mininet")
    import iot_dynamic_key_benchmark_v4 as v4

    if args.exit_device not in v4.DEVICES:
        raise ValueError("退出设备必须是拓扑中的 IoT 设备")
    net = v4.Mininet(topo=v4.IoTTopo(), host=v4.CPULimitedHost, link=v4.TCLink, switch=v4.OVSBridge,
                     controller=None, autoSetMacs=True, autoStaticArp=True, build=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = [args.output_dir / f"{name}_ld.csv" for name in v4.DEVICES] + [args.output_dir / "exit_costs.csv"]
    if any(path.exists() for path in paths):
        raise ValueError("成本输出已存在，请指定新的 --output-dir")
    with tempfile.TemporaryDirectory() as scratch, ExitStack() as stack:
        stack.callback(net.stop)
        net.build()
        net.start()
        directory = Path(scratch)
        peer = net.get("kms")
        states, endpoints = {}, {}
        for name in v4.DEVICES:
            host = net.get(name)
            endpoint = stack.enter_context(collector.policy_receiver(host, directory / f"{name}.json"))
            endpoints[name] = {**endpoint, "identity": collector.device_identity(name)}
            states[name] = measure_device(args, host, peer, endpoints[name], directory)
        results = measure_exit(args, peer, endpoints, states)
        with paths[-1].open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=EXIT_FIELDS)
            writer.writeheader()
            writer.writerows(results)
    print(f"L-D 成本和成员退出成本已保存到 {args.output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exit-device", default="sensor1")
    parser.add_argument("--key-length", type=int, choices=LENGTHS, default=192)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=300)
    args = parser.parse_args()
    if min(args.repeats, args.iterations) < 1:
        parser.error("重复次数和每轮操作次数必须大于零")
    try:
        run(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
