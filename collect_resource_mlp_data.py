#!/usr/bin/env python3
"""Collect aligned CPU, link and key-store measurements from the Mininet lab."""

import argparse
import csv
import hmac
import json
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

from resource_mlp import COLLECTED_FEATURES as FEATURES
from resource_mlp import benchmark_cpu, cpu_background, cpu_quota_cores, load_model, predict_values, read_numbers
HERE = Path(__file__).resolve()
POLICY_AAD = b"dynamic-hkm/mininet/device-policy/v1"
POLICY_FIELDS = ("mlp_cpu_score", "mlp_comm_score", "mlp_storage_score", "feasible_count", "switch_type",
                 "selected_ldt", "applied_ldt", "key_version_before", "key_version_after", "device_confirmed")
ROTATION_FIELDS = ("run_id", "device", "rotation", "ldt", "configured_period_min", "seconds_per_minute",
                   "scheduled_interval_s", "dispatch_interval_s", "confirmed_interval_s",
                   "key_version_before", "key_version_after", "device_confirmed")


def drain_udp(listener):
    try:
        while True:
            listener.recv(65536)
    except OSError:
        pass


def serve_probes(ip, ready_path):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp, socket.socket() as tcp:
        udp.bind((ip, 0))
        tcp.bind((ip, 0))
        tcp.listen()
        threading.Thread(target=drain_udp, args=(udp,), daemon=True).start()
        ports = {"udp": udp.getsockname()[1], "tcp": tcp.getsockname()[1]}
        staged = ready_path.with_suffix(".tmp")
        staged.write_text(json.dumps(ports), encoding="ascii")
        staged.replace(ready_path)
        while True:
            conn, _ = tcp.accept()
            with conn:
                conn.settimeout(10)
                started, count = time.perf_counter(), 0
                try:
                    while True:
                        chunk = conn.recv(65536)
                        if not chunk:
                            break
                        count += len(chunk)
                    elapsed = time.perf_counter() - started
                    conn.sendall(f"{count} {elapsed}\n".encode("ascii"))
                except OSError:
                    continue


def offer_udp(ip, port, rate):
    payload = bytes(1200)
    interval = 8 * len(payload) / (rate * 1e6)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as conn:
        destination = (ip, port)
        next_send = time.perf_counter()
        while True:
            conn.sendto(payload, destination)
            next_send += interval
            now = time.perf_counter()
            if next_send > now:
                time.sleep(next_send - now)
            else:
                next_send = now


def measure_goodput(ip, port, seconds):
    payload = bytes(32768)
    try:
        with socket.create_connection((ip, port), timeout=5) as conn:
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 32768)
            deadline = time.perf_counter() + seconds
            while time.perf_counter() < deadline:
                conn.settimeout(max(0.001, min(0.2, deadline - time.perf_counter())))
                try:
                    conn.send(payload)
                except socket.timeout:
                    continue
            conn.shutdown(socket.SHUT_WR)
            conn.settimeout(10)
            with conn.makefile("rb") as reply:
                size, elapsed = map(float, reply.readline().split())
            if size <= 0 or elapsed <= 0:
                return 0.0, "no_payload"
            return size * 8 / elapsed / 1e6, "ok"
    except (OSError, ValueError):
        return 0.0, "probe_failed"


def stop(process):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_on_host(host, command, timeout):
    process = host.popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as error:
        process.kill()
        process.communicate()
        raise ValueError(f"{host.name} 的测量命令超时") from error
    return process.returncode, stdout.decode(errors="replace"), stderr.decode(errors="replace")


@contextmanager
def probe_receiver(peer, ready_path):
    receiver = peer.popen([sys.executable, "-B", str(HERE), "_receive", peer.IP(), str(ready_path)],
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        yield wait_ready(receiver, ready_path, peer.name)
    finally:
        stop(receiver)


def wait_ready(process, path, host_name):
    deadline = time.perf_counter() + 10
    while not path.is_file():
        if process.poll() is not None:
            raise ValueError(process.stderr.read().decode(errors="replace").strip()
                             or f"{host_name} 的接收端提前退出")
        if time.perf_counter() >= deadline:
            raise ValueError(f"{host_name} 的接收端启动超时")
        time.sleep(0.05)
    return json.loads(path.read_text(encoding="ascii"))


def policy_ciphers(secret):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    key = bytes.fromhex(secret)
    ack_key = HKDF(hashes.SHA256(), 32, None, POLICY_AAD + b"/ack").derive(key)
    return AESGCM(key), AESGCM(ack_key)


def policy_write(connection, cipher, body):
    nonce = os.urandom(12)
    encrypted = cipher.encrypt(nonce, json.dumps(body).encode(), POLICY_AAD)
    frame = (nonce + encrypted).hex().encode("ascii") + b"\n"
    connection.sendall(frame)
    return len(frame)


def policy_read(stream, cipher, received=None):
    line = stream.readline(4097)
    if received is not None:
        received.append(len(line))
    if not line.endswith(b"\n") or len(line) > 4096:
        raise ValueError("换钥消息缺失或超过长度上限")
    packet = bytes.fromhex(line.decode("ascii"))
    return json.loads(cipher.decrypt(packet[:12], packet[12:], POLICY_AAD))


def key_confirmation(key_hex, challenge):
    if key_hex is None:
        return None
    return hmac.digest(bytes.fromhex(key_hex), bytes.fromhex(challenge), "sha256").hex()


def device_identity(name):
    return {"device": name, "group": name.rstrip("0123456789")}


def serve_policy(ip, ready, secret, enable_business=False):
    from cryptography.exceptions import InvalidTag

    request_cipher, reply_cipher = policy_ciphers(secret)
    state = {"version": 0, "ldt": None, "key": None}
    last_trace, processing_ns = None, 0
    if enable_business:
        from ranknet_workload import start_business_receiver

        business_port = start_business_receiver(ip, lambda: state)
    with socket.socket() as listener:
        listener.bind((ip, 0))
        listener.listen()
        staged = ready.with_suffix(".tmp")
        policy_port = listener.getsockname()[1]
        ports = {"policy": policy_port, "business": business_port} if enable_business else policy_port
        staged.write_text(json.dumps(ports), encoding="ascii")
        staged.replace(ready)
        while True:
            conn, _ = listener.accept()
            with conn, conn.makefile("rb") as stream:
                conn.settimeout(8)
                try:
                    started = time.thread_time_ns()
                    request = policy_read(stream, request_cipher)
                    if request["op"] == "install":
                        replacement = request["state"]
                        length, depth, period = replacement["ldt"]
                        if (length not in (128, 192, 256) or depth not in (1, 2, 3) or period not in (5, 10, 30, 60)
                                or 8 * len(bytes.fromhex(replacement["key"])) != length
                                or (replacement != state and replacement["version"] != state["version"] + 1)):
                            raise ValueError("设备收到无效配置或版本")
                        state = replacement
                    elif request["op"] != "status":
                        raise ValueError("未知的策略操作")
                    challenge = request["challenge"]
                    reply = {"version": state["version"], "ldt": state["ldt"], "challenge": challenge,
                             "proof": key_confirmation(state["key"], challenge)}
                    if "trace" in request:
                        if request["trace"] != last_trace:
                            last_trace, processing_ns = request["trace"], 0
                        processing_ns += time.thread_time_ns() - started
                        reply["processing_ns"] = processing_ns
                    policy_write(conn, reply_cipher, reply)
                except (OSError, ValueError, KeyError, TypeError, InvalidTag):
                    continue


def install_policy(job):
    from cryptography.exceptions import InvalidTag
    from dynamic_hkm_ldt_experiment import derive_hierarchical_key, derive_scoped_key

    previous, selected = job["previous"], job["selected"]
    trace = job.get("trace", False)
    started = time.perf_counter_ns()
    cpu_started = time.process_time_ns()
    change = selected is not None and (selected != previous["ldt"] or job.get("rotate", False))
    expected = dict(previous)
    derivation_ns = 0
    if change:
        derivation_started = time.perf_counter_ns()
        if job.get("identity"):
            length, depth = selected[:2]
            root = bytes.fromhex(job["root_key"]) if "root_key" in job else os.urandom(length // 8)
            key = derive_scoped_key(length, depth, root, **job["identity"])
        else:
            key = derive_hierarchical_key(*selected[:2])
        expected.update(version=previous["version"] + 1, ldt=selected, key=key.hex())
        derivation_ns = time.perf_counter_ns() - derivation_started
    request_cipher, reply_cipher = policy_ciphers(job["secret"])
    sent, received = 0, []
    trace_id = os.urandom(16).hex() if trace else None
    # A fresh challenge binds the authenticated response to this request.
    # A retry reuses the same version/key if the receiver already installed it.
    for attempt in range(2):
        challenge = os.urandom(16).hex()
        request = {"op": "install" if change else "status", "challenge": challenge}
        if trace:
            request["trace"] = trace_id
        if change:
            request["state"] = expected
        try:
            with socket.create_connection((job["ip"], job["port"]), timeout=8) as conn, conn.makefile("rb") as stream:
                sent += policy_write(conn, request_cipher, request)
                reply = policy_read(stream, reply_cipher, received)
            proof = key_confirmation(expected["key"], challenge)
            actual_proof = reply.get("proof")
            matched = (actual_proof is None if proof is None else
                       isinstance(actual_proof, str) and hmac.compare_digest(proof, actual_proof))
            if (reply["version"] != expected["version"] or reply["ldt"] != expected["ldt"]
                    or reply["challenge"] != challenge or not matched):
                raise ValueError("设备没有确认预期策略和密钥版本")
            if not trace:
                return expected
            elapsed = time.perf_counter_ns() - started
            return {"state": expected, "metrics": {
                "kms_cpu_ns": time.process_time_ns() - cpu_started,
                "device_processing_ns": reply["processing_ns"],
                "protocol_bytes": sent + sum(received), "derivation_ns": derivation_ns,
                "redistribution_ns": elapsed - derivation_ns, "application_attempts": attempt + 1,
            }}
        except (OSError, ValueError, KeyError, InvalidTag):
            if attempt == 1:
                raise


@contextmanager
def policy_receiver(host, ready, enable_business=False):
    secret = os.urandom(32).hex()
    command = [sys.executable, "-B", str(HERE), "_device_policy", host.IP(), str(ready)]
    if enable_business:
        command.append("--business")
    receiver = host.popen(command,
                          stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        receiver.stdin.write((secret + "\n").encode("ascii"))
        receiver.stdin.close()
        ports = wait_ready(receiver, ready, host.name)
        endpoint = {"ip": host.IP(), "port": ports["policy"] if enable_business else ports, "secret": secret}
        if enable_business:
            endpoint["business_port"] = ports["business"]
            endpoint["identity"] = device_identity(host.name)
        yield endpoint
    finally:
        stop(receiver)


def apply_at_kms(peer, job):
    process = peer.popen([sys.executable, "-B", str(HERE), "_apply_policy"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        stdout, stderr = process.communicate(json.dumps(job).encode(), timeout=25)
    except subprocess.TimeoutExpired as error:
        stop(process)
        raise ValueError("KMS 等待设备确认超时") from error
    if process.returncode:
        raise ValueError(f"KMS 策略执行失败：{stderr.decode(errors='replace').strip()}")
    return json.loads(stdout)


@contextmanager
def link_background(host, ip, port, rate):
    if rate <= 0:
        yield
        return
    process = host.popen([sys.executable, "-B", str(HERE), "_offer", ip, str(port), str(rate)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        time.sleep(0.2)
        if process.poll() is not None:
            raise ValueError(f"{host.name} 的背景流量启动失败：{process.stderr.read().decode(errors='replace')}")
        yield
    finally:
        stop(process)


def read_interface_bytes(host, interface):
    code, output, error = run_on_host(host, ["cat", "/proc/net/dev"], 5)
    if code:
        raise ValueError(f"{host.name} 读取接口流量失败：{error.strip()}")
    for line in output.splitlines():
        name, separator, counters = line.partition(":")
        if separator and name.strip() == interface:
            values = counters.split()
            return int(values[8]), int(values[0])
    raise ValueError(f"{host.name} 的计数器中没有接口 {interface}")


def measure_background(v4, host, interface, quota, seconds):
    started = time.perf_counter()
    cpu_before = v4.read_cpu_ns(host)
    bytes_before = read_interface_bytes(host, interface)
    time.sleep(seconds)
    cpu_after = v4.read_cpu_ns(host)
    bytes_after = read_interface_bytes(host, interface)
    elapsed = time.perf_counter() - started
    if cpu_before is None or cpu_after is None or cpu_after < cpu_before or elapsed <= 0:
        raise ValueError(f"{host.name} 的 CPU 使用量读取失败")
    if any(after < before for before, after in zip(bytes_before, bytes_after)):
        raise ValueError(f"{host.name} 的接口计数器在测量期间重置")
    rates = [(after - before) * 8 / elapsed / 1e6 for before, after in zip(bytes_before, bytes_after)]
    return 100 * (cpu_after - cpu_before) / (elapsed * quota * 1e9), *rates


def measure_ping(host, ip):
    code, text, error = run_on_host(host, ["env", "LC_ALL=C", "ping", "-n", "-c", "5", "-i", "0.2",
                                          "-W", "1", ip], 10)
    loss = re.search(r"([\d.]+)% packet loss", text)
    rtt = re.search(r"=\s*[\d.]+/([\d.]+)/[\d.]+/([\d.]+)\s*ms", text)
    if code not in (0, 1) or not loss:
        raise ValueError(f"{host.name} 的 ping 测量失败：{error.strip() or text.strip()}")
    loss_pct = float(loss.group(1))
    if not rtt:
        return 1000.0, 0.0, loss_pct, "timeout"
    return float(rtt.group(1)), float(rtt.group(2)), loss_pct, "ok"


def measure_key_store(path, total_bytes, occupied_fraction):
    # Application quota. Each device has its own temporary directory.
    used = int(total_bytes * occupied_fraction)
    with path.open("wb") as file:
        remaining = used
        while remaining:
            length = min(remaining, 65536)
            file.write(bytes(length))
            remaining -= length
    measured = path.stat().st_size
    return measured, total_bytes - measured


def score(measured, reference):
    return 100 * max(0.0, min(1.0, measured / reference))


def read_device_references(path):
    with path.open(encoding="utf-8-sig") as handle:
        settings = json.load(handle)
    fields = {"cpu_reference_ops", "comm_reference_mbps"}
    if not isinstance(settings, dict):
        raise ValueError("设备参考值 JSON 必须按设备名组织")
    for name, entry in settings.items():
        if (not name or not isinstance(entry, dict) or not entry or not entry.keys() <= fields
            or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                   for value in entry.values())):
            raise ValueError(f"{name} 的设备参考值无效")
    return settings


def collect_sample(args, v4, host, peer, ports, quota, interface, active_bw, nominal_bw,
                   store, repeat, phase, cpu_target, offered, storage_fraction):
    references = (getattr(args, "device_references", None) or {}).get(host.name, {})
    cpu_reference = references.get("cpu_reference_ops", args.cpu_reference_ops)
    comm_reference = references.get("comm_reference_mbps", args.comm_reference_mbps)
    used, available = measure_key_store(store, args.key_store_budget_bytes, storage_fraction)
    observed = time.time()
    with cpu_background(host, v4.STRESS_CODE, quota * cpu_target), \
            link_background(host, peer.IP(), ports["udp"], offered):
        cpu_usage, tx, rx = measure_background(v4, host, interface, quota, args.sample_seconds)
        rtt, jitter, loss, ping_status = measure_ping(host, peer.IP())
        throughput = benchmark_cpu(host, args.depth, args.iterations)
        command = [sys.executable, "-B", str(HERE), "_goodput", peer.IP(), str(ports["tcp"]), str(args.probe_seconds)]
        code, stdout, error = run_on_host(host, command, args.probe_seconds + 17)
        if code:
            raise ValueError(f"{host.name} 的吞吐量探针失败：{error.strip()}")
        goodput, tcp_status = json.loads(stdout)
    return {
        "run_id": repeat, "phase": phase, "device": host.name, "observed_at_epoch_s": observed,
        "cpu_quota_cores": quota, "cpu_quota_usage_pct": cpu_usage,
        "configured_bandwidth_mbps": active_bw, "nominal_bandwidth_mbps": nominal_bw,
        "tx_rate_mbps": tx, "rx_rate_mbps": rx, "rtt_ms": rtt, "jitter_ms": jitter, "loss_pct": loss,
        "key_store_budget_bytes": args.key_store_budget_bytes, "key_store_used_bytes": used,
        "key_hierarchy_depth": args.depth, "key_length_bits": 192,
        "cpu_target_quota_pct": cpu_target * 100, "net_offer_mbps": offered,
        "key_derivation_throughput": throughput, "measured_goodput_mbps": goodput,
        "key_store_available_bytes": available, "ping_status": ping_status, "tcp_probe_status": tcp_status,
        "cpu_reference_ops": cpu_reference, "comm_reference_mbps": comm_reference,
        "cpu_score": score(throughput, cpu_reference),
        "comm_score": score(goodput, comm_reference),
        "storage_score": score(available, args.key_store_budget_bytes),
    }


def set_link_bandwidth(host, interface, parameters, bandwidth):
    result = interface.config(**{**parameters, "bw": bandwidth}) or {}
    failures = [line.strip() for output in result.get("tcoutputs", []) for line in output.splitlines()
                if line.strip() and "warning:" not in line.lower()]
    if failures:
        raise ValueError(f"{host.name} 设置出口带宽失败：{' '.join(failures)}")
    code, output, error = run_on_host(host, ["tc", "class", "show", "dev", interface.name], 5)
    if code:
        raise ValueError(f"{host.name} 无法核对出口带宽：{error.strip()}")
    rates = re.findall(r"\brate\s+([\d.]+)([kKmMgG]?)bit\b", output)
    units = {"": 1e-6, "k": 1e-3, "m": 1.0, "g": 1e3}
    if not any(math.isclose(float(value) * units[unit.lower()], bandwidth, rel_tol=0.015)
               for value, unit in rates):
        raise ValueError(f"{host.name} 的内核队列没有显示 {bandwidth:g} Mbps 限速：{output.strip()}")


@contextmanager
def limited_link(host, interface, nominal, limit):
    tunables = ("delay", "jitter", "loss", "max_queue_size", "use_hfsc", "use_tbf", "latency_ms",
                "enable_ecn", "enable_red", "gro", "txo", "rxo")
    parameters = {name: interface.params[name] for name in tunables if name in interface.params}
    try:
        set_link_bandwidth(host, interface, parameters, limit)
        time.sleep(1)
        yield
    finally:
        set_link_bandwidth(host, interface, parameters, nominal)
        time.sleep(1)


def verify_periodic_rotations(args, host, peer, endpoint, state, confirmed_at, repeat, writer):
    period_min = state["ldt"][2]
    interval = period_min * args.seconds_per_minute
    for rotation in range(1, args.rotation_count + 1):
        version_before = state["version"]
        deadline = confirmed_at + interval
        print(f"{host.name} 定时换钥 | T={period_min} min | 实验间隔 {interval:g} s", flush=True)
        remaining = deadline - time.perf_counter()
        while remaining > 0:
            time.sleep(min(remaining, 30))
            remaining = deadline - time.perf_counter()
        dispatched_at = time.perf_counter()
        updated = apply_at_kms(peer, {**endpoint, "previous": state, "selected": state["ldt"], "rotate": True})
        next_confirmation = time.perf_counter()
        if (updated["version"] != version_before + 1 or updated["ldt"] != state["ldt"]
                or not updated["key"] or updated["key"] == state["key"]):
            raise ValueError(f"{host.name} 未确认按原策略轮换后的新密钥")
        confirmed_interval = next_confirmation - confirmed_at
        writer.writerow({
            "run_id": repeat, "device": host.name, "rotation": rotation, "ldt": json.dumps(updated["ldt"]),
            "configured_period_min": period_min, "seconds_per_minute": args.seconds_per_minute,
            "scheduled_interval_s": interval, "dispatch_interval_s": dispatched_at - confirmed_at,
            "confirmed_interval_s": confirmed_interval, "key_version_before": version_before,
            "key_version_after": updated["version"], "device_confirmed": True,
        })
        print(f"定时换钥已确认 | {updated['ldt']} | 版本 {version_before}→{updated['version']} | "
              f"实际确认间隔 {confirmed_interval:.3f} s", flush=True)
        state, confirmed_at = updated, next_confirmation
    return state, confirmed_at


def link_scenarios(args, nominal):
    if args.scenario_csv is None:
        if args.limited_bw_mbps >= nominal:
            raise ValueError(f"限速必须小于原始带宽 {nominal:g} Mbps")
        return [("normal", 0.0, nominal, 0.10), ("limited", 0.0, args.limited_bw_mbps, 0.10),
                ("recovery", 0.0, nominal, 0.10)]
    from resource_mlp import read_csv

    columns = ("phase", "cpu_fraction", "bw_mbps", "storage_fraction")
    scenarios = []
    for line, row in read_csv(args.scenario_csv, columns):
        location = f"{args.scenario_csv} 第 {line} 行"
        cpu, storage = read_numbers(row, ("cpu_fraction", "storage_fraction"), location)
        bandwidth_spec = row["bw_mbps"].strip()
        if bandwidth_spec == "nominal":
            bandwidth = nominal
        elif bandwidth_spec.endswith("%"):
            percent = read_numbers({"bw_mbps": bandwidth_spec[:-1]}, ("bw_mbps",), location)[0]
            bandwidth = nominal * (percent / 100)
        else:
            bandwidth = read_numbers(row, ("bw_mbps",), location)[0]
        phase = row["phase"].strip()
        if not phase or not (0 <= cpu <= 1 and 0 <= storage <= 1 and 0 < bandwidth <= nominal):
            raise ValueError(f"{location} 的阶段名、CPU/存储占用比例或带宽无效，带宽上限为 {nominal:g} Mbps")
        scenarios.append((phase, cpu, bandwidth, storage))
    if not scenarios:
        raise ValueError(f"{args.scenario_csv} 没有可执行的采集阶段")
    return scenarios


def collect_scenario_samples(args, v4, hosts, peer, ports, quotas, capacities, stores, writer, handle):
    scenarios_by_device = {name: link_scenarios(args, capacities[name][1]) for name in hosts}
    for repeat in range(1, args.repeats + 1):
        for name, host in hosts.items():
            interface = host.defaultIntf()
            nominal = capacities[name][1]
            for phase, cpu, bandwidth, storage in scenarios_by_device[name]:
                link = limited_link(host, interface, nominal, bandwidth) if bandwidth != nominal else nullcontext()
                with link:
                    row = collect_sample(args, v4, host, peer, ports, quotas[name], interface.name,
                                         bandwidth, nominal, stores[name], repeat, phase, cpu, 0.0, storage)
                writer.writerow(row)
                handle.flush()
                print(f"第 {repeat} 轮 {name} {phase} | 带宽 {bandwidth:g} Mbps | "
                      f"TCP 实测 {row['measured_goodput_mbps']:.4f} Mbps ({row['tcp_probe_status']})", flush=True)


def collect_link_switch(args, v4, host, peer, ports, quota, nominal, store, writer, handle):
    interface = host.defaultIntf()
    scenarios = link_scenarios(args, nominal)

    previous = {"version": 0, "ldt": None, "key": None}
    confirmed_at = None
    if args.apply_policy:
        from dynamic_hkm_ldt_experiment import (
            MEASURED_LIMIT_COLUMNS, budgets_from_measurements, decide_from_scores,
            joint_device_candidates, ldt_switch_type, lowest_joint_policies, read_joint_measurements,
        )

        model = load_model(args.mlp_model)
        if model["outputs"] != ["cpu_score", "comm_score", "storage_score"]:
            raise ValueError("在线实验需要同时输出 CPU、通信和存储评分的 MLP")
        measurements, scopes, length = read_joint_measurements(args.joint_device_costs, args.exit_costs)
        candidates = dict(joint_device_candidates(measurements, scopes, length, args))
        if not candidates:
            raise ValueError("成本表中没有满足安全与业务约束的候选配置")

    def record(repeat, phase, cpu_target, active_bw, storage_fraction, endpoint):
        nonlocal previous, confirmed_at
        selected = None
        row = collect_sample(args, v4, host, peer, ports, quota, interface.name, active_bw, nominal,
                             store, repeat, phase, cpu_target, 0.0, storage_fraction)
        if endpoint is not None:
            features = read_numbers(row, model["features"], phase)
            scores = predict_values(model, features)
            physical = read_numbers(row, MEASURED_LIMIT_COLUMNS, phase)
            limits = budgets_from_measurements(physical, args.resource_shares)
            _, feasible, _, weights = decide_from_scores(candidates, scores, args, limits)
            winners, _ = lowest_joint_policies(feasible, weights)
            prior_policy = tuple(previous["ldt"] or ())
            selected = list(prior_policy if prior_policy in winners else winners[0]) if winners else None
            version_before = previous["version"]
            previous = apply_at_kms(peer, {**endpoint, "selected": selected, "previous": previous})
            kind = ldt_switch_type(prior_policy or None, previous["ldt"])
            if previous["version"] != version_before:
                confirmed_at = time.perf_counter()
            row.update(mlp_cpu_score=scores[0], mlp_comm_score=scores[1], mlp_storage_score=scores[2],
                       feasible_count=len(feasible), switch_type=kind or "", selected_ldt=json.dumps(selected),
                       applied_ldt=json.dumps(previous["ldt"]),
                       key_version_before=version_before, key_version_after=previous["version"], device_confirmed=True)
            print(f"{phase} | 选中 {selected} | 设备生效 {previous['ldt']} | "
                  f"版本 {version_before}→{previous['version']} | 已确认"
                  + (f" | 切换 {kind}" if kind else ""), flush=True)
        writer.writerow(row)
        handle.flush()
        print(f"第 {repeat} 轮 {host.name} {phase} | 限速 {active_bw:g} Mbps | "
              f"TCP 实测 {row['measured_goodput_mbps']:.4f} Mbps ({row['tcp_probe_status']})", flush=True)
        return selected

    if args.apply_policy:
        receiver = policy_receiver(host, store.parent / "policy_port.json")
    else:
        receiver = nullcontext()
    log = args.rotation_log.open("x", encoding="utf-8", newline="", buffering=1) if args.rotation_log else nullcontext()
    with log as rotation_handle, receiver as endpoint:
        rotation_writer = None
        if rotation_handle is not None:
            rotation_writer = csv.DictWriter(rotation_handle, fieldnames=ROTATION_FIELDS)
            rotation_writer.writeheader()
        for repeat in range(1, args.repeats + 1):
            for phase, cpu, bandwidth, storage in scenarios:
                link = limited_link(host, interface, nominal, bandwidth) if bandwidth != nominal else nullcontext()
                with link:
                    selected = record(repeat, phase, cpu, bandwidth, storage, endpoint)
            if rotation_writer is not None:
                if selected is None or confirmed_at is None:
                    raise ValueError("恢复阶段没有确认生效的可行策略，无法验证定时换钥")
                previous, confirmed_at = verify_periodic_rotations(
                    args, host, peer, endpoint, previous, confirmed_at, repeat, rotation_writer)


def benchmark_device_costs(args, host):
    output = args.joint_device_costs.resolve()
    if output.exists():
        raise ValueError(f"成本表已存在，请为重新实测指定新路径：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "costs.csv"
        command = [sys.executable, "-B", str(HERE.with_name("dynamic_hkm_ldt_experiment.py")),
                   "--security", args.security, "--max-key-lifetime", str(args.max_key_lifetime),
                   "--max-latency", str(args.max_latency), "--rounds", "5",
                   "--repetitions", str(args.iterations), "--output", str(staged)]
        print(f"正在 {host.name} 上采集基线成本，5 轮，每轮 {args.iterations} 次", flush=True)
        code, _, error = run_on_host(host, command, 300)
        if code or not staged.is_file() or not staged.stat().st_size:
            raise ValueError(f"{host.name} 成本表生成失败：{error.strip()}")
        contents = staged.read_bytes()
        with output.open("xb") as handle:
            handle.write(contents)
    print(f"新的设备成本表已保存 {output}", flush=True)


def collect(args):
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        raise ValueError("请在 Ubuntu 使用 sudo python3 运行 Mininet 采集")
    import iot_dynamic_key_benchmark_v4 as v4

    fields = ("run_id", "phase", "device", "observed_at_epoch_s", *FEATURES, "nominal_bandwidth_mbps",
              "key_hierarchy_depth", "key_length_bits", "cpu_target_quota_pct", "net_offer_mbps",
              "key_derivation_throughput", "measured_goodput_mbps", "key_store_available_bytes",
              "ping_status", "tcp_probe_status", "cpu_reference_ops", "comm_reference_mbps",
              "cpu_score", "comm_score", "storage_score")
    if args.apply_policy:
        fields += POLICY_FIELDS
    with args.csv.open("x", encoding="utf-8", newline="") as handle, tempfile.TemporaryDirectory() as tmp:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        net = v4.Mininet(topo=v4.IoTTopo(), host=v4.CPULimitedHost, link=v4.TCLink, switch=v4.OVSBridge,
                         controller=None, autoSetMacs=True, autoStaticArp=True, build=False)
        try:
            net.build()
            net.start()
            if args.peer not in {host.name for host in net.hosts}:
                raise ValueError(f"拓扑中找不到通信测量对端 {args.peer}，可用 --peer 指定")
            peer = net.get(args.peer)
            hosts = {name: net.get(name) for name in v4.DEVICES if name != args.peer}
            if args.link_switch_device:
                if args.link_switch_device not in hosts:
                    raise ValueError("限速试验的目标必须是拓扑中的 IoT 设备，且和 --peer 不同")
                hosts = {args.link_switch_device: hosts[args.link_switch_device]}
            quotas = {name: cpu_quota_cores(host) for name, host in hosts.items()}
            capacities, stores = {}, {}
            for name, host in hosts.items():
                directory = Path(tmp) / name
                directory.mkdir()
                stores[name] = directory / "key_state.bin"
                interface = host.defaultIntf()
                bw = interface.params.get("bw")
                if not bw or not math.isfinite(float(bw)) or float(bw) <= 0:
                    raise ValueError(f"{name} 的 TCLink 接口没有有效的 bw 配置")
                capacities[name] = interface.name, float(bw)
            with probe_receiver(peer, Path(tmp) / "probe_ports.json") as ports:
                if args.scenario_csv and not args.apply_policy:
                    collect_scenario_samples(args, v4, hosts, peer, ports, quotas, capacities, stores, writer, handle)
                    print(f"场景资源测量和评分标签已保存 {args.csv}")
                    return
                if args.link_switch_device:
                    name = args.link_switch_device
                    if args.benchmark_device_costs:
                        benchmark_device_costs(args, hosts[name])
                    collect_link_switch(args, v4, hosts[name], peer, ports, quotas[name], capacities[name][1],
                                        stores[name], writer, handle)
                    print(f"链路切换实验资源测量已保存 {args.csv}")
                    return
                for repeat in range(args.repeats):
                    for index, (phase, cpu_target) in enumerate(v4.PHASES):
                        for offset, (name, host) in enumerate(hosts.items()):
                            # Rotate network and storage pressure relative to CPU load.
                            link_fraction = (0.05, 0.35, 0.70)[(index + repeat + offset) % 3]
                            storage_fraction = (0.10, 0.45, 0.80)[(2 * index + repeat + offset) % 3]
                            interface, bandwidth = capacities[name]
                            writer.writerow(collect_sample(args, v4, host, peer, ports, quotas[name], interface,
                                                            bandwidth, bandwidth, stores[name], repeat + 1, phase,
                                                            cpu_target, bandwidth * link_fraction, storage_fraction))
                            handle.flush()
                        print(f"第 {repeat + 1} 轮 {phase} 已采集 {len(hosts)} 台设备", flush=True)
        finally:
            net.stop()
    print(f"三项资源测量和评分标签已保存 {args.csv}")


def main():
    command = sys.argv[1:2]
    if command == ["_receive"]:
        serve_probes(sys.argv[2], Path(sys.argv[3]))
        return
    if command == ["_offer"]:
        offer_udp(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
        return
    if command == ["_goodput"]:
        print(json.dumps(measure_goodput(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))))
        return
    if command == ["_device_policy"]:
        serve_policy(sys.argv[2], Path(sys.argv[3]), sys.stdin.readline().strip(), "--business" in sys.argv[4:])
        return
    if command == ["_apply_policy"]:
        print(json.dumps(install_policy(json.load(sys.stdin))))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--cpu-reference-ops", type=float, required=True)
    parser.add_argument("--comm-reference-mbps", type=float, required=True)
    parser.add_argument("--device-references", type=Path, help="可选的按设备参考值 JSON")
    parser.add_argument("--key-store-budget-bytes", type=int, required=True)
    parser.add_argument("--peer", default="kms")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--depth", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--sample-seconds", type=float, default=2.0)
    parser.add_argument("--probe-seconds", type=float, default=1.5)
    parser.add_argument("--link-switch-device", help="对这一台设备采集正常、限速、恢复三个阶段。")
    parser.add_argument("--scenario-csv", type=Path,
                        help="按 CSV 顺序设置各目标设备的 CPU、带宽和存储压力。"
                             "bw_mbps 支持 Mbps 数值、nominal 或原始带宽百分比（如 50%%）。")
    parser.add_argument("--limited-bw-mbps", type=float, default=0.10, help="限速阶段的出口带宽上限。")
    parser.add_argument("--apply-policy", action="store_true", help="在三阶段实验中下发并确认计算出的策略。")
    parser.add_argument("--rotation-log", type=Path, help="恢复阶段后验证定时换钥，并输出独立的计时 CSV。")
    parser.add_argument("--rotation-count", type=int, default=1)
    parser.add_argument("--seconds-per-minute", type=float, default=60.0, help="每实验分钟对应的真实秒数。")
    parser.add_argument("--mlp-model", type=Path)
    parser.add_argument("--joint-device-costs", type=Path)
    parser.add_argument("--benchmark-device-costs", action="store_true",
                        help="在实验设备上重新实测 L,D 成本，保存至 --joint-device-costs 后继续在线实验。")
    parser.add_argument("--exit-costs", type=Path)
    parser.add_argument("--exit-events-per-hour", type=float, default=1.2)
    parser.add_argument("--freshness-priority", type=float, default=0.60)
    parser.add_argument("--security", choices=("low", "medium", "high"), default="low")
    parser.add_argument("--max-key-lifetime", type=int, default=30)
    parser.add_argument("--max-latency", type=float, default=50)
    parser.add_argument("--resource-shares", type=float, nargs=3, metavar=("CPU", "COMM", "STORAGE"))
    args = parser.parse_args()
    limits = (args.cpu_reference_ops, args.comm_reference_mbps, args.key_store_budget_bytes,
              args.repeats, args.iterations, args.sample_seconds, args.probe_seconds, args.limited_bw_mbps)
    if any(not math.isfinite(value) or value <= 0 for value in limits):
        parser.error("参考值、预算、次数和测量时长必须为正数")
    if args.benchmark_device_costs and not args.apply_policy:
        parser.error("--benchmark-device-costs 需要 --apply-policy")
    if args.rotation_log:
        if not args.apply_policy or args.rotation_log.resolve() == args.csv.resolve():
            parser.error("定时换钥验证需要 --apply-policy 和独立的 --rotation-log 路径")
        if args.rotation_count <= 0 or not math.isfinite(args.seconds_per_minute) or args.seconds_per_minute <= 0:
            parser.error("换钥次数和实验分钟对应的秒数必须为正数")
    if args.apply_policy:
        if not all((args.link_switch_device, args.mlp_model, args.joint_device_costs, args.exit_costs,
                    args.resource_shares)):
            parser.error("--apply-policy 需要指定设备、模型、两份成本表和资源分配比例")
        settings = (args.exit_events_per_hour, args.freshness_priority, args.max_key_lifetime, args.max_latency)
        if any(not math.isfinite(value) or value <= 0 for value in settings):
            parser.error("决策的退出频率、时延、有效期和新鲜度参数必须为正数")
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in args.resource_shares):
            parser.error("资源分配比例必须在 0 到 1 之间")
    try:
        args.device_references = read_device_references(args.device_references) if args.device_references else {}
        collect(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
