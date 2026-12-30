import csv
import json
import time
import argparse
import statistics
import math
import subprocess
import sys

from mininet.net import Mininet
from mininet.node import CPULimitedHost, OVSBridge
from mininet.link import TCLink

from iot_topology import IoTTopo
from resource_monitor import get_cpu_usage
from resource_mlp import cpu_quota_cores


DEVICES = [
    "sensor1", "sensor2",
    "camera1", "camera2",
    "gateway1", "gateway2"
]

# 旧对比脚本和无 Mininet 的验证入口使用的参考配置。
CPU_QUOTAS = {
    "sensor1": 0.2,
    "sensor2": 0.2,
    "camera1": 0.5,
    "camera2": 0.5,
    "gateway1": 1.0,
    "gateway2": 1.0
}

# 新增 idle 空载基线阶段，作为"负载 vs 延迟"曲线的起点
PHASES = [
    ("idle", 0.0),
    ("low", 0.20),
    ("medium", 0.50),
    ("high", 0.80),
    ("low_recovery", 0.20)
]


STRESS_CODE = r"""
import sys
import time

duty = float(sys.argv[1])

# 周期对齐 CFS 默认 100ms，避免忙等段跨周期被 cgroup throttle
period = 0.1
busy_time = period * duty

while True:
    start = time.perf_counter()

    while time.perf_counter() - start < busy_time:
        pass

    remaining = period - (time.perf_counter() - start)

    if remaining > 0:
        time.sleep(remaining)
"""


# ============================================================
# v4 完整协议基准程序
# 外层使用 r''' 包裹，内层 docstring 使用 """，避免三引号冲突
# ============================================================

BENCH_CODE = r'''
import sys
import json
import time
import hmac
import hashlib
import secrets
import statistics
import base64

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric import utils
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


iterations = int(sys.argv[1])
rounds = int(sys.argv[2])
load_fraction = float(sys.argv[3])
target_device = sys.argv[4]

devices = [
    "sensor1", "sensor2",
    "camera1", "camera2",
    "gateway1", "gateway2"
]

quotas = {
    "sensor1": 0.2,
    "sensor2": 0.2,
    "camera1": 0.5,
    "camera2": 0.5,
    "gateway1": 1.0,
    "gateway2": 1.0
}
if len(sys.argv) == 7 and sys.argv[5] == "--quotas":
    quotas = json.loads(sys.argv[6])

METRIC_NAMES = [
    "auth_latency_us",
    "agreement_latency_us",
    "derivation_latency_us",
    "distribution_latency_us",
    "membership_latency_us",
    "communication_bytes",
    "message_count"
]


def new_metrics():
    return {name: 0.0 for name in METRIC_NAMES}


def record_message(metrics, message_type, payload):
    """
    统计序列化协议消息的逻辑字节数。
    当前版本在本地执行密码协议，不代表真实网络抓包流量。
    """
    message = {
        "type": message_type,
        "payload": payload
    }

    raw = json.dumps(
        message,
        sort_keys=True,
        separators=(",", ":")
    ).encode()

    metrics["communication_bytes"] += len(raw)
    metrics["message_count"] += 1

    return raw


def b64(data):
    return base64.b64encode(data).decode()


def public_der(private_key):
    return private_key.public_key().public_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PublicFormat.SubjectPublicKeyInfo
    )


def generate_signing_key():
    return ec.generate_private_key(ec.SECP256R1())


def hkdf_sha256(ikm, salt, info, length=32):
    return HKDF(
        algorithm=hashes.SHA256(),
        length=length,
        salt=salt,
        info=info
    ).derive(ikm)


# ============================================================
# 资源感知层次决策
# ============================================================

def select_depth(device):

    quota = quotas[device]
    available_cpu = quota * (1.0 - load_fraction)

    if available_cpu >= 0.5:
        return 3

    elif available_cpu >= 0.2:
        return 2

    else:
        return 1


# ============================================================
# 层次化密钥派生
# ============================================================

def derive_device_key(root_key, device, depth):

    if depth == 1:

        return hkdf_sha256(
            root_key,
            b"RA-DHKM-v4",
            ("device:" + device).encode()
        )

    elif depth == 2:

        group_key = hkdf_sha256(
            root_key,
            b"RA-DHKM-v4",
            b"group:iot"
        )

        return hkdf_sha256(
            group_key,
            b"RA-DHKM-v4",
            ("device:" + device).encode()
        )

    else:

        service_key = hkdf_sha256(
            root_key,
            b"RA-DHKM-v4",
            b"service:iot"
        )

        group_key = hkdf_sha256(
            service_key,
            b"RA-DHKM-v4",
            b"group:iot"
        )

        return hkdf_sha256(
            group_key,
            b"RA-DHKM-v4",
            ("device:" + device).encode()
        )


# ============================================================
# ECDSA 身份认证 + ECDH 会话密钥协商
# ============================================================

def establish_session(
    device,
    device_signing_key,
    kms_signing_key,
    metrics
):

    # 设备与服务端分别生成临时 ECDH 密钥对
    device_eph = ec.generate_private_key(ec.SECP256R1())
    kms_eph = ec.generate_private_key(ec.SECP256R1())

    nonce_d = secrets.token_bytes(32)
    nonce_k = secrets.token_bytes(32)

    device_sign_pub = public_der(device_signing_key)
    kms_sign_pub = public_der(kms_signing_key)

    device_eph_pub = public_der(device_eph)
    kms_eph_pub = public_der(kms_eph)

    # 身份认证阶段
    t0 = time.perf_counter_ns()

    record_message(
        metrics,
        "auth_hello",
        {
            "device": device,
            "device_sign_pub": b64(device_sign_pub),
            "device_eph_pub": b64(device_eph_pub),
            "nonce": b64(nonce_d)
        }
    )

    record_message(
        metrics,
        "auth_challenge",
        {
            "kms_sign_pub": b64(kms_sign_pub),
            "kms_eph_pub": b64(kms_eph_pub),
            "nonce": b64(nonce_k)
        }
    )

    transcript = (
        device.encode()
        + device_sign_pub
        + kms_sign_pub
        + device_eph_pub
        + kms_eph_pub
        + nonce_d
        + nonce_k
    )

    device_signature = device_signing_key.sign(
        transcript,
        ec.ECDSA(hashes.SHA256())
    )

    kms_signature = kms_signing_key.sign(
        transcript,
        ec.ECDSA(hashes.SHA256())
    )

    # 双向验证
    device_signing_key.public_key().verify(
        device_signature,
        transcript,
        ec.ECDSA(hashes.SHA256())
    )

    kms_signing_key.public_key().verify(
        kms_signature,
        transcript,
        ec.ECDSA(hashes.SHA256())
    )

    record_message(
        metrics,
        "device_auth_proof",
        {"signature": b64(device_signature)}
    )

    record_message(
        metrics,
        "kms_auth_proof",
        {"signature": b64(kms_signature)}
    )

    auth_us = (
        time.perf_counter_ns() - t0
    ) / 1000.0

    # ECDH + HKDF 阶段
    t1 = time.perf_counter_ns()

    shared_device = device_eph.exchange(
        ec.ECDH(),
        kms_eph.public_key()
    )

    shared_kms = kms_eph.exchange(
        ec.ECDH(),
        device_eph.public_key()
    )

    if not hmac.compare_digest(shared_device, shared_kms):
        raise RuntimeError("ECDH shared secret mismatch")

    session_key = hkdf_sha256(
        shared_device,
        nonce_d + nonce_k,
        b"RA-DHKM-session:" + device.encode()
    )

    agreement_us = (
        time.perf_counter_ns() - t1
    ) / 1000.0

    return session_key, auth_us, agreement_us


# ============================================================
# 密钥安全分发
# AES-256-GCM 加密、解密验证、接收确认
# ============================================================

def distribute_key(
    device,
    device_key,
    session_key,
    version,
    depth,
    metrics
):

    t0 = time.perf_counter_ns()

    nonce = secrets.token_bytes(12)

    aad = (
        device
        + "|"
        + str(version)
        + "|"
        + str(depth)
    ).encode()

    ciphertext = AESGCM(session_key).encrypt(
        nonce,
        device_key,
        aad
    )

    record_message(
        metrics,
        "key_distribution",
        {
            "device": device,
            "version": version,
            "depth": depth,
            "nonce": b64(nonce),
            "aad": b64(aad),
            "ciphertext": b64(ciphertext)
        }
    )

    # 接收端验证并解密
    recovered = AESGCM(session_key).decrypt(
        nonce,
        ciphertext,
        aad
    )

    if not hmac.compare_digest(recovered, device_key):
        raise RuntimeError("Key distribution verification failed")

    ack = hashlib.sha256(recovered).digest()

    record_message(
        metrics,
        "key_ack",
        {
            "device": device,
            "version": version,
            "key_digest": b64(ack)
        }
    )

    return (
        time.perf_counter_ns() - t0
    ) / 1000.0


# ============================================================
# KMS 对成员配置变更进行签名
# ============================================================

def sign_membership_update(
    kms_signing_key,
    operation,
    members,
    version,
    metrics
):

    payload = json.dumps(
        {
            "operation": operation,
            "members": sorted(members),
            "version": version
        },
        sort_keys=True
    ).encode()

    signature = kms_signing_key.sign(
        payload,
        ec.ECDSA(hashes.SHA256())
    )

    kms_signing_key.public_key().verify(
        signature,
        payload,
        ec.ECDSA(hashes.SHA256())
    )

    record_message(
        metrics,
        "membership_update",
        {
            "operation": operation,
            "members": sorted(members),
            "version": version,
            "signature": b64(signature)
        }
    )


# ============================================================
# 创建身份模板
# 身份注册和已有会话建立属于计时区间外的初始状态
# ============================================================

def create_identity_template():

    kms_signing_key = generate_signing_key()

    identities = {}

    for device in devices:

        identities[device] = {
            "signing_key": generate_signing_key()
        }

    return {
        "kms_signing_key": kms_signing_key,
        "identities": identities
    }


def create_initial_state(template):

    root_key = secrets.token_bytes(32)

    members = {}

    for device in devices:

        depth = select_depth(device)

        device_key = derive_device_key(
            root_key,
            device,
            depth
        )

        # 这些成员已经完成初始接入，持有预建立会话密钥
        members[device] = {
            "depth": depth,
            "key": device_key,
            "session_key": secrets.token_bytes(32),
            "signing_key": template["identities"][device]["signing_key"]
        }

    return {
        "root_key": root_key,
        "members": members,
        "kms_signing_key": template["kms_signing_key"],
        "version": 1
    }


# ============================================================
# 统一执行密钥轮换、层次派生和安全分发
# ============================================================

def rotate_and_distribute(state, operation, metrics):

    new_root = secrets.token_bytes(32)
    new_version = state["version"] + 1

    t0 = time.perf_counter_ns()

    new_members = {}

    for device, info in state["members"].items():

        depth = info["depth"]

        new_key = derive_device_key(
            new_root,
            device,
            depth
        )

        new_members[device] = {
            "depth": depth,
            "key": new_key,
            "session_key": info["session_key"],
            "signing_key": info["signing_key"]
        }

    metrics["derivation_latency_us"] += (
        time.perf_counter_ns() - t0
    ) / 1000.0

    t1 = time.perf_counter_ns()

    sign_membership_update(
        state["kms_signing_key"],
        operation,
        new_members.keys(),
        new_version,
        metrics
    )

    metrics["membership_latency_us"] += (
        time.perf_counter_ns() - t1
    ) / 1000.0

    t2 = time.perf_counter_ns()

    for device, info in new_members.items():

        metrics["distribution_latency_us"] += distribute_key(
            device,
            info["key"],
            info["session_key"],
            new_version,
            info["depth"],
            metrics
        )

    state["root_key"] = new_root
    state["members"] = new_members
    state["version"] = new_version

    return (
        time.perf_counter_ns() - t2
    ) / 1000.0


# ============================================================
# 任务1：KeyGen
# ============================================================

def task_keygen():

    metrics = new_metrics()

    t0 = time.perf_counter_ns()

    kms_signing_key = generate_signing_key()
    root_key = secrets.token_bytes(32)

    metrics["derivation_latency_us"] += (
        time.perf_counter_ns() - t0
    ) / 1000.0

    members = {}

    for device in devices:

        device_signing_key = generate_signing_key()

        session_key, auth_us, agreement_us = establish_session(
            device,
            device_signing_key,
            kms_signing_key,
            metrics
        )

        metrics["auth_latency_us"] += auth_us
        metrics["agreement_latency_us"] += agreement_us

        depth = select_depth(device)

        t1 = time.perf_counter_ns()

        device_key = derive_device_key(
            root_key,
            device,
            depth
        )

        metrics["derivation_latency_us"] += (
            time.perf_counter_ns() - t1
        ) / 1000.0

        members[device] = {
            "depth": depth,
            "key": device_key,
            "session_key": session_key,
            "signing_key": device_signing_key
        }

    version = 1

    for device, info in members.items():

        metrics["distribution_latency_us"] += distribute_key(
            device,
            info["key"],
            info["session_key"],
            version,
            info["depth"],
            metrics
        )

    return metrics


# ============================================================
# 任务2：Join
# ============================================================

def task_join(state):

    metrics = new_metrics()

    new_device = "new_" + target_device

    if new_device in state["members"]:
        raise RuntimeError("Duplicate member")

    new_signing_key = generate_signing_key()

    session_key, auth_us, agreement_us = establish_session(
        new_device,
        new_signing_key,
        state["kms_signing_key"],
        metrics
    )

    metrics["auth_latency_us"] += auth_us
    metrics["agreement_latency_us"] += agreement_us

    depth = select_depth(target_device)

    state["members"][new_device] = {
        "depth": depth,
        "key": b"",
        "session_key": session_key,
        "signing_key": new_signing_key
    }

    rotate_and_distribute(
        state,
        "Join",
        metrics
    )

    return metrics


# ============================================================
# 任务3：Exit
# ============================================================

def task_exit(state):

    metrics = new_metrics()

    if target_device not in state["members"]:
        raise RuntimeError("Target member not found")

    t0 = time.perf_counter_ns()

    del state["members"][target_device]

    metrics["membership_latency_us"] += (
        time.perf_counter_ns() - t0
    ) / 1000.0

    rotate_and_distribute(
        state,
        "Exit",
        metrics
    )

    return metrics


# ============================================================
# 任务4：Rekey
# ============================================================

def task_rekey(state):

    metrics = new_metrics()

    rotate_and_distribute(
        state,
        "Rekey",
        metrics
    )

    return metrics


operations = {
    "KeyGen": task_keygen,
    "Join": task_join,
    "Exit": task_exit,
    "Rekey": task_rekey
}


def verify_functions():
    template = create_identity_template()
    task_keygen()  # 签名验证、会话密钥一致性和分发解密失败会直接报错。
    for operation, task in (("Join", task_join), ("Exit", task_exit), ("Rekey", task_rekey)):
        state = create_initial_state(template)
        initial_members = set(state["members"])
        initial_keys = {member: entry["key"] for member, entry in state["members"].items()}
        initial_root, initial_version = state["root_key"], state["version"]
        task(state)
        expected_members = set(initial_members)
        if operation == "Join":
            expected_members.add("new_" + target_device)
        elif operation == "Exit":
            expected_members.remove(target_device)
        if set(state["members"]) != expected_members or state["version"] != initial_version + 1:
            raise RuntimeError(operation + " 成员集合或版本错误")
        if state["root_key"] == initial_root:
            raise RuntimeError(operation + " 根密钥没有更新")
        for member, entry in state["members"].items():
            actual = entry["key"]
            expected = derive_device_key(state["root_key"], member, entry["depth"])
            if not hmac.compare_digest(actual, expected) or actual == initial_keys.get(member):
                raise RuntimeError(operation + " 设备密钥派生或更新错误")
    return {"key_generation": True, "hierarchical_derivation": True, "authentication": True,
            "key_distribution": True, "join": True, "exit": True, "rekey": True}


if sys.argv[5:] == ["verify"]:
    print(json.dumps(verify_functions()))
    sys.exit(0)


# ============================================================
# 预热
# ============================================================

identity_template = create_identity_template()

for name, func in operations.items():

    for _ in range(2):

        if name == "KeyGen":
            func()

        else:
            state = create_initial_state(identity_template)
            func(state)


# ============================================================
# 正式测试
# ============================================================

results = []

for name, func in operations.items():

    round_means = []
    stage_rounds = []
    byte_rounds = []
    message_rounds = []

    for r in range(rounds):

        if name == "KeyGen":
            states = None
        else:
            states = [
                create_initial_state(identity_template)
                for _ in range(iterations)
            ]

        stage_totals = new_metrics()

        start = time.perf_counter_ns()

        for i in range(iterations):

            if name == "KeyGen":
                item_metrics = func()
            else:
                item_metrics = func(states[i])

            for key in METRIC_NAMES:
                stage_totals[key] += item_metrics[key]

        end = time.perf_counter_ns()

        elapsed_us = (end - start) / 1000.0
        round_latency = elapsed_us / iterations

        round_means.append(round_latency)

        stage_rounds.append({
            key: stage_totals[key] / iterations
            for key in METRIC_NAMES
        })

        byte_rounds.append(
            stage_totals["communication_bytes"] / iterations
        )

        message_rounds.append(
            stage_totals["message_count"] / iterations
        )

    avg_latency = statistics.mean(round_means)

    std_latency = (
        statistics.stdev(round_means)
        if len(round_means) > 1 else 0.0
    )

    throughput = 1e6 / avg_latency

    result = {
        "operation": name,
        "avg_latency_us": avg_latency,
        "std_latency_us": std_latency,
        "throughput_ops_sec": throughput
    }

    for key in METRIC_NAMES:
        result[key] = statistics.mean(
            round_data[key] for round_data in stage_rounds
        )

    results.append(result)


print(json.dumps(results))
'''


# ============================================================
# CPU采集
# ============================================================

def read_cpu_ns(host):

    try:
        result = get_cpu_usage(host)

        if result is None:
            return None

        return result[0]

    except Exception as e:
        print("[警告] CPU采集失败:", e)
        return None


def measure_cpu(host, device, duration=5, quota=None):

    before = read_cpu_ns(host)

    start = time.perf_counter()
    time.sleep(duration)
    elapsed = time.perf_counter() - start

    after = read_cpu_ns(host)

    if before is None or after is None or after < before:
        return None, None

    cpu_pct = (
        (after - before) / (elapsed * 1e9) * 100
    )

    quota_pct = cpu_pct / (quota if quota is not None else cpu_quota_cores(host))

    return cpu_pct, quota_pct


# ============================================================
# 背景负载
# ============================================================

def start_phase_workload(net, load_fraction, quotas=None):
    if not 0.0 <= load_fraction <= 1.0:
        raise ValueError("目标负载比例须在 0 到 1 之间")
    workers = {}
    try:
        for device in DEVICES:
            host = net.get(device)
            quota = quotas[device] if quotas is not None else cpu_quota_cores(host)
            target_cores = quota * load_fraction
            count = math.ceil(target_cores)
            for index in range(count):
                name = device if index == 0 else f"{device}/{index + 1}"
                workers[name] = host.popen([
                    sys.executable, "-B", "-u", "-c", STRESS_CODE, str(target_cores / count)
                ])
    except Exception:
        stop_phase_workload(workers)
        raise
    return workers


def stop_phase_workload(workers):

    for device, process in workers.items():

        try:
            process.terminate()
            process.wait(timeout=3)

        except Exception:

            try:
                process.kill()
                process.wait(timeout=2)

            except Exception:
                pass


# ============================================================
# 单设备测试
# ============================================================

def benchmark_device(
    host,
    device,
    phase,
    load_fraction,
    iterations,
    rounds,
    quotas=None
):

    print(
        "\n[设备测试] {} | 阶段: {}".format(device, phase),
        flush=True
    )

    quota = quotas[device] if quotas is not None else cpu_quota_cores(host)
    device_quotas = quotas if quotas is not None else {**CPU_QUOTAS, device: quota}
    background_cpu, background_quota = measure_cpu(host, device, duration=10, quota=quota)

    print(
        "背景CPU: {} | 配额使用率: {}".format(
            round(background_cpu, 3)
            if background_cpu is not None else "N/A",
            round(background_quota, 3)
            if background_quota is not None else "N/A"
        ),
        flush=True
    )

    cpu_before = read_cpu_ns(host)
    start_time = time.perf_counter()

    process = host.popen([
        "python3",
        "-c",
        BENCH_CODE,
        str(iterations),
        str(rounds),
        str(load_fraction),
        device,
        "--quotas",
        json.dumps(device_quotas)
    ])

    stdout, stderr = process.communicate()

    elapsed = time.perf_counter() - start_time
    cpu_after = read_cpu_ns(host)

    if process.returncode != 0:
        raise RuntimeError(
            "{} 测试失败: {}".format(
                device,
                stderr.decode(errors="ignore")
            )
        )

    try:
        results = json.loads(stdout.decode().strip())
    except Exception:
        raise RuntimeError(
            "{} 数据解析失败: {}".format(
                device,
                stdout.decode(errors="ignore")
            )
        )

    if (
        cpu_before is not None
        and cpu_after is not None
        and cpu_after >= cpu_before
        and elapsed > 0
    ):
        cpu_during = (
            (cpu_after - cpu_before) / (elapsed * 1e9) * 100
        )
        quota_during = cpu_during / quota
    else:
        cpu_during = None
        quota_during = None

    rows = []

    for item in results:

        row = {
            "phase": phase,
            "load_target_pct": load_fraction * 100,
            "device": device,
            "cpu_quota_cores": quota,
            "operation": item["operation"],

            "avg_latency_us": item["avg_latency_us"],
            "std_latency_us": item["std_latency_us"],
            "throughput_ops_sec": item["throughput_ops_sec"],

            "auth_latency_us": item["auth_latency_us"],
            "agreement_latency_us": item["agreement_latency_us"],
            "derivation_latency_us": item["derivation_latency_us"],
            "distribution_latency_us": item["distribution_latency_us"],
            "membership_latency_us": item["membership_latency_us"],

            "communication_bytes": item["communication_bytes"],
            "message_count": item["message_count"],

            "background_cpu_pct": background_cpu,
            "background_quota_pct": background_quota,
            "benchmark_cpu_pct": cpu_during,
            "benchmark_quota_pct": quota_during
        }

        rows.append(row)

        print(
            "{} | 延迟 {:.3f} us | 标准差 {:.3f} us | "
            "吞吐量 {:.2f} ops/s | 消息 {} | 字节 {}".format(
                item["operation"],
                item["avg_latency_us"],
                item["std_latency_us"],
                item["throughput_ops_sec"],
                item["message_count"],
                item["communication_bytes"]
            ),
            flush=True
        )

    return rows


# ============================================================
# 主实验
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="RA-DHKM v4.1 完整密钥管理协议性能实验"
    )

    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--settle", type=int, default=5)
    parser.add_argument("--verify", action="store_true", help="执行进程内密钥管理功能检查。")

    parser.add_argument(
        "--output",
        default="iot_dynamic_key_benchmark_v4_1.csv"
    )

    args = parser.parse_args()

    if args.verify:
        result = subprocess.run([sys.executable, "-B", "-c", BENCH_CODE, "1", "1", "0", "sensor1",
                                 "verify"], check=False)
        raise SystemExit(result.returncode)

    if args.iterations <= 0 or args.rounds <= 0:
        parser.error("iterations 和 rounds 必须大于0")

    net = None
    all_rows = []

    try:

        print("=" * 65)
        print("RA-DHKM v4.1 完整协议性能实验")
        print("=" * 65)

        net = Mininet(
            topo=IoTTopo(),
            host=CPULimitedHost,
            link=TCLink,
            switch=OVSBridge,
            controller=None,
            autoSetMacs=True,
            autoStaticArp=True
        )

        net.start()
        quotas = {device: cpu_quota_cores(net.get(device)) for device in DEVICES}

        print("[成功] Mininet拓扑启动完成")

        for phase_index, (phase, fraction) in enumerate(PHASES, 1):

            print("\n" + "=" * 65)

            print(
                "[阶段 {}/{}] {} | 目标配额负载: {}%".format(
                    phase_index,
                    len(PHASES),
                    phase,
                    fraction * 100
                )
            )

            print("=" * 65)

            workers = start_phase_workload(net, fraction, quotas)

            try:

                print("[等待] 背景负载稳定...")
                time.sleep(args.settle)

                for device in DEVICES:

                    rows = benchmark_device(
                        host=net.get(device),
                        device=device,
                        phase=phase,
                        load_fraction=fraction,
                        iterations=args.iterations,
                        rounds=args.rounds,
                        quotas=quotas
                    )

                    all_rows.extend(rows)

            finally:
                stop_phase_workload(workers)

            print("[完成] {} 阶段结束".format(phase))

        fieldnames = [
            "phase",
            "load_target_pct",
            "device",
            "cpu_quota_cores",
            "operation",

            "avg_latency_us",
            "std_latency_us",
            "throughput_ops_sec",

            "auth_latency_us",
            "agreement_latency_us",
            "derivation_latency_us",
            "distribution_latency_us",
            "membership_latency_us",

            "communication_bytes",
            "message_count",

            "background_cpu_pct",
            "background_quota_pct",
            "benchmark_cpu_pct",
            "benchmark_quota_pct"
        ]

        with open(
            args.output,
            "w",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)

        print("\n" + "=" * 65)
        print("[实验完成]")
        print("记录数:", len(all_rows))
        print("预期记录数:", len(PHASES) * len(DEVICES) * 4)
        print("CSV文件:", args.output)
        print("=" * 65)

    finally:

        if net is not None:
            print("[清理] 关闭Mininet...")
            net.stop()


if __name__ == "__main__":
    main()
