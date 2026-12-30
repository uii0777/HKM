import os
import re
import csv
import time
import argparse
from datetime import datetime

from mininet.net import Mininet
from mininet.node import CPULimitedHost, OVSBridge
from mininet.link import TCLink
from mininet.log import setLogLevel, info

from iot_topology import IoTTopo


# ==================================================
# 1. 设备配置
# ==================================================

DEVICE_CONFIG = {
    "sensor1": {
        "cpu_quota": 0.10,
        "bandwidth": 2,
        "delay": 30,
        "loss": 1.0
    },
    "sensor2": {
        "cpu_quota": 0.10,
        "bandwidth": 2,
        "delay": 30,
        "loss": 1.0
    },
    "camera1": {
        "cpu_quota": 0.25,
        "bandwidth": 10,
        "delay": 10,
        "loss": 0.5
    },
    "camera2": {
        "cpu_quota": 0.25,
        "bandwidth": 10,
        "delay": 10,
        "loss": 0.5
    },
    "gateway1": {
        "cpu_quota": 0.50,
        "bandwidth": 50,
        "delay": 2,
        "loss": 0.1
    },
    "gateway2": {
        "cpu_quota": 0.50,
        "bandwidth": 50,
        "delay": 2,
        "loss": 0.1
    }
}


# ==================================================
# 2. 获取节点 cgroup 路径
# ==================================================

def get_cgroup_paths(pid):
    result = {
        "cpuacct": None,
        "cpu": None,
        "memory": None,
        "v2": None
    }

    try:
        with open(f"/proc/{pid}/cgroup", "r") as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split(":")
            if len(parts) != 3:
                continue
            hierarchy, controllers, path = parts

            if hierarchy == "0" and controllers == "":
                result["v2"] = os.path.normpath("/sys/fs/cgroup" + path)

            controller_list = controllers.split(",")
            if "cpuacct" in controller_list:
                result["cpuacct"] = os.path.normpath(
                    "/sys/fs/cgroup/cpuacct" + path
                )
            if "cpu" in controller_list:
                result["cpu"] = os.path.normpath(
                    "/sys/fs/cgroup/cpu" + path
                )
            if "memory" in controller_list:
                result["memory"] = os.path.normpath(
                    "/sys/fs/cgroup/memory" + path
                )
    except Exception:
        pass

    return result


# ==================================================
# 3. 获取 CPU 统计
# ==================================================

def get_cpu_usage(host):
    paths = get_cgroup_paths(host.pid)
    cpu_ns = None
    quota = None
    period = None

    # 优先读取 cgroup v1 cpuacct
    cpuacct_path = paths["cpuacct"]
    if cpuacct_path:
        filename = os.path.join(cpuacct_path, "cpuacct.usage")
        try:
            with open(filename, "r") as f:
                cpu_ns = int(f.read().strip())
        except Exception:
            pass

    # 尝试读取 cgroup v2 CPU 使用量
    if cpu_ns is None and paths["v2"]:
        filename = os.path.join(paths["v2"], "cpu.stat")
        try:
            with open(filename, "r") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) == 2 and parts[0] == "usage_usec":
                        cpu_ns = int(parts[1]) * 1000
        except Exception:
            pass

    # 读取 v1 CPU 配额
    cpu_path = paths["cpu"]
    if cpu_path:
        try:
            with open(os.path.join(cpu_path, "cpu.cfs_quota_us"), "r") as f:
                quota = int(f.read().strip())
            with open(os.path.join(cpu_path, "cpu.cfs_period_us"), "r") as f:
                period = int(f.read().strip())
        except Exception:
            pass

    # 尝试读取 v2 CPU 配额
    if quota is None and paths["v2"]:
        try:
            with open(os.path.join(paths["v2"], "cpu.max"), "r") as f:
                parts = f.read().split()
                if parts[0] != "max":
                    quota = int(parts[0])
                    period = int(parts[1])
        except Exception:
            pass

    quota_cores = None
    if quota is not None and period and quota > 0:
        quota_cores = quota / period

    return cpu_ns, quota_cores


# ==================================================
# 4. 获取内存统计
# ==================================================

def get_memory_usage(host):
    paths = get_cgroup_paths(host.pid)

    # 优先读取 v1 memory
    if paths["memory"]:
        filename = os.path.join(paths["memory"], "memory.usage_in_bytes")
        try:
            with open(filename, "r") as f:
                return int(f.read().strip()) / 1024 / 1024
        except Exception:
            pass

    # 尝试读取 v2 memory.current
    if paths["v2"]:
        filename = os.path.join(paths["v2"], "memory.current")
        try:
            with open(filename, "r") as f:
                return int(f.read().strip()) / 1024 / 1024
        except Exception:
            pass

    # 如果 cgroup 内存统计不可用，返回 None
    return None


# ==================================================
# 5. 获取网卡流量
# ==================================================

def get_network_bytes(host):
    interface = "eth0"
    tx_file = f"/sys/class/net/{interface}/statistics/tx_bytes"
    rx_file = f"/sys/class/net/{interface}/statistics/rx_bytes"

    try:
        tx = host.cmd("cat " + tx_file).strip()
        rx = host.cmd("cat " + rx_file).strip()

        if tx.isdigit() and rx.isdigit():
            return int(tx), int(rx)
    except Exception:
        pass
    return None, None



# ==================================================
# 6. 获取 Ping 网络指标
# ==================================================

def get_ping_stats(host, target_ip):
    output = host.cmd("ping -n -c 3 -W 1 " + target_ip)

    loss = None
    avg_delay = None
    jitter = None

    loss_match = re.search(r"([\d.]+)%\s*packet loss", output)
    if loss_match:
        loss = float(loss_match.group(1))

    rtt_match = re.search(
        r"(?:rtt|round-trip).*?=\s*"
        r"([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+)\s*ms",
        output
    )
    if rtt_match:
        avg_delay = float(rtt_match.group(2))
        jitter = float(rtt_match.group(4))

    return avg_delay, loss, jitter


# ==================================================
# 7. CSV 文件配置
# ==================================================

CSV_FILE = "resource_data.csv"

FIELDS = [
    "timestamp",
    "device",
    "cpu_usage_pct",
    "cpu_quota_usage_pct",
    "cpu_quota_cores",
    "memory_usage_mb",
    "tx_rate_mbps",
    "rx_rate_mbps",
    "ping_avg_ms",
    "ping_loss_pct",
    "ping_mdev_ms",
    "configured_cpu_quota",
    "configured_bandwidth_mbps",
    "configured_delay_ms",
    "configured_loss_pct"
]


# ==================================================
# 8. 主采集程序
# ==================================================

def monitor(duration=120, interval=5):
    setLogLevel("info")

    topo = IoTTopo()
    net = Mininet(
        topo=topo,
        host=CPULimitedHost,
        link=TCLink,
        switch=OVSBridge,
        controller=None,
        autoSetMacs=True,
        autoStaticArp=True
    )

    try:
        info("\n*** Starting IoT network ***\n")
        net.start()

        # 获取 KMS IP
        kms_ip = net.get("kms").IP()
        info("\n*** KMS IP: %s ***\n" % kms_ip)

        # 连通性检查
        info("\n*** Checking connectivity ***\n")
        net.pingAll()

        devices = list(DEVICE_CONFIG.keys())

        # 初始化每个设备的历史统计
        previous = {}
        for name in devices:
            host = net.get(name)
            cpu_ns, quota_cores = get_cpu_usage(host)
            tx, rx = get_network_bytes(host)
            previous[name] = {
                "time": time.time(),
                "cpu_ns": cpu_ns,
                "tx": tx,
                "rx": rx
            }

        # 打印资源读取情况
        print("\n========== RESOURCE CHECK ==========")
        for name in devices:
            host = net.get(name)
            cpu_ns, quota = get_cpu_usage(host)
            memory = get_memory_usage(host)
            tx, rx = get_network_bytes(host)
            print(
                name,
                "| PID:", host.pid,
                "| CPU:", "OK" if cpu_ns is not None else "N/A",
                "| Memory:", "OK" if memory is not None else "N/A",
                "| Network:", "OK" if tx is not None else "N/A",
                "| Quota cores:", quota
            )
        print("====================================\n")

        # 创建 CSV
        with open(CSV_FILE, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()

            start_time = time.time()
            round_id = 0

            info("\n*** Starting resource monitoring ***\n")

            while time.time() - start_time < duration:
                round_id += 1
                info("\n*** Monitoring round %d ***\n" % round_id)

                for name in devices:
                    host = net.get(name)
                    config = DEVICE_CONFIG[name]
                    now = time.time()

                    # CPU
                    cpu_ns, quota_cores = get_cpu_usage(host)
                    old = previous[name]
                    elapsed = max(now - old["time"], 0.001)

                    cpu_usage_pct = None
                    cpu_quota_usage_pct = None

                    if cpu_ns is not None and old["cpu_ns"] is not None:
                        cpu_usage_pct = max(
                            0,
                            (cpu_ns - old["cpu_ns"])
                            / (elapsed * 1_000_000_000)
                            * 100
                        )
                        if quota_cores and quota_cores > 0:
                            cpu_quota_usage_pct = (
                                cpu_usage_pct
                                / (quota_cores * 100)
                                * 100
                            )

                    # Memory
                    memory = get_memory_usage(host)

                    # Network
                    tx, rx = get_network_bytes(host)
                    tx_rate = None
                    rx_rate = None

                    if tx is not None and old["tx"] is not None:
                        tx_rate = max(
                            0,
                            (tx - old["tx"]) * 8 / elapsed / 1_000_000
                        )
                    if rx is not None and old["rx"] is not None:
                        rx_rate = max(
                            0,
                            (rx - old["rx"]) * 8 / elapsed / 1_000_000
                        )

                    # Ping
                    avg_delay, ping_loss, jitter = get_ping_stats(host, kms_ip)

                    # 更新历史数据
                    previous[name] = {
                        "time": now,
                        "cpu_ns": cpu_ns,
                        "tx": tx,
                        "rx": rx
                    }

                    # 保存结果
                    row = {
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "device": name,
                        "cpu_usage_pct": cpu_usage_pct,
                        "cpu_quota_usage_pct": cpu_quota_usage_pct,
                        "cpu_quota_cores": quota_cores,
                        "memory_usage_mb": memory,
                        "tx_rate_mbps": tx_rate,
                        "rx_rate_mbps": rx_rate,
                        "ping_avg_ms": avg_delay,
                        "ping_loss_pct": ping_loss,
                        "ping_mdev_ms": jitter,
                        "configured_cpu_quota": config["cpu_quota"],
                        "configured_bandwidth_mbps": config["bandwidth"],
                        "configured_delay_ms": config["delay"],
                        "configured_loss_pct": config["loss"]
                    }

                    writer.writerow(row)
                    file.flush()

                    def show(value):
                        if value is None:
                            return "N/A"
                        return round(value, 3)

                    info(
                        "%s | CPU=%s%% | CPU-quota=%s%% "
                        "| Memory=%s MB | TX=%s Mbps "
                        "| RX=%s Mbps | RTT=%s ms "
                        "| Loss=%s%% | Jitter=%s ms\n"
                        % (
                            name,
                            show(cpu_usage_pct),
                            show(cpu_quota_usage_pct),
                            show(memory),
                            show(tx_rate),
                            show(rx_rate),
                            show(avg_delay),
                            show(ping_loss),
                            show(jitter)
                        )
                    )

                # 等待下一轮
                time.sleep(interval)

        info("\n*** Monitoring finished ***\n")
        info("\n*** CSV saved: %s ***\n" % os.path.abspath(CSV_FILE))
    finally:
        info("\n*** Stopping Mininet network ***\n")
        net.stop()


# ==================================================
# 9. 程序入口
# ==================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=int, default=120)
    parser.add_argument("--interval", type=int, default=5)
    args = parser.parse_args()

    monitor(duration=args.duration, interval=args.interval)
