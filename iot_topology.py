#!/usr/bin/env python3
"""Mininet topology for the six IoT devices and the KMS."""

from mininet.cli import CLI
from mininet.link import TCLink
from mininet.log import info, setLogLevel
from mininet.net import Mininet
from mininet.node import CPULimitedHost, OVSBridge
from mininet.topo import Topo


class IoTTopo(Topo):
    def build(self):
        switch = self.addSwitch("s1")
        kms = self.addHost("kms", cpu=0.5)
        self.addLink(kms, switch, bw=100, delay="1ms", loss=0, use_htb=True)
        devices = [
            ("sensor1", 0.10, 2, "30ms", 1.0),
            ("sensor2", 0.10, 2, "30ms", 1.0),
            ("camera1", 0.25, 10, "10ms", 0.5),
            ("camera2", 0.25, 10, "10ms", 0.5),
            ("gateway1", 0.50, 50, "2ms", 0.1),
            ("gateway2", 0.50, 50, "2ms", 0.1),
        ]
        for name, cpu, bandwidth, delay, loss in devices:
            host = self.addHost(name, cpu=cpu)
            self.addLink(host, switch, bw=bandwidth, delay=delay, loss=loss,
                         max_queue_size=1000, use_htb=True)


def main():
    setLogLevel("info")
    net = Mininet(topo=IoTTopo(), host=CPULimitedHost, link=TCLink, switch=OVSBridge,
                  controller=None, autoSetMacs=True, autoStaticArp=True, build=False)
    try:
        net.build()
        net.start()
        for host in net.hosts:
            info(f"{host.name}: {host.IP()}\n")
        net.pingAll()
        CLI(net)
    finally:
        net.stop()


if __name__ == "__main__":
    main()
