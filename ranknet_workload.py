#!/usr/bin/env python3
"""Send scheduled authenticated business requests using the confirmed device key."""

import argparse
import json
import os
import select
import socket
import sys
import threading
import time

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


REQUEST_AAD = b"dynamic-hkm/business/request/v1"
REPLY_AAD = b"dynamic-hkm/business/reply/v1"
PAYLOAD = bytes(123)


def start_business_receiver(ip, get_state):
    listener = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    listener.bind((ip, 0))
    port = listener.getsockname()[1]

    def receive():
        with listener:
            version, inbound, outbound = 0, None, None
            while True:
                packet, sender = listener.recvfrom(1024)
                state = get_state()
                if state["version"] != version:
                    version = state["version"]
                    inbound, outbound = directional_ciphers(bytes.fromhex(state["key"]))
                if inbound is None or len(packet) != 8 + 12 + len(PAYLOAD) + 16:
                    continue
                header, token = packet[:8], packet[8:20]
                if int.from_bytes(header, "big") != version:
                    continue
                try:
                    message = inbound.decrypt(token, packet[20:], REQUEST_AAD + header)
                    if message != PAYLOAD:
                        continue
                    reply = outbound.encrypt(token, b"", REPLY_AAD + header)
                    listener.sendto(header + token + reply, sender)
                except (InvalidTag, OSError):
                    continue

    threading.Thread(target=receive, name="business-receiver", daemon=True).start()
    return port


def directional_ciphers(key):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    material = HKDF(hashes.SHA256(), 64, None, b"dynamic-hkm/business/directional-keys/v1").derive(key)
    return AESGCM(material[:32]), AESGCM(material[32:])


def key_updates():
    pending = b""
    while True:
        chunk = os.read(sys.stdin.fileno(), 4096)
        if not chunk:
            return
        lines = (pending + chunk).split(b"\n")
        pending = lines.pop()
        for line in lines:
            yield json.loads(line)


def run_requests(ip, port, start, window, rate, deadline):
    updates = key_updates()
    state = next(updates)

    def receive_state():
        nonlocal state
        for active in updates:
            state = active

    threading.Thread(target=receive_state, name="business-key-updates", daemon=True).start()
    end = start + window
    sequence, completed, version = 0, 0, None
    pending = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as connection:
        connection.connect((ip, port))
        connection.setblocking(False)
        while True:
            now = time.monotonic()
            pending = {token: item for token, item in pending.items() if item[0] >= now}
            scheduled = start + sequence / rate
            if scheduled < end and scheduled <= now:
                sequence += 1
                expires = scheduled + deadline
                active = state
                if now < min(expires, active["valid_until"]):
                    if version != active["version"]:
                        version = active["version"]
                        header = version.to_bytes(8, "big")
                        outbound, inbound = directional_ciphers(bytes.fromhex(active["key"]))
                    token = os.urandom(12)
                    packet = header + token + outbound.encrypt(token, PAYLOAD, REQUEST_AAD + header)
                    try:
                        connection.send(packet)
                        pending[token] = expires, header, inbound
                    except OSError:
                        pass
            elif scheduled >= end and not pending:
                break

            scheduled = start + sequence / rate
            wake = min(scheduled if scheduled < end else end + deadline, end + deadline)
            if pending:
                wake = min(wake, min(item[0] for item in pending.values()))
            readable, _, _ = select.select([connection], [], [], max(0.0, wake - time.monotonic()))
            if not readable:
                continue
            try:
                reply = connection.recv(1024)
                received = time.monotonic()
            except OSError:
                continue
            token = reply[8:20]
            if len(reply) != 36 or token not in pending:
                continue
            expires, expected_header, cipher = pending[token]
            if received > expires or reply[:8] != expected_header:
                continue
            try:
                cipher.decrypt(token, reply[20:], REPLY_AAD + expected_header)
            except InvalidTag:
                continue
            del pending[token]
            completed += 1
    return {"requests": sequence, "misses": sequence - completed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ip")
    parser.add_argument("port", type=int)
    parser.add_argument("start", type=float)
    parser.add_argument("window", type=float)
    parser.add_argument("rate", type=float)
    parser.add_argument("deadline", type=float)
    print(json.dumps(run_requests(**vars(parser.parse_args()))))


if __name__ == "__main__":
    main()
