#!/usr/bin/env python3
"""Tiny UDP echo responder inside the victim netns (v2 background UDP flows).

    python3 udp_echo.py 10.200.0.2 9999
"""
import socket
import sys

host = sys.argv[1] if len(sys.argv) > 1 else "10.200.0.2"
port = int(sys.argv[2]) if len(sys.argv) > 2 else 9999
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind((host, port))
while True:
    try:
        data, addr = s.recvfrom(2048)
        s.sendto(b"echo:" + data[:512], addr)
    except Exception:
        continue
