#!/usr/bin/env python3
"""One UDP request/response probe against the victim netns echo service (v2 background).

    python3 udp_probe.py 10.200.0.2 9999 [payload_len]
"""
import socket
import sys

host = sys.argv[1]
port = int(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 32
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.settimeout(0.6)
try:
    s.sendto(b"u" * max(1, n), (host, port))
    s.recvfrom(2048)
except Exception:
    pass
finally:
    s.close()
