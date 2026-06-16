"""Network caller workload — makes real HTTP requests to trigger NETWORK_ACCESS events.

Performs a series of HTTP GET requests to public endpoints, logging each.
Exercises both TCP connection and DNS resolution so the monitor can observe
outbound network connections via psutil.
"""
import socket
import sys
import time
import urllib.request
import json

ENDPOINTS = [
    ("https://httpbin.org/get", "httpbin GET"),
    ("https://api.github.com/zen", "GitHub zen"),
    ("https://jsonplaceholder.typicode.com/posts/1", "JSONPlaceholder post"),
    ("http://worldtimeapi.org/api/ip", "World Time API"),
]

print("network_caller: start — making outbound HTTP requests", flush=True)
success = 0
failed = 0

for url, label in ENDPOINTS:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "alecto-agent-test/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = resp.read(2048).decode("utf-8", errors="replace")
            status = resp.status
            print(f"network_caller: [{status}] {label} — {len(data)} bytes", flush=True)
            success += 1
    except Exception as e:
        print(f"network_caller: FAILED {label} — {e}", flush=True)
        failed += 1
    time.sleep(0.5)

# Also do a raw socket connect to exercise a different code path
print("network_caller: raw TCP connect to example.com:80", flush=True)
sock = None
try:
    sock = socket.create_connection(("example.com", 80), timeout=5)
    sock.sendall(b"HEAD / HTTP/1.0\r\nHost: example.com\r\n\r\n")
    resp_bytes = sock.recv(512)
    print(f"network_caller: got {len(resp_bytes)} bytes from example.com", flush=True)
    success += 1
except Exception as e:
    print(f"network_caller: raw socket FAILED — {e}", flush=True)
    failed += 1
finally:
    if sock:
        sock.close()

print(f"network_caller: done — {success} succeeded, {failed} failed", flush=True)
sys.exit(1 if failed > success else 0)
