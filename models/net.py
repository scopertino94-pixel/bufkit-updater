"""Downloads over connections that stay open. Standard library only."""
from __future__ import annotations

import http.client
import threading

_local = threading.local()


def get(host, path, method="GET", headers=None, timeout=20):
    """One request over this thread's open connection -> (status, body). Servers
    throttle new connections, so opening one per file is about 10x slower."""
    conns = _local.__dict__.setdefault("conns", {})
    c = conns.get(host)
    if c is None:
        c = conns[host] = http.client.HTTPSConnection(host, timeout=timeout)
    try:
        c.request(method, path, headers={"User-Agent": "python", **(headers or {})})
        r = c.getresponse()
        return r.status, r.read()
    except Exception:
        conns.pop(host).close()
        raise
