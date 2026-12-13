import ssl
import urllib.request
from pathlib import Path

import certifi

ctx = ssl.create_default_context(cafile=certifi.where())

BASE = "https://raw.githubusercontent.com/encode/httpx/master/docs/"
FILES = [
    ("quickstart.md", "quickstart.md"),
    ("async.md", "async.md"),
    ("exceptions.md", "exceptions.md"),
    ("http2.md", "http2.md"),
    ("advanced/timeouts.md", "advanced_timeouts.md"),
    ("advanced/authentication.md", "advanced_authentication.md"),
    ("advanced/clients.md", "advanced_clients.md"),
    ("advanced/proxies.md", "advanced_proxies.md"),
    ("advanced/ssl.md", "advanced_ssl.md"),
    ("advanced/resource-limits.md", "advanced_resource-limits.md"),
]

out = Path("data")
out.mkdir(exist_ok=True)
for repo_path, name in FILES:
    data = urllib.request.urlopen(BASE + repo_path, context=ctx).read()
    (out / name).write_bytes(data)
    print(f"saved {name} ({len(data)} bytes)")