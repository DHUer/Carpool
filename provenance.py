"""Check archived Mac measurements against their original I/O code."""
import hashlib
import json
from pathlib import Path

# Exact source digests at 60c1822, before the Windows port.
MAC_IO = {
    "storage.py": "432302cfdefd90870f16914eca6fc8f1443d0fe5f5c174f290d100470c1cbbfe",
    "lengths.py": "c51a58b9e2580ee83fee69fa2aaa1139353370f51ff633fa5b04911ab49ce569",
    "serve.py": "22bbed891deb43e371d180d359c36dea558a67ef58715c691f413363d13417d2",
    "placement.py": "a718a40e12cc8fe3bcb0b1ae7cd1ba7929a9781dc52174dc8c0bd01067e28963",
}


def verify_source(root, filename, digest):
    path = Path(__file__).with_name(filename)
    if hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return
    meta = json.loads((root / "environment.json").read_text())
    if (meta["device"], meta["os"]) != ("mps", "Darwin") or MAC_IO.get(filename) != digest:
        raise ValueError(f"Unexpected source for {root}: {filename}")
