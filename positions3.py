"""Exploratory replication of the frozen 0.5B follow-up on Qwen2.5-3B."""
import hashlib
from pathlib import Path
import sys

import positions
import runtime
from scale import MODEL, REV, SHARDS


if __name__=="__main__":
    runtime.MODEL,runtime.REV=MODEL,REV
    if "--local" in sys.argv:
        folder=Path(sys.argv[sys.argv.index("--local")+1])
        for filename,expected in SHARDS.items():
            with (folder/filename).open("rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=expected:
                    raise ValueError(filename)
    positions.main()
