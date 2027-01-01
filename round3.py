"""Use the same pinned model as the scale experiment for the rank control."""
import hashlib
from pathlib import Path
import sys

import round_robin
import runtime
from scale import MODEL,REV,SHARDS


if __name__=="__main__":
    runtime.MODEL,runtime.REV=MODEL,REV
    if "--local" in sys.argv:
        folder=Path(sys.argv[sys.argv.index("--local")+1])
        for name,digest in SHARDS.items():
            with (folder/name).open("rb") as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==digest
    round_robin.main()
