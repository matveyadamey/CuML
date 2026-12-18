"""Keep the original fit authorization private; reports need no authorization."""
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

# Same permitted environment as the experiment, without exposing local identifiers.
_FIT_ID = '62087bf01bac1e8a978965bc667519a3759607b43c4567134ce01ec0904f2172'


def require_remote(runtime):
    identity = platform.node().casefold() + '\0' + os.path.normcase(os.path.realpath(sys.executable))
    if ((runtime or {}).get('authorized') is not True or sys.prefix == sys.base_prefix
            or hashlib.sha256(identity.encode()).hexdigest() != _FIT_ID):
        raise RuntimeError('Stage4 fitting requires remote authorization')


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def save_json(path, value):
    """Atomic publication; caller owns a new output directory or checkpoint file."""
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
