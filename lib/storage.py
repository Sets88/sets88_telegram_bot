"""Files are replaced as a whole, so a crash in the middle of saving can't leave a broken one"""
import json
import os
import tempfile
from typing import Any


PROJECT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def _get_mode(path: str) -> int:
    try:
        return os.stat(path).st_mode & 0o777
    except FileNotFoundError:
        return 0o644


def write_bytes(path: str | os.PathLike, data: bytes) -> None:
    path = os.path.realpath(path)
    directory, name = os.path.split(path)
    os.makedirs(directory, exist_ok=True)

    # The same directory, since a file can't be moved atomically between file systems
    fd, temp_path = tempfile.mkstemp(prefix=f'.{name}.', suffix='.tmp', dir=directory)
    try:
        with open(fd, 'wb') as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(temp_path, _get_mode(path))
        os.replace(temp_path, path)
    except BaseException:
        os.unlink(temp_path)
        raise


def write_text(path: str | os.PathLike, text: str) -> None:
    write_bytes(path, text.encode('utf-8'))


def write_json(path: str | os.PathLike, data: Any, **kwargs: Any) -> None:
    write_text(path, json.dumps(data, **kwargs))
