from pathlib import Path
from typing import List, Optional


class FilesCopier:
    @classmethod
    def copy(cls, source: Path, target: Path, files: Optional[List[str]] = None) -> None:
        if files is None:
            return
        target.mkdir(parents=True, exist_ok=True)
        for file in files:
            _source: Path = source / file
            if _source.exists():
                _target: Path = target / file
                if not _target.exists():
                    _target.write_bytes(_source.read_bytes())
