import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from miditok import REMI, MusicTokenizer, TokenizerConfig

BEGINNING_OF_SEQUENCE: str = "BOS"
END_OF_SEQUENCE: str = "EOS"

SPECIAL_TOKENS: List[str] = ["PAD", BEGINNING_OF_SEQUENCE, END_OF_SEQUENCE, "MASK"]
CHARACTERS: List[str] = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

DEFAULT_PARAMS: Dict[str, Any] = {
    "pitch_range": (21, 109),
    "beat_res": {(0, 4): 8, (4, 12): 4},
    "num_velocities": 32,
    "special_tokens": [],
}


class MidiTokenizer:
    def __init__(
        self,
        params: Dict[str, Any] = DEFAULT_PARAMS,
        extra_tokens: List[str] = SPECIAL_TOKENS + CHARACTERS,
        min_file_size_kb: Optional[int] = None,
    ) -> None:
        self.params = params
        self.params["special_tokens"] += extra_tokens
        self.min_file_size_kb = min_file_size_kb

    def tokenize(self, input: Path, output: Path) -> MusicTokenizer:
        config: TokenizerConfig = TokenizerConfig(**self.params)
        tokenizer: REMI = REMI(config)
        filtered: Path = self._filter(input) if self.min_file_size_kb else input
        tokenizer.tokenize_dataset(filtered, output)
        return tokenizer

    def _filter(self, input: Path) -> Path:
        """Filter the input directory to only include files larger than min_file_size_kb."""
        filtered: Path = Path(tempfile.mkdtemp())
        for file in input.glob("*.mid"):
            if file.stat().st_size > self.min_file_size_kb * 1024:
                shutil.copy(file, filtered / file.name)
        return filtered
