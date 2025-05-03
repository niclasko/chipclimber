from pathlib import Path
from typing import Any, Dict, List

from miditok import REMI, MusicTokenizer, TokenizerConfig

SPECIAL_TOKENS: List[str] = ["PAD", "BOS", "EOS", "MASK"]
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
    ) -> None:
        self.params = params
        self.params["special_tokens"] += extra_tokens

    def tokenize(self, input: Path, output: Path) -> MusicTokenizer:
        config: TokenizerConfig = TokenizerConfig(**self.params)
        tokenizer: REMI = REMI(config)
        tokenizer.tokenize_dataset(input, output)
        return tokenizer
