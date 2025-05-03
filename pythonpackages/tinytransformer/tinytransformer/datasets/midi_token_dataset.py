from pathlib import Path
from typing import Iterator, List, Tuple

import torch
from miditok import MusicTokenizer, TokSequence
from tinytransformer.tokenizers.midi_tokenizer import CHARACTERS
from torch.utils.data import Dataset


class MIDITokenDataset(Dataset):
    def __init__(
        self, tokenizer: MusicTokenizer, tokenized: Path, max_len: int = 200, max_files: int = 5
    ) -> None:
        self.max_len = max_len
        self.max_files = max_files
        self.samples: List[Tuple[List[int], List[int]]] = list(
            self._create_samples(tokenized, tokenizer)
        )

    def _create_samples(
        self, tokenized: Path, tokenizer: MusicTokenizer
    ) -> Iterator[Tuple[List[int], List[int]]]:
        files: int = 0
        for path in tokenized.glob("*.json"):
            if files >= self.max_files:
                break
            files += 1
            data: List[TokSequence] = tokenizer.load_tokens(path)
            flattened: List[int] = list(self._flatten(data))
            flattened = list(self._add_name(path, tokenizer, flattened))
            for i in range(0, len(flattened) - self.max_len):
                x = flattened[i : i + self.max_len]
                y = flattened[i + 1 : i + 1 + self.max_len]
                if len(y) == self.max_len:
                    yield (x, y)

    def _flatten(self, data: List[TokSequence]) -> Iterator[int]:
        for sequence in data:
            for index in sequence.ids:
                yield index

    def _add_name(self, file: Path, tokenizer: MusicTokenizer, indices: List[int]) -> Iterator[int]:
        for char in file.stem:
            if char in CHARACTERS:
                yield tokenizer.vocab[f"{char}_None"]
        yield from indices

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        return torch.tensor(x), torch.tensor(y)
