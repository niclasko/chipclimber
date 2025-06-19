from pathlib import Path
from typing import Iterator, List, Tuple

import torch
from miditok import MusicTokenizer, TokSequence
from tinytransformer.tokenizers.midi_tokenizer import BEGINNING_OF_SEQUENCE, CHARACTERS
from torch.utils.data import Dataset


class MIDITokenDataset(Dataset):
    def __init__(self, tokenizer: MusicTokenizer, tokenized: Path, max_len: int = 200) -> None:
        self.max_len = max_len
        self.samples: List[Tuple[List[int], List[int]]] = list(
            self._create_samples(tokenized, tokenizer)
        )

    def _create_samples(
        self, tokenized: Path, tokenizer: MusicTokenizer
    ) -> Iterator[Tuple[List[int], List[int]]]:
        """Creates training samples from tokenized MIDI files."""
        for path in tokenized.glob("*.json"):
            data: List[TokSequence] = tokenizer.load_tokens(path)  # Load tokenized midi data
            flattened: List[int] = list(
                self.flatten(data, tokenizer)
            )  # Flatten the midi data into a list of token indices
            flattened = list(
                self._add_name(path, tokenizer, flattened)
            )  # Add the name of the MIDI file as a sequence of token indices
            for i in range(0, len(flattened) - self.max_len):
                # Create training samples of fixed length
                # x is the input sequence and y is the target sequence
                # y is offset by one token to predict the next token in the sequence
                x = flattened[i : i + self.max_len]
                y = flattened[i + 1 : i + 1 + self.max_len]
                if len(y) == self.max_len:
                    yield (x, y)

    @classmethod
    def flatten(cls, data: List[TokSequence], tokenizer: MusicTokenizer) -> Iterator[int]:
        """Flattens a list of TokSequence objects into a sequence of token indices.
        Each sequence starts with a special token indicating the beginning of the sequence,
        to support multi-channel / polyphonic music.
        """
        for sequence in data:
            yield tokenizer.vocab[f"{BEGINNING_OF_SEQUENCE}_None"]
            for index in sequence.ids:
                yield index

    def _add_name(self, file: Path, tokenizer: MusicTokenizer, indices: List[int]) -> Iterator[int]:
        """Adds the name of the MIDI file as a sequence of token indices at the beginning."""
        for char in file.stem:
            if char in CHARACTERS:
                yield tokenizer.vocab[f"{char}_None"]
        yield from indices

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        return torch.tensor(x), torch.tensor(y)
