from typing import Iterator, List

import torch
from miditok import MusicTokenizer
from symusic import Score
from tinytransformer.models.tiny_transformer import TinyTransformer
from tinytransformer.tokenizers.midi_tokenizer import BEGINNING_OF_SEQUENCE, CHARACTERS


class MidiGenerator:
    def __init__(self, tokenizer: MusicTokenizer, model: TinyTransformer) -> None:
        self.tokenizer = tokenizer
        self.inverted: List[str] = list(tokenizer.vocab.keys())
        self.model = model
        self.device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def generate(self, prompt: str, max_length: int = 100, temperature: float = 1.0) -> Score:
        self.model.eval()
        inputs: List[int] = list(self._tokenize(prompt))
        ids: torch.Tensor = torch.tensor(inputs, dtype=torch.long, device=self.device).unsqueeze(0)
        for _ in range(max_length):
            with torch.no_grad():
                logits: torch.Tensor = self.model(ids)
                logits = logits[0, -1] / (temperature + 1e-6)
                probs: torch.Tensor = torch.softmax(logits, dim=-1)
                next: torch.types.Number = torch.multinomial(probs, num_samples=1).item()
            ids = torch.cat([ids, torch.tensor([[next]], device=self.device)], dim=1)
        generated: List[int] = ids.squeeze().tolist()
        sequences: List[List[int]] = list(self._split_by_sequence(generated))
        for i in range(len(sequences)):
            sequences[i] = list(self._filter(sequences[i]))
        return self.tokenizer.decode(sequences)

    def _tokenize(self, prompt: str) -> Iterator[int]:
        for char in prompt.upper():
            _char: str = f"{char}_None"
            if _char in self.tokenizer.vocab:
                yield self.tokenizer.vocab[_char]

    def _split_by_sequence(self, sequence: List[int]) -> Iterator[List[int]]:
        start: int = 0
        for i, token in enumerate(sequence):
            if token == self.tokenizer.vocab[f"{BEGINNING_OF_SEQUENCE}_None"]:
                if i > start:
                    yield sequence[start:i]
                start = i + 1
        if start < len(sequence):
            yield sequence[start:]

    def _filter(self, sequence: List[int]) -> Iterator[int]:
        for token in sequence:
            text: str = self.inverted[token].split("_")[0]
            if text not in CHARACTERS:
                yield token
