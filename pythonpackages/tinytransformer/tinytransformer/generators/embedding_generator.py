from typing import Iterator, List

import torch
from miditok import MusicTokenizer, TokSequence
from symusic import Score
from tinytransformer.datasets.midi_token_dataset import MIDITokenDataset
from tinytransformer.models.tiny_transformer import TinyTransformer


class EmbeddingGenerator:
    def __init__(self, tokenizer: MusicTokenizer, model: TinyTransformer) -> None:
        self.tokenizer = tokenizer
        self.model = model
        self.device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def embed(self, file: str) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            sequences: Iterator[TokSequence] = list(self._tokenize(file))
            ids: List[int] = list(MIDITokenDataset.flatten(sequences))
            truncated: List[int] = ids[: self.model.max_len]
            input: torch.Tensor = torch.tensor(list(truncated), device=self.device).unsqueeze(0)
            embedding: torch.Tensor = self.model.embedding(input)
            return embedding.flatten(start_dim=1).cpu().numpy()

    def _tokenize(self, file: str) -> Iterator[TokSequence]:
        score: Score = Score(file)
        tokens: List[int] = self.tokenizer.encode(score)
        return iter(tokens)
