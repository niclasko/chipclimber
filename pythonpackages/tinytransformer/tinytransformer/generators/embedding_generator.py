from pathlib import Path
from typing import Iterator, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import plotly.express as px
import torch
from miditok import MusicTokenizer, TokSequence
from sklearn.manifold import TSNE
from symusic import Score
from tinytransformer.datasets.midi_token_dataset import MIDITokenDataset
from tinytransformer.models.tiny_transformer import TinyTransformer


class EmbeddingGenerator:
    def __init__(self, tokenizer: MusicTokenizer, model: TinyTransformer) -> None:
        self.tokenizer = tokenizer
        self.model = model
        self.device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def embed(self, path: str, manifold: Optional[TSNE] = None) -> pd.DataFrame:
        """Embeds MIDI files from the given path using the midi sequence's last token's embedding and projects them into a 2D space using t-SNE."""
        paths, files, values = zip(*self._embed(path))
        if len(values) < 2:
            raise ValueError("Not enough files to compute t-SNE")
        embeddings: np.ndarray = np.concatenate(values)
        tsne: TSNE = manifold or TSNE(
            n_components=2, random_state=42, perplexity=min(30, len(embeddings) - 1)
        )
        projection: np.ndarray = (
            tsne.fit_transform(embeddings)
            if not hasattr(tsne, "embedding_")
            else tsne.fit_transform
        )
        projected: pd.DataFrame = pd.DataFrame(projection, columns=["x", "y"], index=files)
        projected["path"] = paths
        return projected

    def _embed(self, paths: Union[str, List[str]]) -> Iterator[Tuple[str, str, np.ndarray]]:
        """Embeds MIDI files from the given path and yields the parent directory, file name, and embedding."""
        self.model.eval()
        with torch.no_grad():
            for path in paths if isinstance(paths, list) else [paths]:
                dir: Path = Path(path)
                if not dir.is_dir():
                    raise ValueError(f"Path {path} is not a directory")
                for file in dir.rglob("*.mid"):
                    sequences: Iterator[TokSequence] = list(self._tokenize(file))
                    ids: List[int] = list(MIDITokenDataset.flatten(sequences, self.tokenizer))
                    if len(ids) == 0:
                        continue
                    truncated: List[int] = ids[: self.model.max_len]
                    input: torch.Tensor = torch.tensor(
                        list(truncated), device=self.device
                    ).unsqueeze(0)
                    embedding: torch.Tensor = self.model.embedding(input)
                    yield file.parent, file.name, embedding.flatten(start_dim=1).cpu().numpy()

    def _tokenize(self, file: str) -> Iterator[TokSequence]:
        score: Score = Score(file)
        tokens: List[int] = self.tokenizer.encode(score)
        return iter(tokens)

    def plot(self, df: pd.DataFrame) -> None:
        fig = px.scatter(
            df,
            x="x",
            y="y",
            hover_name=df.index,
            color="path",
            title="t-SNE Projection of MIDI Embeddings",
        )
        fig.update_traces(marker=dict(size=5))
        fig.show()
