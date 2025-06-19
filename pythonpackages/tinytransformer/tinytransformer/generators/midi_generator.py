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
        """Generates a sequence of MIDI tokens based on the input prompt."""
        self.model.eval()  # Set the model to evaluation mode
        inputs: List[int] = list(self._tokenize(prompt))  # Tokenize the input prompt
        # Convert the tokenized input to a tensor and add a batch dimension
        ids: torch.Tensor = torch.tensor(inputs, dtype=torch.long, device=self.device).unsqueeze(0)
        for _ in range(max_length):
            with torch.no_grad():
                outputs: torch.Tensor = self.model(ids)  # Forward pass through the model
                logits = outputs[:, -1, :]  # Get the logits for the last token
                logits = logits / (temperature + 1e-6)  # Apply temperature scaling
                probabilities: torch.Tensor = torch.softmax(
                    logits, dim=-1
                )  # Convert logits to probabilities
                predicted: torch.types.Number = torch.multinomial(
                    probabilities, num_samples=1
                ).item()  # Sample from the distribution
            ids = torch.cat(
                [ids, torch.tensor([[predicted]], device=self.device)], dim=1
            )  # Append the predicted token to the input sequence
        generated: List[
            int
        ] = ids.squeeze().tolist()  # Convert the tensor back to a list of integers
        sequences: List[List[int]] = list(
            self._split_by_sequence(generated)
        )  # Split the generated sequence into individual sequences
        for i in range(len(sequences)):
            # Filter out unwanted characters from each sequence
            sequences[i] = list(self._filter(sequences[i]))
        return self.tokenizer.decode(
            sequences
        )  # Decode the sequences back to a Score object for MIDI playback

    def _tokenize(self, prompt: str) -> Iterator[int]:
        """Tokenizes the input prompt into a sequence of integers based on the tokenizer's vocabulary."""
        for char in prompt.upper():
            _char: str = f"{char}_None"
            if _char in self.tokenizer.vocab:
                yield self.tokenizer.vocab[_char]

    def _split_by_sequence(self, sequence: List[int]) -> Iterator[List[int]]:
        """Splits a sequence of tokens into individual sequences based on the beginning of sequence token.
        This is needed to support multi-channel / polyphonic music."""
        start: int = 0
        for i, token in enumerate(sequence):
            if token == self.tokenizer.vocab[f"{BEGINNING_OF_SEQUENCE}_None"]:
                if i > start:
                    yield sequence[start:i]
                start = i + 1
        if start < len(sequence):
            yield sequence[start:]

    def _filter(self, sequence: List[int]) -> Iterator[int]:
        """Filters out unwanted characters from the sequence."""
        for token in sequence:
            text: str = self.inverted[token].split("_")[0]
            if text not in CHARACTERS:
                yield token
