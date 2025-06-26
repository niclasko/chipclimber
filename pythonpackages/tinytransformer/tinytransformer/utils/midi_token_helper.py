from typing import Iterator, List

from miditok import MusicTokenizer, TokSequence
from tinytransformer.tokenizers.midi_tokenizer import BEGINNING_OF_SEQUENCE


class MidiTokenHelper:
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
