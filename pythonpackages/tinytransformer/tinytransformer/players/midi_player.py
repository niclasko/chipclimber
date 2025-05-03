import logging

logger: logging.Logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class MidiPlayer:
    @classmethod
    def play(cls, file: str) -> None:
        pass
