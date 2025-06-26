import logging
from argparse import ArgumentParser
from pathlib import Path

from miditok import MusicTokenizer
from tinytransformer.datasets.midi_token_dataset import MIDITokenDataset
from tinytransformer.loaders.zip_loader import ZipLoader
from tinytransformer.models.tiny_transformer import TinyTransformer
from tinytransformer.tokenizers.midi_tokenizer import MidiTokenizer
from tinytransformer.trainers.tiny_transformer_trainer import TinyTransformerTrainer
from tinytransformer.utils.config import Config
from torch.utils.data import DataLoader

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

if __name__ == "__main__":
    # Parse command line arguments
    parser: ArgumentParser = ArgumentParser(
        description="Train a TinyTransformer model on NESMDB dataset."
    )
    parser.add_argument(
        "--max_sequence_length",
        type=int,
        default=8192,
        help="Maximum sequence length for the model.",
    )
    parser.add_argument(
        "--embedding_size",
        type=int,
        default=32,
        help="Size of the embedding layer.",
    )
    parser.add_argument(
        "--attention_heads",
        type=int,
        default=4,
        help="Number of attention heads in the transformer model.",
    )
    parser.add_argument(
        "--feedforward_dim",
        type=int,
        default=64,
        help="Dimension of the feedforward layer in the transformer model.",
    )
    parser.add_argument(
        "--num_layers",
        type=int,
        default=4,
        help="Number of layers in the transformer model.",
    )
    parser.add_argument(
        "--training_epochs",
        type=int,
        default=10,
        help="Number of epochs to train the model.",
    )

    # Load NESMDB datasets
    logger.info("Loading NESMDB datasets...")
    zip: ZipLoader = ZipLoader()
    zip.load()

    # Data paths
    logger.info("Setting up data paths...")
    train: Path = Config.nesmdb() / "nesmdb_midi" / "train"
    tokenized: Path = Config.nesmdb() / "nesmdb_midi" / "tokenized"

    # Tokenize the MIDI files
    logger.info("Tokenizing MIDI files...")
    midi: MidiTokenizer = MidiTokenizer()
    tokenizer: MusicTokenizer = midi.tokenize(train, tokenized)

    # Create a training dataset
    logger.info("Creating training dataset...")
    dataset: MIDITokenDataset = MIDITokenDataset(
        tokenizer=tokenizer,
        tokenized=tokenized,
        max_len=parser.parse_args().max_sequence_length,
    )
    dataloader: DataLoader = DataLoader(dataset, batch_size=32, shuffle=True)

    # Train the model
    logger.info("Training the TinyTransformer model...")
    output: str = str(Config.data() / "models")
    trainer: TinyTransformerTrainer = TinyTransformerTrainer(
        vocab_size=tokenizer.vocab_size,
        d_model=parser.parse_args().embedding_size,
        max_len=dataset.max_len,
        num_heads=parser.parse_args().attention_heads,
        dim_ff=parser.parse_args().feedforward_dim,
        num_layers=parser.parse_args().num_layers,
        epochs=parser.parse_args().training_epochs,
        output=output,
    )
    model: TinyTransformer = trainer.train(dataloader)
