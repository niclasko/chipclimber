import tarfile
import tempfile
from enum import Enum
from http.client import HTTPResponse
from io import BytesIO
from pathlib import Path
from urllib import request
from zipfile import ZipFile

DATASET_URL: str = "https://drive.usercontent.google.com/download?id=1w2uo1Cmio4gz6nGUhZOtzF54kPkoKyo7&export=download&authuser=0"
FILE_NAME: str = "_zip_loader_file"
EXTRACT_DIR: str = "nesmdb"
OUTPUT: Path = Path(__file__).parents[4] / "data" / "midi" / EXTRACT_DIR


class ZipType(Enum):
    TARGZ = "tar.gz"
    ZIP = "zip"


class ZipLoader:
    def __init__(
        self, url: str = DATASET_URL, file: str = FILE_NAME, output: Path = OUTPUT
    ) -> None:
        self.url: str = url
        self.file: str = file
        self.output: Path = output

    def load(self) -> None:
        downloaded: Path = self._download()
        data: bytes = downloaded.read_bytes()
        _type: ZipType = self._type(data)
        if _type == ZipType.ZIP:
            self._extract_zip(data)
        elif _type == ZipType.TARGZ:
            self._extract_targz(data)
        else:
            raise ValueError(f"Unknown zip type: {_type}")

    def _download(self) -> Path:
        tmp: Path = Path(tempfile.gettempdir()) / self.file
        if tmp.exists():
            return tmp
        response: HTTPResponse = request.urlopen(DATASET_URL)
        if response.status != 200:
            raise Exception(f"Failed to download dataset: {response.status} {response.reason}")
        tmp.write_bytes(response.read())
        return tmp

    @classmethod
    def _type(cls, data: bytes) -> ZipType:
        if data.startswith(b"\x1f\x8b"):
            return ZipType.TARGZ
        elif data.startswith(b"PK\x03\x04"):
            return ZipType.ZIP
        else:
            raise ValueError("Unknown zip type")

    def _extract_zip(self, data: bytes) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        if any(self.output.iterdir()):
            return
        zip: ZipFile = ZipFile(data, "r")
        zip.extractall(self.output)

    def _extract_targz(self, data: bytes) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        if any(self.output.iterdir()):
            return
        tar: tarfile.TarFile = tarfile.open(fileobj=BytesIO(data), mode="r:gz")
        tar.extractall(self.output)
