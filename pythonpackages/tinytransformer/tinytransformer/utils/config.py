from pathlib import Path


class Config:
    @classmethod
    def nesmdb(cls) -> Path:
        return cls.data() / "midi" / "nesmdb"

    @classmethod
    def data(cls) -> Path:
        return cls.appdata() / "data"

    @classmethod
    def appdata(cls) -> Path:
        return Path.home() / "AppData" / "Local" / cls.name()

    @classmethod
    def name(cls) -> str:
        return "TinyTransformer"
