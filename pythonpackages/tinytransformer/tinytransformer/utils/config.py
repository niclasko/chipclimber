from pathlib import Path
from typing import List

from platformdirs import user_data_dir

CURATED_NESMDB_FILES: List[str] = [
    "027_Batman_TheVideoGame_05_06Stage3.mid",
    "034_BlasterMaster_00_01Area1.mid",
    "045_Castlevania_01_02VampireKiller.mid",
    "045_Castlevania_03_04WickedChild.mid",
    "058_Contra_02_03JungleBattleStage17.mid",
    "093_DuckTales_06_07TheMoon.mid",
    "117_FinalFantasy_02_03MainTheme.mid",
    "179_JourneytoSilius_02_03Stage1FinalStage.mid",
    "186_KidIcarus_00_01TitleBGM.mid",
    "224_MegaMan_10_11DrWilyStage1.mid",
    "235_Metroid_02_03Brinstar.mid",
    "250_NinjaGaiden_01_02DeterminationFathersMessage.mid",
    "291_ShadowoftheNinja_02_03Stage1.mid",
    "322_SuperMarioBros__00_01RunningAbout.mid",
    "339_Tetris_00_01TitleScreen.mid",
    "339_Tetris_02_03Bradinsky.mid",
    "339_Tetris_03_04Kalinka.mid",
    "339_Tetris_04_05Troika.mid",
    "339_Tetris_06_07Celebration.mid",
    "401_ZeldaII_TheAdventureofLink_01_02OverworldBGM.mid",
]


class Config:
    @classmethod
    def name(cls) -> str:
        return "TinyTransformer"

    @classmethod
    def appdata(cls) -> Path:
        return Path(user_data_dir()) / cls.name()

    @classmethod
    def data(cls) -> Path:
        return cls.appdata() / "data"

    @classmethod
    def nesmdb(cls) -> Path:
        return cls.data() / "midi" / "nesmdb"
