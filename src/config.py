from dataclasses import dataclass


@dataclass(frozen=True)
class GameConfig:
    name: str
    n_balls: int
    n_drawn: int

    @property
    def single_draw_probability(self) -> float:
        return self.n_drawn / self.n_balls

LOTTO_649 = GameConfig(name="Lotto 6/49", n_balls=49, n_drawn=6)
DATA_FILE = "archive/lotto_649_official_loto_quebec_1982_2025.csv"
