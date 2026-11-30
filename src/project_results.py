import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

DATA_DIR.mkdir(exist_ok=True)

class ProjectResults:
    def __init__(self, condition_A: str, condition_B: str) -> None:

        self.condition_A = condition_A
        self.condition_B = condition_B

        self.trials: list[dict] = []

    def add_trial(self, trial_num: int, question_data: list[dict]) -> None:

        trial = {
            "trial": trial_num,
            "questions": question_data
        }

        self.trials.append(trial)

    def save_json(self, file_path: Path) -> None:

        data = {
             "condition_A": self.condition_A,
             "condition_B": self.condition_B,
             "trials": self.trials
        }

        with open(file_path, "w", encoding="utf-8") as file:
                json.dump(data, file, indent=4, ensure_ascii=False)