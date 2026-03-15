
import pandas as pd
from pathlib import Path

folder = Path("Premleg_23_24")

files_to_check = [
    "player_player_ratings.csv",
    "player_top_assists.csv",
    "player_total_scoring_attempts.csv",
    "player_expected_goals_per_90.csv",
    "player_interceptions.csv",
    "player_tackles_won.csv",
    "player_fouls_committed.csv",
    "player_goals_per_90.csv",
]

for file_name in files_to_check:
    file_path = folder / file_name

    print("\n" + "=" * 60)
    print(f"FILE: {file_name}")

    df = pd.read_csv(file_path)

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print(df.head())