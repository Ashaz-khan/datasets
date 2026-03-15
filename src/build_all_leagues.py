import pandas as pd
from pathlib import Path
from functools import reduce

RAW = Path("data/raw")
PROCESSED = Path("data/processed")

LEAGUES = {
    "Premleg_23_24": "premier_league_ml_dataset.csv",
    "laliga2023_34": "laliga_ml_dataset.csv",
    "SerieA23_24": "serie_a_ml_dataset.csv",
    "bundesliga23_24": "bundesliga_ml_dataset.csv",
    "ligue123_24": "ligue1_ml_dataset.csv",
}

def build_league_dataset(folder: Path) -> pd.DataFrame:
    ratings = pd.read_csv(folder / "player_player_ratings.csv")
    ratings = ratings[["Player", "Team", "FotMob Rating", "Minutes", "Matches"]]
    ratings = ratings.rename(columns={
        "FotMob Rating": "rating",
        "Minutes": "minutes",
        "Matches": "matches"
    })

    assists = pd.read_csv(folder / "player_top_assists.csv")
    assists = assists[["Player", "Team", "Assists"]]
    assists = assists.rename(columns={"Assists": "assists"})

    shots = pd.read_csv(folder / "player_total_scoring_attempts.csv")
    shots = shots[["Player", "Team", "Shots per 90"]]
    shots = shots.rename(columns={"Shots per 90": "shots_per90"})

    xg = pd.read_csv(folder / "player_expected_goals_per_90.csv")
    xg = xg[["Player", "Team", "Expected Goals per 90", "Goals per 90"]]
    xg = xg.rename(columns={
        "Expected Goals per 90": "xg_per90",
        "Goals per 90": "goals_per90"
    })

    interceptions = pd.read_csv(folder / "player_interceptions.csv")
    interceptions = interceptions[["Player", "Team", "Interceptions per 90", "Total Interceptions"]]
    interceptions = interceptions.rename(columns={
        "Interceptions per 90": "interceptions_per90",
        "Total Interceptions": "total_interceptions"
    })

    tackles = pd.read_csv(folder / "player_tackles_won.csv")
    tackles = tackles[["Player", "Team", "Tackles per 90", "Tackle Success Rate (%)"]]
    tackles = tackles.rename(columns={
        "Tackles per 90": "tackles_per90",
        "Tackle Success Rate (%)": "tackle_success_rate"
    })

    fouls = pd.read_csv(folder / "player_fouls_committed.csv")
    fouls = fouls[["Player", "Team", "Fouls Committed per 90", "Yellow Cards"]]
    fouls = fouls.rename(columns={
        "Fouls Committed per 90": "fouls_per90",
        "Yellow Cards": "yellow_cards"
    })

    dfs = [ratings, assists, shots, xg, interceptions, tackles, fouls]

    dataset = reduce(
        lambda left, right: pd.merge(left, right, on=["Player", "Team"], how="inner"),
        dfs
    )

    dataset = dataset.dropna()
    dataset = dataset[dataset["minutes"] >= 300]

    return dataset

def main():
    all_datasets = []

    for folder_name, output_name in LEAGUES.items():
        folder = RAW / folder_name
        df = build_league_dataset(folder)

        df["league"] = folder_name

        output_path = PROCESSED / output_name
        df.to_csv(output_path, index=False)

        print(f"{folder_name}: {df.shape} saved to {output_path}")
        all_datasets.append(df)

    combined = pd.concat(all_datasets, ignore_index=True)
    combined.to_csv(PROCESSED / "combined_ml_dataset.csv", index=False)

    print("\nCombined dataset shape:", combined.shape)
    print("Saved to data/processed/combined_ml_dataset.csv")

if __name__ == "__main__":
    main()