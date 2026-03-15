import pandas as pd
from pathlib import Path
from functools import reduce

folder = Path("Premleg_23_24")

# -------------------------
# Load ratings (TARGET)
# -------------------------
ratings = pd.read_csv(folder / "player_player_ratings.csv")

ratings = ratings[[
    "Player",
    "Team",
    "FotMob Rating",
    "Minutes",
    "Matches"
]]

ratings = ratings.rename(columns={
    "FotMob Rating": "rating",
    "Minutes": "minutes",
    "Matches": "matches"
})

# -------------------------
# Assists
# -------------------------
assists = pd.read_csv(folder / "player_top_assists.csv")

assists = assists[[
    "Player",
    "Team",
    "Assists"
]]

assists = assists.rename(columns={
    "Assists": "assists"
})

# -------------------------
# Shots
# -------------------------
shots = pd.read_csv(folder / "player_total_scoring_attempts.csv")

shots = shots[[
    "Player",
    "Team",
    "Shots per 90"
]]

shots = shots.rename(columns={
    "Shots per 90": "shots_per90"
})

# -------------------------
# Expected Goals
# -------------------------
xg = pd.read_csv(folder / "player_expected_goals_per_90.csv")

xg = xg[[
    "Player",
    "Team",
    "Expected Goals per 90",
    "Goals per 90"
]]

xg = xg.rename(columns={
    "Expected Goals per 90": "xg_per90",
    "Goals per 90": "goals_per90"
})

# -------------------------
# Interceptions
# -------------------------
interceptions = pd.read_csv(folder / "player_interceptions.csv")

interceptions = interceptions[[
    "Player",
    "Team",
    "Interceptions per 90",
    "Total Interceptions"
]]

interceptions = interceptions.rename(columns={
    "Interceptions per 90": "interceptions_per90",
    "Total Interceptions": "total_interceptions"
})

# -------------------------
# Tackles
# -------------------------
tackles = pd.read_csv(folder / "player_tackles_won.csv")

tackles = tackles[[
    "Player",
    "Team",
    "Tackles per 90",
    "Tackle Success Rate (%)"
]]

tackles = tackles.rename(columns={
    "Tackles per 90": "tackles_per90",
    "Tackle Success Rate (%)": "tackle_success_rate"
})

# -------------------------
# Fouls
# -------------------------
fouls = pd.read_csv(folder / "player_fouls_committed.csv")

fouls = fouls[[
    "Player",
    "Team",
    "Fouls Committed per 90",
    "Yellow Cards"
]]

fouls = fouls.rename(columns={
    "Fouls Committed per 90": "fouls_per90",
    "Yellow Cards": "yellow_cards"
})

# -------------------------
# Merge everything
# -------------------------
dfs = [ratings, assists, shots, xg, interceptions, tackles, fouls]

dataset = reduce(
    lambda left, right: pd.merge(left, right, on=["Player", "Team"], how="inner"),
    dfs
)

# -------------------------
# Clean dataset
# -------------------------
dataset = dataset.dropna()

# remove players with very low minutes
dataset = dataset[dataset["minutes"] >= 300]

# -------------------------
# Output
# -------------------------
print("\nFinal dataset shape:", dataset.shape)

print("\nColumns:")
print(dataset.columns.tolist())

print("\nPreview:")
print(dataset.head())

# -------------------------
# Save dataset
# -------------------------
dataset.to_csv("premier_league_ml_dataset.csv", index=False)

print("\nDataset saved as: premier_league_ml_dataset.csv")