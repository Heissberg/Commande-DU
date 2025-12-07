"""
Script pour traiter les données StatsBomb et physiques
Basé sur le notebook du_script.ipynb
"""
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import json
import os

# Configuration pandas
pd.set_option('display.max_columns', None)

# ============================================================================
# PARTIE 1: DONNÉES STATSBOMB
# ============================================================================

print("=" * 60)
print("TRAITEMENT DES DONNÉES STATSBOMB")
print("=" * 60)

from statsbombpy import sb

# Identifiants statsbomb
creds = {"user": "andreas.simatos@gmail.com", "passwd": "r73afKet"}

# Competitions disponibles
competitions = sb.competitions(creds=creds)

country_list = ['France', 'Sweden', 'Norway']
competitions[competitions['country_name'].isin(country_list)]

competition_dict = {
    'Ligue 1': {'competition_id': 7, 'season_id': 318},
    'Ligue 2': {'competition_id': 8, 'season_id': 318},
    'Eliteserien': {'competition_id': 88, 'season_id': 315},
    'Allsvenskan': {'competition_id': 75, 'season_id': 315},
}

# Charger les données
player_season_stats = pd.DataFrame()

for league in competition_dict.keys():
    comp_id = competition_dict[league]['competition_id']
    seas_id = competition_dict[league]['season_id']
    
    print(f"Chargement {league} ({comp_id}, {seas_id})...")
    
    local_player_season_stats = sb.player_season_stats(
        creds=creds,
        competition_id=comp_id,
        season_id=seas_id
    )
    
    player_season_stats = pd.concat(
        [player_season_stats, local_player_season_stats],
        ignore_index=True
    )

# Traitement des données
player_season_stats = player_season_stats.set_index('player_id', drop=True)
player_season_stats = player_season_stats.drop(columns=['competition_id', 'season_id', 'season_name', 'player_female'])
player_season_stats['player_known_name'] = player_season_stats['player_known_name'].fillna(player_season_stats['player_name'])
player_season_stats['xG + xA'] = player_season_stats['player_season_np_xg_90'] + player_season_stats['player_season_xa_90']
player_season_stats['ps xG moins xG'] = player_season_stats['player_season_np_psxg_90'] - player_season_stats['player_season_np_xg_90']
player_season_stats['OP Goals'] = player_season_stats['player_season_npg_90'] * player_season_stats['player_season_90s_played']
player_season_stats['OP Goals'] = player_season_stats['OP Goals'].round(1)
player_season_stats = player_season_stats.round(3)

# Fonction qui calcule l'age d'un joueur
def calculate_age(birthdate_str):
    try:
        birthdate = datetime.strptime(birthdate_str, '%Y-%m-%d')
        today = datetime.today()
        age = today.year - birthdate.year - ((today.month, today.day) < (birthdate.month, birthdate.day))
    except TypeError:
        age = 35
    return age

# Ajout de l'age des joueurs
player_season_stats['player_age'] = player_season_stats['birth_date'].apply(calculate_age)

player_season_stats = player_season_stats[player_season_stats['player_season_minutes'] > 300]

player_season_stats = player_season_stats[
    (player_season_stats["competition_name"] != 'Ligue 1') |
    (player_season_stats["player_known_name"] == "Emanuel Emegha")
]

# Définir les features
player_info = [
    'player_known_name',
    'team_name',
    'competition_name',
    'player_age',
    'player_height',
    'player_season_left_foot_ratio',
    'player_season_minutes',
    'primary_position',
    'player_season_appearances'
]

finishing_features = [
    "player_season_np_xg_90",
    "player_season_np_shots_90",
    "player_season_goals_90",
    "player_season_shot_on_target_ratio",
    "player_season_conversion_ratio",
    "player_season_npxgxa_90",
    "player_season_over_under_performance_90",
    "player_season_np_xg_per_shot",
    'ps xG moins xG'
]

creation_features = [
    "player_season_op_xa_90",
    "player_season_sp_assists_90",
    "player_season_key_passes_90",
    "player_season_shots_key_passes_90",
    "player_season_through_balls_90",
    "player_season_passes_into_box_90",
    "player_season_op_passes_into_and_touches_inside_box_90",
    "player_season_xgbuildup_90",
]

progression_features = [
    "player_season_dribbles_90",
    "player_season_failed_dribbles_90",
    "player_season_dribble_ratio",
    "player_season_carries_90",
    "player_season_carry_length",
    "player_season_deep_progressions_90"
]

box_presence_features = [
    "player_season_touches_inside_box_90",
    "player_season_op_passes_into_box_90",
    "player_season_shot_touch_ratio",
]

pressing_features = [
    "player_season_pressures_90",
    "player_season_pressure_regains_90",
    "player_season_aggressive_actions_90",
    "player_season_counterpressures_90",
    "player_season_fhalf_pressures_90",
    "player_season_defensive_actions_90",
]

obv_lbp_features = [
    "player_season_obv_90",
    "player_season_obv_pass_90",
    "player_season_obv_shot_90",
    "player_season_lbp_90",
    "player_season_lbp_received_90",
    "player_season_average_lbp_to_space_received_distance",
]

all_attacker_features = (
    player_info
    + finishing_features
    + creation_features
    + progression_features
    + box_presence_features
    + pressing_features
    + obv_lbp_features
)

# DF sans les données contextes
attacker_features = [col for col in all_attacker_features if col not in player_info]

# Filtrer les attaquants
attacking_positions = ['Centre Forward', 'Right Centre Forward', 'Left Centre Forward']

attackers_season_stats = player_season_stats[all_attacker_features]
attackers_season_stats = attackers_season_stats[attackers_season_stats['primary_position'].isin(attacking_positions)]

# ACP pipeline
print("\nCalcul de l'ACP pour les données d'événements...")
attackers = attackers_season_stats.dropna(subset=attacker_features).copy()

X = attackers[attacker_features].values

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA
pca = PCA(n_components=5)
X_pca = pca.fit_transform(X_scaled)

attackers["PC1"] = X_pca[:, 0]
attackers["PC2"] = X_pca[:, 1]
attackers["PC3"] = X_pca[:, 2]
attackers["PC4"] = X_pca[:, 3]
attackers["PC5"] = X_pca[:, 4]

print("Variance expliquée par PC1, PC2, PC3, PC4, PC5 :", pca.explained_variance_ratio_)

# KNN
print("\nPréparation du modèle KNN pour les événements...")
X_knn = attackers[["PC1", "PC2", "PC3",'PC4',"PC5"]].values

knn_model = NearestNeighbors(metric="euclidean")
knn_model.fit(X_knn)

def get_similar_attackers(target_name, k=5):
    mask = attackers["player_known_name"] == target_name
    if not mask.any():
        raise ValueError(f"Joueur {target_name} introuvable dans le dataframe.")
    
    target_idx = np.where(mask)[0][0]
    
    distances, indices = knn_model.kneighbors(
        X_knn[target_idx].reshape(1, -1),
        n_neighbors=k + 1
    )
    
    neighbors_idx = indices[0][1:]
    neighbors_dist = distances[0][1:]
    
    res = attackers.iloc[neighbors_idx].copy()
    res["similarity_distance"] = neighbors_dist
    
    cols_to_show = [
        "player_known_name",
        "team_name",
        "player_age" if "player_age" in attackers.columns else None,
        "PC1",
        "PC2",
        "similarity_distance"
    ]
    
    cols_to_show = [c for c in cols_to_show if c is not None and c in res.columns]
    
    return res[cols_to_show].sort_values("similarity_distance")

# ============================================================================
# PARTIE 2: DONNÉES PHYSIQUES
# ============================================================================

print("\n" + "=" * 60)
print("TRAITEMENT DES DONNÉES PHYSIQUES")
print("=" * 60)

# Charger les données physiques
gradient_df = pd.read_csv("FILES/explore_players_report.csv", skiprows=8)

gradient_player_info = [
    'First Name',
    'Last Name',
    'Primary Position',
    'Age',
    'Team Name',
    'Game Appearances',
    'Total Minutes (min)',
    'Athleticism Score'
]

physical_features = [
    'Max Speed (km/h)', 
    'Sprint Distance (km)',
    'High Speed Run Distance (km)', 
    'Accelerations (count)',
    'Decelerations (count)',
    'High Speed Runs Percentage (%)',
    'High Speed Runs (count)',
    'Sprints (count)'
]

players_physical_stats = gradient_df[gradient_player_info + physical_features]

# Filtrer les attaquants
attackers_physical = players_physical_stats.dropna(subset=physical_features).copy()

# ACP
print("\nCalcul de l'ACP pour les données physiques...")
X = attackers_physical[physical_features].values

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA
pca_phys = PCA(n_components=3)
X_pca_phys = pca_phys.fit_transform(X_scaled)

attackers_physical["PC1"] = X_pca_phys[:, 0]
attackers_physical["PC2"] = X_pca_phys[:, 1]
attackers_physical["PC3"] = X_pca_phys[:, 2]

print(f"Variance expliquée par PC1, PC2, PC3 : {pca_phys.explained_variance_ratio_}")

# KNN
print("\nPréparation du modèle KNN pour les données physiques...")
X_phys_knn = attackers_physical[["PC1", "PC2", "PC3"]].values

knn_model_phys = NearestNeighbors(metric="euclidean")
knn_model_phys.fit(X_phys_knn)

def get_similar_phys_attackers(target_name, k=5):
    mask = attackers_physical["Last Name"] == target_name
    if not mask.any():
        raise ValueError(f"Joueur {target_name} introuvable dans le dataframe.")
    
    target_idx = np.where(mask)[0][0]
    
    distances, indices = knn_model_phys.kneighbors(
        X_phys_knn[target_idx].reshape(1, -1),
        n_neighbors=k + 1
    )
    
    neighbors_idx = indices[0][1:]
    neighbors_dist = distances[0][1:]
    
    res = attackers_physical.iloc[neighbors_idx].copy()
    res["similarity_distance"] = neighbors_dist
    
    cols_to_show = [
        "Last Name",
        "Team Name",
        "Age" if "Age" in attackers_physical.columns else None,
        "PC1",
        "PC2",
        "similarity_distance"
    ]
    
    cols_to_show = [c for c in cols_to_show if c is not None and c in res.columns]
    
    return res[cols_to_show].sort_values("similarity_distance")

# ============================================================================
# SAUVEGARDE DES RÉSULTATS
# ============================================================================

print("\n" + "=" * 60)
print("SAUVEGARDE DES RÉSULTATS")
print("=" * 60)

# Créer le dossier FILES s'il n'existe pas
os.makedirs("FILES", exist_ok=True)

# Sauvegarder les DataFrames avec ACP
attackers.to_csv("FILES/attackers_events_with_pca.csv", index=False)
print("✓ attackers_events_with_pca.csv sauvegardé")

attackers_physical.to_csv("FILES/attackers_physical_with_pca.csv", index=False)
print("✓ attackers_physical_with_pca.csv sauvegardé")

# Sauvegarder les informations des PCA
pca_info = {
    'events': {
        'explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
        'n_components': pca.n_components_
    },
    'physical': {
        'explained_variance_ratio': pca_phys.explained_variance_ratio_.tolist(),
        'n_components': pca_phys.n_components_
    }
}

with open("FILES/pca_info.json", "w") as f:
    json.dump(pca_info, f, indent=2)
print("✓ pca_info.json sauvegardé")

print("\n" + "=" * 60)
print("TERMINÉ AVEC SUCCÈS!")
print("=" * 60)

