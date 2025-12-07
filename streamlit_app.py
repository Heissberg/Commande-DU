"""
Application Streamlit pour afficher les résultats ACP et KNN
Les données doivent être pré-calculées avec process_data.py
"""
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
import plotly.express as px
import plotly.graph_objects as go
import json
import os

# Configuration de la page
st.set_page_config(
    page_title="Recherche de Joueurs Similaires",
    page_icon="⚽",
    layout="wide"
)

st.title("Commande DU Montpellier - Remplaçant d'Emegha")
st.markdown("Travail comparatif sur les profils d'attaquants pour trouver un remplacçant à Emmanuel Emegha. L'explication de la méthode adoptée ainsi que les résultats sont disponibles ci dessous.")

# Lien de téléchargement pour le PDF de synthèse
synthese_path = "FILES/Synthese Emegha.pdf"
with open(synthese_path, "rb") as pdf_file:
    pdf_bytes = pdf_file.read()
    st.download_button(
        label="📄 Télécharger la synthèse (PDF)",
        data=pdf_bytes,
        file_name="Synthese Emegha.pdf",
        mime="application/pdf"
    )

# Fonction pour charger les données pré-calculées
@st.cache_data
def load_precomputed_data():
    """Charge les données pré-calculées depuis FILES/"""
    try:
        # Charger les DataFrames avec ACP
        events_file = "FILES/attackers_events_with_pca.csv"
        physical_file = "FILES/attackers_physical_with_pca.csv"
        pca_info_file = "FILES/pca_info.json"
        
        if not os.path.exists(events_file):
            return None, None, None, "Fichier events non trouvé. Exécutez d'abord process_data.py"
        
        if not os.path.exists(physical_file):
            return None, None, None, "Fichier physical non trouvé. Exécutez d'abord process_data.py"
        
        if not os.path.exists(pca_info_file):
            return None, None, None, "Fichier pca_info non trouvé. Exécutez d'abord process_data.py"
        
        attackers_events = pd.read_csv(events_file)
        attackers_physical = pd.read_csv(physical_file)
        
        with open(pca_info_file, "r") as f:
            pca_info = json.load(f)
        
        return attackers_events, attackers_physical, pca_info, None
        
    except Exception as e:
        return None, None, None, f"Erreur lors du chargement: {e}"

# Fonction pour trouver les KNN
def get_knn_results(target_name, df, n_neighbors=15, name_col='player_known_name'):
    """Trouve les K plus proches voisins pour un joueur"""
    mask = df[name_col] == target_name
    if not mask.any():
        return None
    
    target_idx = np.where(mask)[0][0]
    X_knn = df[["PC1", "PC2", "PC3"]].values
    
    knn_model = NearestNeighbors(metric="euclidean")
    knn_model.fit(X_knn)
    
    distances, indices = knn_model.kneighbors(
        X_knn[target_idx].reshape(1, -1),
        n_neighbors=n_neighbors + 1
    )
    
    neighbors_idx = indices[0][1:]
    neighbors_dist = distances[0][1:]
    
    res = df.iloc[neighbors_idx].copy()
    res["similarity_distance"] = neighbors_dist
    
    return res.sort_values("similarity_distance")

# Fonction pour créer un graphique radar
def create_radar_chart(player1_data, player2_data, features, player1_name, player2_name, title):
    """Crée un graphique radar comparant deux joueurs"""
    # Normaliser les valeurs entre 0 et 1 pour chaque feature
    all_values = []
    for feature in features:
        if feature in player1_data.index and feature in player2_data.index:
            all_values.extend([player1_data[feature], player2_data[feature]])
    
    if not all_values:
        return None
    
    min_val = min(all_values)
    max_val = max(all_values)
    range_val = max_val - min_val if max_val != min_val else 1
    
    # Normaliser les valeurs
    player1_normalized = []
    player2_normalized = []
    feature_labels = []
    
    for feature in features:
        if feature in player1_data.index and feature in player2_data.index:
            val1 = (player1_data[feature] - min_val) / range_val
            val2 = (player2_data[feature] - min_val) / range_val
            player1_normalized.append(val1)
            player2_normalized.append(val2)
            feature_labels.append(feature)
    
    # Créer le graphique radar
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=player1_normalized + [player1_normalized[0]],
        theta=feature_labels + [feature_labels[0]],
        fill='toself',
        name=player1_name,
        line_color='red'
    ))
    
    fig.add_trace(go.Scatterpolar(
        r=player2_normalized + [player2_normalized[0]],
        theta=feature_labels + [feature_labels[0]],
        fill='toself',
        name=player2_name,
        line_color='blue'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=True,
        title=title,
        title_x=0.5
    )
    
    return fig

# Chargement des données
with st.spinner("Chargement des données pré-calculées..."):
    attackers_events, attackers_physical, pca_info, error_msg = load_precomputed_data()
    
    if error_msg:
        st.error(f"❌ {error_msg}")
        st.info("💡 Exécutez d'abord le script: `python process_data.py`")
    elif attackers_events is not None and attackers_physical is not None:
        # Créer les onglets
        tab1, tab2, tab3 = st.tabs(["📊 Visualisation", "👥 Liste de joueurs", "📈 Radars"])
        
        # ========================================================================
        # ONGLET 1: VISUALISATION (ACP)
        # ========================================================================
        with tab1:
            st.header("Analyse en Composantes Principales (ACP)")
            
            # Texte explicatif
            st.markdown("""
            L'Analyse en Composantes Principales (ACP) permet de réduire la dimension des données en projetant l'ensemble des indicateurs dans un espace simplifié tout en conservant l'essentiel de la variance.
            Ici, l'ACP nous aide à visualiser rapidement quels joueurs présentent des profils proches ou éloignés de notre joueur cible. Les données d'event et physiques n'étant pas liables, nous faisons deux ACP distinctes.
            """)
            
            # Sélection du joueur pour le highlight
            player_list_events = sorted(attackers_events['player_known_name'].unique())
            default_player = "Emanuel Emegha"
            
            if default_player in player_list_events:
                default_idx = player_list_events.index(default_player)
            else:
                default_idx = 0
            
            selected_player = st.selectbox(
                "Sélectionner un joueur à mettre en évidence",
                player_list_events,
                index=default_idx,
                key="player_select_viz"
            )
            
            col1, col2 = st.columns(2)
            
            with col1:
                # ACP Événements StatsBomb
                st.subheader("ACP - Données StatsBomb (Événements)")
                
                # Highlight du joueur sélectionné
                attackers_events_display = attackers_events.copy()
                attackers_events_display["highlight"] = attackers_events_display["player_known_name"].apply(
                    lambda x: "Selected" if x == selected_player else "Other"
                )
                
                # Récupérer les variances expliquées
                var_events = pca_info['events']['explained_variance_ratio']
                
                # Graphique
                info_cols = ["player_known_name", "team_name", "player_age"]
                fig_events = px.scatter(
                    attackers_events_display,
                    x="PC1",
                    y="PC2",
                    color="highlight",
                    custom_data=info_cols,
                    title=f"ACP données d'événements (Variance: PC1={var_events[0]:.2%}, PC2={var_events[1]:.2%})",
                    color_discrete_map={"Selected": "red", "Other": "lightgray"}
                )
                
                fig_events.update_traces(
                    marker=dict(size=8, opacity=0.85),
                    hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>%{customdata[2]} ans<br><extra></extra>"
                )
                
                # Format carré
                x_min, x_max = attackers_events_display["PC1"].min(), attackers_events_display["PC1"].max()
                y_min, y_max = attackers_events_display["PC2"].min(), attackers_events_display["PC2"].max()
                range_min = min(x_min, y_min) - 1
                range_max = max(x_max, y_max) + 1
                
                fig_events.update_layout(
                    title_x=0.5,
                    height=600,
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    showlegend=False,
                    xaxis=dict(scaleanchor="y", scaleratio=1, range=[range_min, range_max]),
                    yaxis=dict(range=[range_min, range_max])
                )
                
                st.plotly_chart(fig_events, use_container_width=True)
            
            with col2:
                # ACP Physique
                st.subheader("ACP - Données Physiques")
                
                # Trouver le nom du joueur sélectionné dans les données physiques
                selected_last_name = selected_player.split()[-1] if selected_player else None
                attackers_physical_display = attackers_physical.copy()
                attackers_physical_display["highlight"] = attackers_physical_display["Last Name"].apply(
                    lambda x: "Selected" if x == selected_last_name else "Other"
                )
                
                # Récupérer les variances expliquées
                var_physical = pca_info['physical']['explained_variance_ratio']
                
                # Graphique
                info_cols_phys = ["Last Name", "Team Name", "Age"]
                fig_phys = px.scatter(
                    attackers_physical_display,
                    x="PC1",
                    y="PC2",
                    color="highlight",
                    custom_data=info_cols_phys,
                    title=f"ACP données physiques (Variance: PC1={var_physical[0]:.2%}, PC2={var_physical[1]:.2%})",
                    color_discrete_map={"Selected": "red", "Other": "lightgray"}
                )
                
                fig_phys.update_traces(
                    marker=dict(size=8, opacity=0.85),
                    hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>%{customdata[2]} ans<br><extra></extra>"
                )
                
                # Format carré
                x_min, x_max = attackers_physical_display["PC1"].min(), attackers_physical_display["PC1"].max()
                y_min, y_max = attackers_physical_display["PC2"].min(), attackers_physical_display["PC2"].max()
                range_min = min(x_min, y_min) - 1
                range_max = max(x_max, y_max) + 1
                
                fig_phys.update_layout(
                    title_x=0.5,
                    height=600,
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    showlegend=False,
                    xaxis=dict(scaleanchor="y", scaleratio=1, range=[range_min, range_max]),
                    yaxis=dict(range=[range_min, range_max])
                )
                
                st.plotly_chart(fig_phys, use_container_width=True)
        
        # ========================================================================
        # ONGLET 2: LISTE DE JOUEURS (KNN)
        # ========================================================================
        with tab2:
            st.header("Résultats KNN (K-Nearest Neighbors)")
            
            # Sélection du joueur et nombre de voisins
            col_select, col_k = st.columns([2, 1])
            
            with col_select:
                selected_player_knn = st.selectbox(
                    "Sélectionner un joueur",
                    player_list_events,
                    index=default_idx,
                    key="player_select_knn"
                )
            
            with col_k:
                n_neighbors = st.slider("Nombre de voisins", 5, 30, 15, key="knn_slider")
            
            col_knn1, col_knn2 = st.columns(2)
            
            with col_knn1:
                # KNN Événements
                st.subheader("KNN - Données StatsBomb (Événements)")
                
                knn_events_results = get_knn_results(selected_player_knn, attackers_events, n_neighbors, 'player_known_name')
                
                if knn_events_results is not None:
                    cols_to_show = ["player_known_name", "team_name", "player_age", "PC1", "PC2", "similarity_distance"]
                    cols_to_show = [c for c in cols_to_show if c in knn_events_results.columns]
                    
                    display_events = knn_events_results[cols_to_show].copy()
                    display_events['similarity_distance'] = display_events['similarity_distance'].apply(lambda x: f"{x:.3f}")
                    display_events['PC1'] = display_events['PC1'].apply(lambda x: f"{x:.3f}")
                    display_events['PC2'] = display_events['PC2'].apply(lambda x: f"{x:.3f}")
                    display_events.columns = ['Joueur', 'Équipe', 'Âge', 'PC1', 'PC2', 'Distance']
                    st.dataframe(display_events, use_container_width=True, height=400)
                else:
                    st.warning(f"⚠️ Le joueur {selected_player_knn} n'est pas présent dans les données StatsBomb.")
            
            with col_knn2:
                # KNN Physique
                st.subheader("KNN - Données Physiques")
                
                selected_last_name_knn = selected_player_knn.split()[-1] if selected_player_knn else None
                if selected_last_name_knn:
                    knn_physical_results = get_knn_results(selected_last_name_knn, attackers_physical, n_neighbors, 'Last Name')
                    
                    if knn_physical_results is not None:
                        cols_to_show = ["Last Name", "Team Name", "Age", "PC1", "PC2", "similarity_distance"]
                        cols_to_show = [c for c in cols_to_show if c in knn_physical_results.columns]
                        
                        display_physical = knn_physical_results[cols_to_show].copy()
                        display_physical['similarity_distance'] = display_physical['similarity_distance'].apply(lambda x: f"{x:.3f}")
                        display_physical['PC1'] = display_physical['PC1'].apply(lambda x: f"{x:.3f}")
                        display_physical['PC2'] = display_physical['PC2'].apply(lambda x: f"{x:.3f}")
                        display_physical.columns = ['Joueur', 'Équipe', 'Âge', 'PC1', 'PC2', 'Distance']
                        st.dataframe(display_physical, use_container_width=True, height=400)
                    else:
                        st.warning(f"⚠️ Le joueur {selected_last_name_knn} n'est pas présent dans les données physiques.")
                else:
                    st.info("ℹ️ Sélectionnez un joueur pour voir les résultats KNN.")
        
        # ========================================================================
        # ONGLET 3: RADARS
        # ========================================================================
        with tab3:
            st.header("Comparaison Radar")
            
            # Joueur de référence (Emegha)
            reference_player = "Emanuel Emegha"
            
            # Sélection du joueur à comparer
            player_list_radar = sorted(attackers_events['player_known_name'].unique())
            if reference_player in player_list_radar:
                player_list_radar.remove(reference_player)
            
            selected_compare_player = st.selectbox(
                "Sélectionner un joueur à comparer avec Emanuel Emegha",
                player_list_radar,
                key="player_select_radar"
            )
            
            col_radar1, col_radar2 = st.columns(2)
            
            with col_radar1:
                # Radar Événements
                st.subheader("Radar - Données StatsBomb (Événements)")
                
                # Récupérer les données des deux joueurs
                emegha_data_events = attackers_events[attackers_events['player_known_name'] == reference_player]
                compare_data_events = attackers_events[attackers_events['player_known_name'] == selected_compare_player]
                
                if not emegha_data_events.empty and not compare_data_events.empty:
                    # Sélectionner les features numériques importantes (exclure les colonnes d'info et PCA)
                    exclude_cols = ['player_known_name', 'team_name', 'competition_name', 'player_age', 
                                   'player_height', 'player_season_left_foot_ratio', 'player_season_minutes',
                                   'primary_position', 'player_season_appearances', 'PC1', 'PC2', 'PC3']
                    
                    numeric_features = [col for col in attackers_events.columns 
                                      if col not in exclude_cols and pd.api.types.is_numeric_dtype(attackers_events[col])]
                    
                    # Prendre les 10 premières features les plus importantes
                    numeric_features = numeric_features[:10]
                    
                    emegha_row = emegha_data_events.iloc[0]
                    compare_row = compare_data_events.iloc[0]
                    
                    fig_radar_events = create_radar_chart(
                        emegha_row,
                        compare_row,
                        numeric_features,
                        reference_player,
                        selected_compare_player,
                        "Comparaison Radar - Événements"
                    )
                    
                    if fig_radar_events:
                        st.plotly_chart(fig_radar_events, use_container_width=True)
                    else:
                        st.warning("Impossible de créer le radar pour les événements.")
                else:
                    st.warning("Données manquantes pour créer le radar.")
            
            with col_radar2:
                # Radar Physique
                st.subheader("Radar - Données Physiques")
                
                # Récupérer les données des deux joueurs
                emegha_last_name = reference_player.split()[-1]
                compare_last_name = selected_compare_player.split()[-1]
                
                emegha_data_physical = attackers_physical[attackers_physical['Last Name'] == emegha_last_name]
                compare_data_physical = attackers_physical[attackers_physical['Last Name'] == compare_last_name]
                
                if not emegha_data_physical.empty and not compare_data_physical.empty:
                    # Features physiques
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
                    
                    # Filtrer les features disponibles
                    available_physical_features = [f for f in physical_features if f in attackers_physical.columns]
                    
                    emegha_row_phys = emegha_data_physical.iloc[0]
                    compare_row_phys = compare_data_physical.iloc[0]
                    
                    fig_radar_physical = create_radar_chart(
                        emegha_row_phys,
                        compare_row_phys,
                        available_physical_features,
                        reference_player,
                        selected_compare_player,
                        "Comparaison Radar - Physique"
                    )
                    
                    if fig_radar_physical:
                        st.plotly_chart(fig_radar_physical, use_container_width=True)
                    else:
                        st.warning("Impossible de créer le radar pour les données physiques.")
                else:
                    st.warning("Données manquantes pour créer le radar physique.")
