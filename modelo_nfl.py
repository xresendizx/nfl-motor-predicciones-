import json
import datetime
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

TEAM_NICKNAMES = {
    "ARI": "Cardinals", "ATL": "Falcons", "BAL": "Ravens", "BUF": "Bills",
    "CAR": "Panthers", "CHI": "Bears", "CIN": "Bengals", "CLE": "Browns",
    "DAL": "Cowboys", "DEN": "Broncos", "DET": "Lions", "GB": "Packers",
    "HOU": "Texans", "IND": "Colts", "JAX": "Jaguars", "KC": "Chiefs",
    "LA": "Rams", "LAC": "Chargers", "LV": "Raiders", "MIA": "Dolphins",
    "MIN": "Vikings", "NE": "Patriots", "NO": "Saints", "NYG": "Giants",
    "NYJ": "Jets", "PHI": "Eagles", "PIT": "Steelers", "SEA": "Seahawks",
    "SF": "49ers", "TB": "Buccaneers", "TEN": "Titans", "WAS": "Commanders"
}

NORMALIZE_TEAM = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA", "WSH": "WAS"}


def norm_team(code):
    if pd.isna(code):
        return ""
    c = str(code).strip().upper()
    return NORMALIZE_TEAM.get(c, c)


def load_games():
    url = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
    df = pd.read_csv(url)
    df["home_team"] = df["home_team"].apply(norm_team)
    df["away_team"] = df["away_team"].apply(norm_team)
    df["gameday"] = pd.to_datetime(df["gameday"], errors="coerce")
    df = df.sort_values(["season", "week", "gameday"]).reset_index(drop=True)
    return df


def load_pbp_team_stats(seasons):
    frames = []
    for yr in seasons:
        url = f"https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{yr}.parquet"
        try:
            cols = [
                "season", "week", "posteam", "defteam", "play_type",
                "epa", "success", "interception", "fumble_lost"
            ]
            pbp = pd.read_parquet(url, columns=cols)
            pbp = pbp[pbp["play_type"].isin(["pass", "run"]) & pbp["epa"].notna()].copy()
            pbp["posteam"] = pbp["posteam"].apply(norm_team)
            pbp["defteam"] = pbp["defteam"].apply(norm_team)
            pbp["to"] = pbp["interception"].fillna(0) + pbp["fumble_lost"].fillna(0)
            frames.append(pbp)
            print(f"PBP cargado: {yr} ({len(pbp)} jugadas)")
        except Exception as e:
            print(f"Aviso: no se pudo cargar PBP {yr}: {e}")

    if not frames:
        return pd.DataFrame(), pd.DataFrame()

    all_pbp = pd.concat(frames, ignore_index=True)

    # Eficiencia ofensiva por partido
    off_all = all_pbp.groupby(["season", "week", "posteam"], as_index=False).agg(
        off_epa=("epa", "mean"),
        off_success=("success", "mean"),
        turnovers=("to", "sum")
    )
    off_pass = all_pbp[all_pbp["play_type"] == "pass"].groupby(
        ["season", "week", "posteam"], as_index=False
    )["epa"].mean().rename(columns={"epa": "off_pass_epa"})
    off_rush = all_pbp[all_pbp["play_type"] == "run"].groupby(
        ["season", "week", "posteam"], as_index=False
    )["epa"].mean().rename(columns={"epa": "off_rush_epa"})

    off = off_all.merge(off_pass, on=["season", "week", "posteam"], how="left") \
                 .merge(off_rush, on=["season", "week", "posteam"], how="left") \
                 .rename(columns={"posteam": "team"})

    # Eficiencia defensiva permitida por partido (menor es mejor)
    def_all = all_pbp.groupby(["season", "week", "defteam"], as_index=False).agg(
        def_epa=("epa", "mean"),
        def_success=("success", "mean")
    )
    def_pass = all_pbp[all_pbp["play_type"] == "pass"].groupby(
        ["season", "week", "defteam"], as_index=False
    )["epa"].mean().rename(columns={"epa": "def_pass_epa"})
    def_rush = all_pbp[all_pbp["play_type"] == "run"].groupby(
        ["season", "week", "defteam"], as_index=False
    )["epa"].mean().rename(columns={"epa": "def_rush_epa"})

    defense = def_all.merge(def_pass, on=["season", "week", "defteam"], how="left") \
                     .merge(def_rush, on=["season", "week", "defteam"], how="left") \
                     .rename(columns={"defteam": "team"})

    return off, defense


def compute_elo(df):
    elos = {}
    last_season = None
    h_pre, a_pre = [], []

    for _, row in df.iterrows():
        season = row["season"]
        if last_season is not None and season != last_season:
            # Regresion a la media entre temporadas
            for t in elos:
                elos[t] = elos[t] * 0.67 + 1500.0 * 0.33
        last_season = season

        h, a = row["home_team"], row["away_team"]
        he = elos.get(h, 1500.0)
        ae = elos.get(a, 1500.0)
        h_pre.append(he)
        a_pre.append(ae)

        if pd.notna(row["result"]):
            res = float(row["result"])
            hfa = 48.0
            exp_h = 1.0 / (1.0 + 10.0 ** (-(he + hfa - ae) / 400.0))
            actual_h = 1.0 if res > 0 else (0.5 if res == 0 else 0.0)
            elo_diff_w = (he + hfa - ae) if res >= 0 else (ae - (he + hfa))
            mov_mult = np.log(abs(res) + 1.0) * (2.2 / (elo_diff_w * 0.001 + 2.2))
            k = 20.0 * mov_mult
            elos[h] = he + k * (actual_h - exp_h)
            elos[a] = ae - k * (actual_h - exp_h)

    df["home_elo"] = h_pre
    df["away_elo"] = a_pre
    return df


def build_features(games, off_stats, def_stats):
    # Tabla larga equipo-partido para calcular forma reciente (EWMA) sin fuga de datos
    h_rows = games[["game_id", "season", "week", "gameday", "home_team"]].rename(columns={"home_team": "team"})
    a_rows = games[["game_id", "season", "week", "gameday", "away_team"]].rename(columns={"away_team": "team"})
    tg = pd.concat([h_rows, a_rows], ignore_index=True)
    tg = tg.sort_values(["team", "season", "week", "gameday"]).reset_index(drop=True)

    metric_cols = ["off_pass_epa", "off_rush_epa", "off_success", "def_pass_epa", "def_rush_epa", "def_success"]
    if not off_stats.empty:
        tg = tg.merge(off_stats, on=["season", "week", "team"], how="left")
        tg = tg.merge(def_stats, on=["season", "week", "team"], how="left")
    else:
        for c in metric_cols:
            tg[c] = 0.0

    for c in metric_cols:
        if c not in tg.columns:
            tg[c] = 0.0
        # shift(1) asegura que solo usamos partidos ANTERIORES al actual
        tg[f"ewma_{c}"] = tg.groupby("team")[c].transform(
            lambda s: s.shift(1).ewm(span=6, min_periods=1).mean()
        )

    ewma_cols = [f"ewma_{c}" for c in metric_cols]
    home_f = tg[["game_id", "team"] + ewma_cols].rename(
        columns={c: f"h_{c}" for c in ewma_cols}
    )
    away_f = tg[["game_id", "team"] + ewma_cols].rename(
        columns={c: f"a_{c}" for c in ewma_cols}
    )

    df = games.merge(home_f, left_on=["game_id", "home_team"], right_on=["game_id", "team"], how="left").drop(columns=["team"])
    df = df.merge(away_f, left_on=["game_id", "away_team"], right_on=["game_id", "team"], how="left").drop(columns=["team"])

    # Verificar automaticamente el signo de spread_line respecto a result (home - away)
    if "spread_line" in df.columns:
        valid_sp = df.dropna(subset=["spread_line", "result"])
        corr = valid_sp["spread_line"].corr(valid_sp["result"]) if len(valid_sp) > 30 else 1.0
        sign = -1.0 if (pd.notna(corr) and corr < 0) else 1.0
        df["vegas_margin"] = df["spread_line"] * sign
    else:
        df["vegas_margin"] = np.nan

    # Relleno inteligente cuando aun no hay linea de Vegas publicada
    elo_implied = (df["home_elo"] - df["away_elo"]) / 25.0 + 1.8
    df["vegas_margin_filled"] = df["vegas_margin"].fillna(elo_implied)

    df["diff_elo"] = df["home_elo"] - df["away_elo"]
    df["diff_pass_off"] = (df["h_ewma_off_pass_epa"] - df["a_ewma_off_pass_epa"]).fillna(0.0)
    df["diff_rush_off"] = (df["h_ewma_off_rush_epa"] - df["a_ewma_off_rush_epa"]).fillna(0.0)
    df["diff_pass_def"] = (df["a_ewma_def_pass_epa"] - df["h_ewma_def_pass_epa"]).fillna(0.0)
    df["diff_rush_def"] = (df["a_ewma_def_rush_epa"] - df["h_ewma_def_rush_epa"]).fillna(0.0)
    df["diff_success"] = (
        (df["h_ewma_off_success"] - df["a_ewma_off_success"]) +
        (df["a_ewma_def_success"] - df["h_ewma_def_success"])
    ).fillna(0.0)
    h_rest = df["home_rest"].fillna(7) if "home_rest" in df.columns else 7
    a_rest = df["away_rest"].fillna(7) if "away_rest" in df.columns else 7
    df["diff_rest"] = (h_rest - a_rest).clip(-7, 7)

    return df


def main():
    games = load_games()
    current_season = int(games["season"].max())
    # Usar ultimas 5 temporadas para Elo y ultimas 4 para PBP detallado
    games = games[games["season"] >= current_season - 5].copy().reset_index(drop=True)
    games = compute_elo(games)

    pbp_seasons = list(range(current_season - 3, current_season + 1))
    off_stats, def_stats = load_pbp_team_stats(pbp_seasons)
    df = build_features(games, off_stats, def_stats)

    features = [
        "diff_elo", "diff_pass_off", "diff_rush_off",
        "diff_pass_def", "diff_rush_def", "diff_success",
        "diff_rest", "vegas_margin_filled"
    ]

    # Entrenamiento solo con partidos terminados de las ultimas 4 temporadas
    hist = df[(df["season"] >= current_season - 3) & (df["result"].notna())].copy()
    X = hist[features].fillna(0.0)
    y = hist["result"].astype(float)

    # Validacion temporal (80% pasado -> 20% reciente) para medir precision real
    split = int(len(hist) * 0.80)
    X_tr, X_val = X.iloc[:split], X.iloc[split:]
    y_tr, y_val = y.iloc[:split], y.iloc[split:]

    ridge = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=15.0))])
    xgb = XGBRegressor(
        n_estimators=140, max_depth=3, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=42
    )

    ridge.fit(X_tr, y_tr)
    xgb.fit(X_tr, y_tr)

    val_pred = 0.55 * ridge.predict(X_val) + 0.45 * xgb.predict(X_val)
    residuals = y_val.values - val_pred
    sigma = float(np.clip(np.std(residuals), 12.0, 14.5))
    val_acc = float(np.mean((val_pred > 0) == (y_val.values > 0)) * 100.0)
    val_mae = float(np.mean(np.abs(residuals)))

    # Reentrenar con el 100% del historial disponible
    ridge.fit(X, y)
    xgb.fit(X, y)

    # Detectar semana activa actual
    season_df = df[df["season"] == current_season].copy()
    unplayed = season_df[season_df["home_score"].isna()]
    target_week = int(unplayed["week"].min()) if not unplayed.empty else int(season_df["week"].max())
    week_df = season_df[season_df["week"] == target_week].copy()

    # Coeficientes para desglose explicable (SHAP lineal)
    scaler = ridge.named_steps["scaler"]
    coefs = ridge.named_steps["model"].coef_
    intercept = float(ridge.named_steps["model"].intercept_)

    rng = np.random.default_rng(42 + current_season * 100 + target_week)
    predictions = []

    for _, row in week_df.iterrows():
        x_row = pd.DataFrame([row[features].fillna(0.0)])
        p_ridge = float(ridge.predict(x_row)[0])
        p_xgb = float(xgb.predict(x_row)[0])
        pred_margin = 0.55 * p_ridge + 0.45 * p_xgb

        # 10,000 simulaciones Monte Carlo
        sims = rng.normal(loc=pred_margin, scale=sigma, size=10000)
        home_win_prob = float(np.mean(sims > 0) * 100.0)
        away_win_prob = round(100.0 - home_win_prob, 1)
        home_win_prob = round(home_win_prob, 1)

        # Probabilidad de desempate: mas de 6 pts (>=7) vs 6 o menos (<=6)
        prob_gt_6 = round(float(np.mean(np.abs(sims) > 6.5) * 100.0), 1)
        prob_le_6 = round(100.0 - prob_gt_6, 1)

        total_est = float(row["total_line"]) if ("total_line" in row and pd.notna(row["total_line"])) else 44.5
        proj_home = round(max(3.0, (total_est + pred_margin) / 2.0), 1)
        proj_away = round(max(3.0, (total_est - pred_margin) / 2.0), 1)

        fav_prob = max(home_win_prob, away_win_prob)
        if fav_prob >= 70.0:
            confidence = "SEGURO"
        elif fav_prob >= 58.0:
            confidence = "VENTAJA"
        else:
            confidence = "VOLADO"

        # Desglose de puntos por factor (positivo favorece al Local)
        z_vals = (x_row.values[0] - scaler.mean_) / scaler.scale_
        c = dict(zip(features, coefs * z_vals))
        factors = [
            {"label": "Ataque Aéreo (EPA)", "points": round(float(c["diff_pass_off"]), 2)},
            {"label": "Ataque Terrestre (EPA)", "points": round(float(c["diff_rush_off"]), 2)},
            {"label": "Defensiva Total (EPA)", "points": round(float(c["diff_pass_def"] + c["diff_rush_def"]), 2)},
            {"label": "Fuerza Elo y Consistencia", "points": round(float(c["diff_elo"] + c["diff_success"]), 2)},
            {"label": "Localía y Descanso", "points": round(float(intercept + c["diff_rest"]), 2)},
            {"label": "Mercado Vegas", "points": round(float(c["vegas_margin_filled"]), 2)}
        ]

        h_code = row["home_team"]
        a_code = row["away_team"]
        winner_code = h_code if pred_margin >= 0 else a_code

        # Alerta de Upset: cuando el modelo de EPA/Elo discrepa fuerte contra Vegas
        vegas_val = float(row["vegas_margin"]) if pd.notna(row["vegas_margin"]) else None
        upset_alert = False
        if vegas_val is not None and abs(vegas_val) >= 2.5:
            if (vegas_val > 0 and pred_margin < 0.5) or (vegas_val < 0 and pred_margin > -0.5):
                upset_alert = True

        predictions.append({
            "game_id": str(row["game_id"]),
            "gameday": row["gameday"].strftime("%Y-%m-%d") if pd.notna(row["gameday"]) else "",
            "gametime": str(row["gametime"]) if "gametime" in row and pd.notna(row["gametime"]) else "",
            "status": "FINAL" if pd.notna(row["home_score"]) else "PROGRAMADO",
            "home_abbr": h_code,
            "home_name": TEAM_NICKNAMES.get(h_code, h_code),
            "away_abbr": a_code,
            "away_name": TEAM_NICKNAMES.get(a_code, a_code),
            "home_elo": round(float(row["home_elo"]), 1),
            "away_elo": round(float(row["away_elo"]), 1),
            "home_win_prob": home_win_prob,
            "away_win_prob": away_win_prob,
            "predicted_winner_abbr": winner_code,
            "predicted_winner_name": TEAM_NICKNAMES.get(winner_code, winner_code),
            "predicted_margin_home": round(float(pred_margin), 2),
            "projected_score": {"home": proj_home, "away": proj_away},
            "margin_tiebreaker": {
                "prob_over_6": prob_gt_6,
                "prob_6_or_less": prob_le_6,
                "recommendation": "MAS_DE_6" if prob_gt_6 >= 50.0 else "6_O_MENOS"
            },
            "confidence": confidence,
            "upset_alert": upset_alert,
            "vegas_spread_home": round(vegas_val, 1) if vegas_val is not None else None,
            "factors": factors
        })

    output = {
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "season": current_season,
        "week": target_week,
        "simulations_per_game": 10000,
        "model_metrics": {
            "validation_accuracy_pct": round(val_acc, 1),
            "validation_mae_pts": round(val_mae, 2),
            "residual_sigma": round(sigma, 2),
            "training_games": int(len(hist))
        },
        "games": predictions
    }

    with open("predicciones.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"Listo: predicciones.json generado para Temporada {current_season}, Semana {target_week} ({len(predictions)} partidos).")


if __name__ == "__main__":
    main()
