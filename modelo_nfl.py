import json
import math
import datetime
import numpy as np
import pandas as pd
import requests
from scipy.stats import norm
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import brier_score_loss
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

# Coordenadas (lat, lon) de los 32 estadios de la NFL
STADIUM_COORDS = {
    "ARI": (33.5276, -112.2626),  # State Farm Stadium
    "ATL": (33.7554, -84.4008),   # Mercedes-Benz Stadium
    "BAL": (39.2780, -76.6227),   # M&T Bank Stadium
    "BUF": (42.7738, -78.7870),   # Highmark Stadium
    "CAR": (35.2258, -80.8528),   # Bank of America Stadium
    "CHI": (41.8623, -87.6167),   # Soldier Field
    "CIN": (39.0955, -84.5161),   # Paycor Stadium
    "CLE": (41.5061, -81.6995),   # Huntington Bank Field
    "DAL": (32.7473, -97.0945),   # AT&T Stadium
    "DEN": (39.7439, -105.0201),  # Empower Field at Mile High
    "DET": (42.3400, -83.0456),   # Ford Field
    "GB":  (44.5013, -88.0622),   # Lambeau Field
    "HOU": (29.6847, -95.4107),   # NRG Stadium
    "IND": (39.7601, -86.1639),   # Lucas Oil Stadium
    "JAX": (30.3239, -81.6373),   # EverBank Stadium
    "KC":  (39.0489, -94.4839),   # GEHA Field at Arrowhead Stadium
    "LA":  (33.9535, -118.3392),  # SoFi Stadium
    "LAC": (33.9535, -118.3392),  # SoFi Stadium
    "LV":  (36.0909, -115.1833),  # Allegiant Stadium
    "MIA": (25.9580, -80.2389),   # Hard Rock Stadium
    "MIN": (44.9736, -93.2575),   # U.S. Bank Stadium
    "NE":  (42.0909, -71.2643),   # Gillette Stadium
    "NO":  (29.9511, -90.0812),   # Caesars Superdome
    "NYG": (40.8128, -74.0742),   # MetLife Stadium
    "NYJ": (40.8128, -74.0742),   # MetLife Stadium
    "PHI": (39.9008, -75.1675),   # Lincoln Financial Field
    "PIT": (40.4468, -80.0158),   # Acrisure Stadium
    "SEA": (47.5952, -122.3316),  # Lumen Field
    "SF":  (37.4032, -121.9698),  # Levi's Stadium
    "TB":  (27.9759, -82.5033),   # Raymond James Stadium
    "TEN": (36.1665, -86.7713),   # Nissan Stadium
    "WAS": (38.9076, -76.8645),   # Northwest Stadium
}

KEY_INJURY_POSITIONS = {
    "QB", "WR", "RB", "TE", "CB",
    "OL", "OT", "OG", "C", "G", "T",
    "EDGE", "DE", "OLB", "LB"
}

INJURY_STATUS_RANK = {"Out": 0, "Doubtful": 1, "Questionable": 2}
INJURY_POS_RANK = {
    "QB": 0, "WR": 1, "RB": 2, "TE": 3, "CB": 4,
    "EDGE": 5, "DE": 5, "OLB": 5,
    "OT": 6, "T": 6, "OL": 6, "OG": 7, "G": 7, "C": 7, "LB": 8
}


def norm_team(code):
    if pd.isna(code):
        return ""
    c = str(code).strip().upper()
    return NORMALIZE_TEAM.get(c, c)


def sanitize_json(obj):
    """Elimina recursivamente valores NaN, Infinity o -Infinity antes de serializar."""
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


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


def load_qb_elos(min_season):
    """Fuente 1a: QB Elo individual desde greerreNFL/nfeloqb."""
    url = "https://raw.githubusercontent.com/greerreNFL/nfeloqb/main/qb_elos.csv"
    try:
        qb = pd.read_csv(url, low_memory=False)
        qb = qb[qb["season"] >= min_season].copy()
        qb["home_team"] = qb["team1"].apply(norm_team)
        qb["away_team"] = qb["team2"].apply(norm_team)
        qb["season"] = pd.to_numeric(qb["season"], errors="coerce")
        qb["week"] = pd.to_numeric(qb["week"], errors="coerce")
        qb = qb.dropna(subset=["season", "week"])
        qb["season"] = qb["season"].astype(int)
        qb["week"] = qb["week"].astype(int)
        qb["home_qb"] = qb["qb1"].fillna("").astype(str).str.strip()
        qb["away_qb"] = qb["qb2"].fillna("").astype(str).str.strip()
        qb["home_qb_elo"] = pd.to_numeric(qb["qb1_value_pre"], errors="coerce")
        qb["away_qb_elo"] = pd.to_numeric(qb["qb2_value_pre"], errors="coerce")
        qb["qb_elo_diff"] = qb["home_qb_elo"] - qb["away_qb_elo"]
        cols = ["season", "week", "home_team", "away_team", "home_qb", "away_qb", "home_qb_elo", "away_qb_elo", "qb_elo_diff"]
        qb = qb[cols].drop_duplicates(subset=["season", "week", "home_team", "away_team"], keep="last")
        print(f"QB Elo cargado: {len(qb)} partidos desde nfeloqb")
        return qb
    except Exception as e:
        print(f"Aviso: no se pudo cargar nfeloqb ({e}). Usando fallback seguro.")
        return pd.DataFrame()


def load_nfelo_consensus(min_season):
    """Fuente 1b: Consenso externo desde greerreNFL/nfelo."""
    url = "https://raw.githubusercontent.com/greerreNFL/nfelo/main/output_data/nfelo_games.csv"
    try:
        nf = pd.read_csv(url, low_memory=False)
        parsed = nf["game_id"].astype(str).str.split("_", expand=True)
        if parsed.shape[1] < 4:
            raise ValueError("Formato inesperado de game_id en nfelo_games.csv")
        nf["season"] = pd.to_numeric(parsed[0], errors="coerce")
        nf["week"] = pd.to_numeric(parsed[1], errors="coerce")
        nf["away_team"] = parsed[2].apply(norm_team)
        nf["home_team"] = parsed[3].apply(norm_team)
        nf = nf.dropna(subset=["season", "week"])
        nf["season"] = nf["season"].astype(int)
        nf["week"] = nf["week"].astype(int)
        nf = nf[nf["season"] >= min_season].copy()

        prob_close = pd.to_numeric(nf.get("nfelo_home_probability_close"), errors="coerce")
        prob_open = pd.to_numeric(nf.get("nfelo_home_probability_open"), errors="coerce")
        nf["nfelo_home_prob"] = prob_close.fillna(prob_open) * 100.0
        cols = ["season", "week", "home_team", "away_team", "nfelo_home_prob"]
        nf = nf[cols].drop_duplicates(subset=["season", "week", "home_team", "away_team"], keep="last")
        print(f"Consenso nfelo cargado: {len(nf)} partidos")
        return nf
    except Exception as e:
        print(f"Aviso: no se pudo cargar nfelo ({e}). Usando fallback seguro.")
        return pd.DataFrame()


def load_injuries_for_week(season, week):
    """Fuente 1c: Reporte oficial de lesiones desde nflverse-data."""
    url = f"https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{season}.parquet"
    try:
        inj = pd.read_parquet(url)
        inj["team"] = inj["team"].apply(norm_team)
        inj["week"] = pd.to_numeric(inj["week"], errors="coerce")
        inj = inj[(inj["week"] == week)].copy()
        inj = inj[inj["report_status"].isin(INJURY_STATUS_RANK.keys())].copy()
        inj["position"] = inj["position"].fillna("").astype(str).str.upper().str.strip()
        inj = inj[inj["position"].isin(KEY_INJURY_POSITIONS)].copy()

        if inj.empty:
            print(f"Lesiones {season} Semana {week}: 0 bajas clave reportadas")
            return {}

        inj["status_rank"] = inj["report_status"].map(INJURY_STATUS_RANK).fillna(9)
        inj["pos_rank"] = inj["position"].map(INJURY_POS_RANK).fillna(9)
        inj = inj.sort_values(["team", "status_rank", "pos_rank", "full_name"])

        by_team = {}
        for team, grp in inj.groupby("team"):
            players = []
            for _, r in grp.head(5).iterrows():
                players.append({
                    "name": str(r.get("full_name", "")).strip(),
                    "position": str(r.get("position", "")).strip(),
                    "status": str(r.get("report_status", "")).strip()
                })
            by_team[team] = players
        print(f"Lesiones cargadas: {season} Semana {week} ({len(by_team)} equipos con bajas clave)")
        return by_team
    except Exception as e:
        print(f"Aviso: no se pudo cargar reporte de lesiones {season} ({e}). Usando fallback seguro.")
        return {}


def fetch_stadium_weather(row, weather_cache):
    """Fuente 1d: Clima real del estadio via Open-Meteo (sin API Key)."""
    roof = str(row.get("roof", "")).strip().lower() if pd.notna(row.get("roof")) else ""
    if roof in ("dome", "closed"):
        return {
            "roof": roof,
            "summary": "Techado (sin impacto)",
            "temp_c": None,
            "wind_kmh": None,
            "precip_prob_pct": None,
            "weather_impact": "BAJO"
        }

    home_abbr = row["home_team"]
    gameday = row.get("gameday")
    gametime = str(row.get("gametime", "13:00")) if pd.notna(row.get("gametime")) else "13:00"
    coords = STADIUM_COORDS.get(home_abbr)

    if coords is None or pd.isna(gameday):
        return {
            "roof": roof or "desconocido",
            "summary": "No disponible",
            "temp_c": None,
            "wind_kmh": None,
            "precip_prob_pct": None,
            "weather_impact": "BAJO"
        }

    game_date = gameday.date()
    today_utc = datetime.datetime.now(datetime.timezone.utc).date()
    days_ahead = (game_date - today_utc).days

    # Open-Meteo forecast aplica para partidos proximos (hoy y proximos 7 dias)
    if -1 <= days_ahead <= 7:
        try:
            hour = int(gametime.split(":")[0]) if ":" in gametime else 13
            hour = max(0, min(23, hour))
            date_str = game_date.isoformat()
            cache_key = (home_abbr, date_str, hour)
            if cache_key in weather_cache:
                return weather_cache[cache_key]

            lat, lon = coords
            url = "https://api.open-meteo.com/v1/forecast"
            params = {
                "latitude": lat,
                "longitude": lon,
                "hourly": "temperature_2m,wind_speed_10m,precipitation_probability,precipitation,snowfall",
                "timezone": "America/New_York",
                "start_date": date_str,
                "end_date": date_str,
            }
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            hourly = data.get("hourly", {})
            times = hourly.get("time", [])
            target_ts = f"{date_str}T{hour:02d}:00"
            idx = times.index(target_ts) if target_ts in times else min(hour, max(0, len(times) - 1))

            temp_c = hourly.get("temperature_2m", [None])[idx]
            wind_kmh = hourly.get("wind_speed_10m", [None])[idx]
            precip_prob = hourly.get("precipitation_probability", [None])[idx]
            precip_mm = hourly.get("precipitation", [0.0])[idx] or 0.0
            snow_cm = hourly.get("snowfall", [0.0])[idx] or 0.0

            temp_c = round(float(temp_c), 1) if temp_c is not None else None
            wind_kmh = round(float(wind_kmh), 1) if wind_kmh is not None else None
            precip_prob = int(round(float(precip_prob))) if precip_prob is not None else None

            if (wind_kmh is not None and wind_kmh >= 24.0) or (precip_prob is not None and precip_prob >= 60) or precip_mm >= 2.5 or snow_cm > 0:
                impact = "ALTO"
            elif (wind_kmh is not None and wind_kmh >= 15.0) or (precip_prob is not None and precip_prob >= 35) or (temp_c is not None and (temp_c <= 2.0 or temp_c >= 33.0)):
                impact = "MODERADO"
            else:
                impact = "BAJO"

            parts = []
            if temp_c is not None:
                parts.append(f"{temp_c:.1f}°C")
            if wind_kmh is not None:
                parts.append(f"Viento {wind_kmh:.1f} km/h")
            if precip_prob is not None:
                parts.append(f"Precip {precip_prob}%")
            summary = " · ".join(parts) if parts else "Abierto (sin datos)"

            result = {
                "roof": roof or "outdoors",
                "summary": summary,
                "temp_c": temp_c,
                "wind_kmh": wind_kmh,
                "precip_prob_pct": precip_prob,
                "weather_impact": impact
            }
            weather_cache[cache_key] = result
            return result
        except Exception as e:
            print(f"Aviso: Open-Meteo fallo para {home_abbr} ({date_str}): {e}")

    # Fallback para partidos pasados o fuera de ventana de 7 dias: usar datos de games.csv si existen
    hist_temp_f = row.get("temp")
    hist_wind_mph = row.get("wind")
    temp_c = round((float(hist_temp_f) - 32.0) * 5.0 / 9.0, 1) if pd.notna(hist_temp_f) else None
    wind_kmh = round(float(hist_wind_mph) * 1.60934, 1) if pd.notna(hist_wind_mph) else None

    if wind_kmh is not None and wind_kmh >= 24.0:
        impact = "ALTO"
    elif (wind_kmh is not None and wind_kmh >= 15.0) or (temp_c is not None and (temp_c <= 2.0 or temp_c >= 33.0)):
        impact = "MODERADO"
    else:
        impact = "BAJO"

    parts = []
    if temp_c is not None:
        parts.append(f"{temp_c:.1f}°C")
    if wind_kmh is not None:
        parts.append(f"Viento {wind_kmh:.1f} km/h")
    summary = " · ".join(parts) if parts else ("Abierto (fuera de pronóstico)" if days_ahead > 7 else "Abierto (sin datos)")

    return {
        "roof": roof or "outdoors",
        "summary": summary,
        "temp_c": temp_c,
        "wind_kmh": wind_kmh,
        "precip_prob_pct": None,
        "weather_impact": impact
    }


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


def make_ensemble():
    ridge = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=15.0))])
    xgb = XGBRegressor(
        n_estimators=140, max_depth=3, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=42
    )
    return ridge, xgb


COMMON_NFL_SCORES = {
    0, 3, 6, 7, 10, 13, 14, 16, 17, 20, 21, 23, 24,
    27, 28, 30, 31, 34, 35, 38, 41, 42
}
FORBIDDEN_NFL_SCORES = {1, 2, 4, 5}
KEY_MARGIN_BONUS = {3: -0.6, 7: -0.55, 6: -0.35, 10: -0.4, 14: -0.25, 13: -0.1, 17: -0.15}


def pick_realistic_nfl_score(total_est, pred_margin):
    """Convierte total y margen proyectado a un marcador entero realista de NFL."""
    target_total = float(np.clip(total_est, 24.0, 62.0))
    target_margin = float(pred_margin)
    home_wins = target_margin >= 0

    best_pair = (20, 17) if home_wins else (17, 20)
    best_cost = 1e9

    max_pts = min(55, int(round(target_total * 0.85)) + 10)
    for h in range(0, max_pts + 1):
        if h in FORBIDDEN_NFL_SCORES:
            continue
        h_pen = 0.0 if h in COMMON_NFL_SCORES else 1.2
        for a in range(0, max_pts + 1):
            if a in FORBIDDEN_NFL_SCORES:
                continue
            if home_wins and h <= a:
                continue
            if (not home_wins) and a <= h:
                continue
            a_pen = 0.0 if a in COMMON_NFL_SCORES else 1.2
            diff = h - a
            tot = h + a
            m_pen = KEY_MARGIN_BONUS.get(abs(diff), 0.15)
            cost = (
                1.6 * abs(diff - target_margin)
                + 0.7 * abs(tot - target_total)
                + h_pen + a_pen + m_pen
            )
            if cost < best_cost:
                best_cost = cost
                best_pair = (h, a)

    return int(best_pair[0]), int(best_pair[1]), int(abs(best_pair[0] - best_pair[1]))


def evaluate_feature_set(hist, feature_list):
    X = hist[feature_list].fillna(0.0)
    y = hist["result"].astype(float)
    totals = hist["total_line"].fillna(44.5).values if "total_line" in hist.columns else np.full(len(hist), 44.5)
    split = int(len(hist) * 0.80)
    X_tr, X_val = X.iloc[:split], X.iloc[split:]
    y_tr, y_val = y.iloc[:split], y.iloc[split:]
    tot_val = totals[split:]

    ridge, xgb = make_ensemble()
    ridge.fit(X_tr, y_tr)
    xgb.fit(X_tr, y_tr)

    val_pred = 0.55 * ridge.predict(X_val) + 0.45 * xgb.predict(X_val)
    residuals = y_val.values - val_pred
    sigma = float(np.clip(np.std(residuals), 12.0, 14.5))
    val_acc = float(np.mean((val_pred > 0) == (y_val.values > 0)) * 100.0)
    val_mae = float(np.mean(np.abs(residuals)))

    y_val_bin = (y_val.values > 0).astype(int)
    raw_probs = norm.cdf(val_pred / sigma)
    brier_raw = float(brier_score_loss(y_val_bin, raw_probs))

    # Calibracion Platt (sigmoide) ajustada SOLO en particion interna de X_tr (sin fuga)
    inner = int(len(X_tr) * 0.75)
    r_in, x_in = make_ensemble()
    r_in.fit(X_tr.iloc[:inner], y_tr.iloc[:inner])
    x_in.fit(X_tr.iloc[:inner], y_tr.iloc[:inner])
    p_cal_tr = 0.55 * r_in.predict(X_tr.iloc[inner:]) + 0.45 * x_in.predict(X_tr.iloc[inner:])
    y_cal_tr = (y_tr.iloc[inner:].values > 0).astype(int)

    cal_lr = LogisticRegression()
    cal_lr.fit(p_cal_tr.reshape(-1, 1), y_cal_tr)
    platt_probs = cal_lr.predict_proba(val_pred.reshape(-1, 1))[:, 1]
    brier_platt = float(brier_score_loss(y_val_bin, platt_probs))

    # Comparativa margin_tiebreaker (>6 vs <=6): Normal MC vs Empirico (LOO)
    rng_cmp = np.random.default_rng(42)
    actual_gt6 = np.abs(y_val.values) > 6
    hits_norm, hits_emp = [], []
    for i in range(len(val_pred)):
        pm = float(val_pred[i])
        sims_n = rng_cmp.normal(loc=pm, scale=sigma, size=4000)
        hits_norm.append((np.mean(np.abs(sims_n) > 6.5) >= 0.5) == bool(actual_gt6[i]))

        res_pool = np.delete(residuals, i)
        scale = float(np.clip(1.0 + (tot_val[i] - 44.5) * 0.008, 0.90, 1.12))
        sims_e = np.rint(pm + rng_cmp.choice(res_pool, size=4000, replace=True) * scale)
        hits_emp.append((np.mean(np.abs(sims_e) > 6) >= 0.5) == bool(actual_gt6[i]))

    return {
        "val_acc": val_acc,
        "val_mae": val_mae,
        "sigma": sigma,
        "residuals": residuals,
        "brier_raw": brier_raw,
        "brier_platt": brier_platt,
        "cal_model": cal_lr,
        "margin_6_acc_normal": float(np.mean(hits_norm) * 100.0),
        "margin_6_acc_empirical": float(np.mean(hits_emp) * 100.0)
    }


def compute_season_record(df, current_season, features, empirical_residuals):
    """Track record semanal walk-forward e historial por semana (sin fuga temporal)."""
    season_games = df[df["season"] == current_season].copy()
    finished = season_games[season_games["result"].notna()].copy()
    if finished.empty:
        return {
            "season": int(current_season),
            "season_correct": 0,
            "season_total": 0,
            "season_accuracy_pct": 0.0,
            "season_correct_margin_6": 0,
            "last_completed_week": None,
            "last_week_correct": 0,
            "last_week_total": 0,
            "last_week_accuracy_pct": 0.0
        }, []

    # Semana mas reciente completamente terminada
    week_unplayed = season_games.groupby("week")["home_score"].apply(lambda s: s.isna().sum())
    completed_weeks = sorted([int(w) for w, cnt in week_unplayed.items() if cnt == 0])
    last_completed_week = completed_weeks[-1] if completed_weeks else int(finished["week"].max())

    total_correct = 0
    total_correct_m6 = 0
    total_games = 0
    last_week_correct = 0
    last_week_total = 0
    season_history = []
    rng_wf = np.random.default_rng(1000 + int(current_season))

    for wk in sorted(finished["week"].unique()):
        train_df = df[
            ((df["season"] < current_season) | ((df["season"] == current_season) & (df["week"] < wk)))
            & (df["result"].notna())
        ]
        test_df = finished[finished["week"] == wk]
        if len(train_df) < 100 or test_df.empty:
            continue

        ridge, xgb = make_ensemble()
        X_tr = train_df[features].fillna(0.0)
        y_tr = train_df["result"].astype(float)
        X_te = test_df[features].fillna(0.0)
        y_te = test_df["result"].astype(float).values
        tot_te = test_df["total_line"].fillna(44.5).values if "total_line" in test_df.columns else np.full(len(test_df), 44.5)

        ridge.fit(X_tr, y_tr)
        xgb.fit(X_tr, y_tr)
        preds = 0.55 * ridge.predict(X_te) + 0.45 * xgb.predict(X_te)

        hits = int(np.sum((preds > 0) == (y_te > 0)))
        n = int(len(y_te))
        wk_mae = float(np.mean(np.abs(y_te - preds)))

        # Acierto en margen > 6 vs <= 6 usando muestreo empirico de residuos
        m6_hits = 0
        for idx_g in range(n):
            scale = float(np.clip(1.0 + (tot_te[idx_g] - 44.5) * 0.008, 0.90, 1.12))
            sims_e = np.rint(preds[idx_g] + rng_wf.choice(empirical_residuals, size=2000, replace=True) * scale)
            pred_gt6 = bool(np.mean(np.abs(sims_e) > 6) >= 0.5)
            actual_gt6 = bool(abs(y_te[idx_g]) > 6)
            if pred_gt6 == actual_gt6:
                m6_hits += 1

        total_correct += hits
        total_correct_m6 += m6_hits
        total_games += n

        if int(wk) == last_completed_week:
            last_week_correct = hits
            last_week_total = n

        season_history.append({
            "week": int(wk),
            "games_played": n,
            "correct_winners": hits,
            "accuracy_pct": round(hits / n * 100.0, 1) if n > 0 else 0.0,
            "correct_margin_6": m6_hits,
            "mae_pts": round(wk_mae, 2)
        })

    season_record = {
        "season": int(current_season),
        "season_correct": int(total_correct),
        "season_total": int(total_games),
        "season_accuracy_pct": round(total_correct / total_games * 100.0, 1) if total_games > 0 else 0.0,
        "season_correct_margin_6": int(total_correct_m6),
        "last_completed_week": int(last_completed_week),
        "last_week_correct": int(last_week_correct),
        "last_week_total": int(last_week_total),
        "last_week_accuracy_pct": round(last_week_correct / last_week_total * 100.0, 1) if last_week_total > 0 else 0.0
    }
    return season_record, season_history


def compute_consensus(model_home_prob, pred_margin, vegas_val, nfelo_home_prob):
    """Compara ganador de Nuestro Modelo vs. Vegas vs. nfelo."""
    model_pick = "HOME" if pred_margin >= 0 else "AWAY"
    vegas_pick = ("HOME" if vegas_val > 0 else ("AWAY" if vegas_val < 0 else None)) if vegas_val is not None else None
    nfelo_pick = ("HOME" if nfelo_home_prob > 50.0 else ("AWAY" if nfelo_home_prob < 50.0 else None)) if nfelo_home_prob is not None else None

    picks = [p for p in [model_pick, vegas_pick, nfelo_pick] if p is not None]
    if len(picks) == 3:
        if picks[0] == picks[1] == picks[2]:
            label = "UNANIME"
        else:
            # 2 de 3 coinciden; si ademas hay choque fuerte de probabilidad/spread -> DIVIDIDO
            strong_clash = False
            if vegas_val is not None and abs(vegas_val) >= 2.5 and vegas_pick != model_pick:
                strong_clash = True
            if nfelo_home_prob is not None and abs(model_home_prob - nfelo_home_prob) >= 12.0 and nfelo_pick != model_pick:
                strong_clash = True
            label = "DIVIDIDO" if strong_clash else "MAYORIA"
    elif len(picks) == 2:
        label = "UNANIME" if picks[0] == picks[1] else "DIVIDIDO"
    else:
        label = "MAYORIA"

    return label, {
        "model": model_pick,
        "vegas": vegas_pick,
        "nfelo": nfelo_pick
    }


def main():
    games = load_games()
    current_season = int(games["season"].max())
    min_season = current_season - 5
    # Usar ultimas 5 temporadas para Elo y ultimas 4 para PBP detallado
    games = games[games["season"] >= min_season].copy().reset_index(drop=True)
    games = compute_elo(games)

    pbp_seasons = list(range(current_season - 3, current_season + 1))
    off_stats, def_stats = load_pbp_team_stats(pbp_seasons)
    df = build_features(games, off_stats, def_stats)

    # Integrar fuentes externas 1a (nfeloqb) y 1b (nfelo consenso)
    qb_df = load_qb_elos(min_season)
    if not qb_df.empty:
        df = df.merge(qb_df, on=["season", "week", "home_team", "away_team"], how="left")
    else:
        for col in ["home_qb", "away_qb"]:
            df[col] = ""
        for col in ["home_qb_elo", "away_qb_elo", "qb_elo_diff"]:
            df[col] = np.nan

    nf_df = load_nfelo_consensus(min_season)
    if not nf_df.empty:
        df = df.merge(nf_df, on=["season", "week", "home_team", "away_team"], how="left")
    else:
        df["nfelo_home_prob"] = np.nan

    base_features = [
        "diff_elo", "diff_pass_off", "diff_rush_off",
        "diff_pass_def", "diff_rush_def", "diff_success",
        "diff_rest", "vegas_margin_filled"
    ]

    # Entrenamiento solo con partidos terminados de las ultimas 4 temporadas
    hist = df[(df["season"] >= current_season - 3) & (df["result"].notna())].copy()
    base_eval = evaluate_feature_set(hist, base_features)

    # Regla de oro: solo meter qb_elo_diff al ensamble si mejora/no degrada la validacion
    qb_coverage = hist["qb_elo_diff"].notna().mean() if "qb_elo_diff" in hist.columns else 0.0
    qb_elo_in_ensemble = False
    features = list(base_features)
    best_eval = base_eval

    if qb_coverage >= 0.5:
        cand_features = base_features + ["qb_elo_diff"]
        cand_eval = evaluate_feature_set(hist, cand_features)
        if cand_eval["val_acc"] >= base_eval["val_acc"] and cand_eval["val_mae"] <= base_eval["val_mae"]:
            features = cand_features
            best_eval = cand_eval
            qb_elo_in_ensemble = True
            print(
                f"QB Elo INTEGRADO en ensamble: acc {base_eval['val_acc']:.2f}% -> {cand_eval['val_acc']:.2f}%, "
                f"MAE {base_eval['val_mae']:.3f} -> {cand_eval['val_mae']:.3f}"
            )
        else:
            print(
                f"QB Elo dejado solo INFORMATIVO (no supero base): acc {cand_eval['val_acc']:.2f}% vs {base_eval['val_acc']:.2f}%, "
                f"MAE {cand_eval['val_mae']:.3f} vs {base_eval['val_mae']:.3f}"
            )

    val_acc = best_eval["val_acc"]
    val_mae = best_eval["val_mae"]
    sigma = best_eval["sigma"]
    empirical_residuals = best_eval["residuals"]
    brier_before = base_eval["brier_raw"]
    brier_platt = best_eval["brier_platt"]
    brier_raw_selected = best_eval["brier_raw"]
    use_platt = brier_platt < brier_raw_selected
    brier_after = brier_platt if use_platt else brier_raw_selected
    cal_model = best_eval["cal_model"]

    # Reentrenar con el 100% del historial disponible
    X = hist[features].fillna(0.0)
    y = hist["result"].astype(float)
    ridge, xgb = make_ensemble()
    ridge.fit(X, y)
    xgb.fit(X, y)

    # Track record semanal walk-forward e historial por semana de la temporada actual
    season_record, season_history = compute_season_record(df, current_season, features, empirical_residuals)

    # Detectar semana activa actual
    season_df = df[df["season"] == current_season].copy()
    unplayed = season_df[season_df["home_score"].isna()]
    target_week = int(unplayed["week"].min()) if not unplayed.empty else int(season_df["week"].max())
    week_df = season_df[season_df["week"] == target_week].copy()

    # Fuente 1c: lesiones de la semana activa
    injuries_by_team = load_injuries_for_week(current_season, target_week)
    weather_cache = {}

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

        # Clima real del estadio (se consulta antes del MC para ajustar dispersion)
        weather = fetch_stadium_weather(row, weather_cache)
        weather_impact = weather["weather_impact"]
        total_est = float(row["total_line"]) if ("total_line" in row and pd.notna(row["total_line"])) else 44.5

        # 10,000 simulaciones Monte Carlo con residuos empiricos reales (captura key numbers enteros NFL)
        weather_mult = 1.06 if weather_impact == "ALTO" else (1.02 if weather_impact == "MODERADO" else 1.0)
        scale_factor = float(np.clip((1.0 + (total_est - 44.5) * 0.008) * weather_mult, 0.90, 1.15))
        emp_sims = np.rint(pred_margin + rng.choice(empirical_residuals, size=10000, replace=True) * scale_factor)

        # Mantener intactas las probabilidades de ganador calibradas con Platt
        if use_platt:
            home_win_prob = float(cal_model.predict_proba(np.array([[pred_margin]]))[0, 1] * 100.0)
        else:
            home_win_prob = float(np.mean(emp_sims > 0) * 100.0)
        home_win_prob = round(float(np.clip(home_win_prob, 1.0, 99.0)), 1)
        away_win_prob = round(100.0 - home_win_prob, 1)

        # Probabilidad de desempate: mas de 6 pts (>=7) vs 6 o menos (<=6)
        prob_gt_6 = round(float(np.mean(np.abs(emp_sims) > 6) * 100.0), 1)
        prob_le_6 = round(100.0 - prob_gt_6, 1)
        margin_rec = "MAS_DE_6" if prob_gt_6 >= 50.0 else "6_O_MENOS"

        # Marcador entero realista de NFL coherente con predicted_margin_home y total_line
        proj_home, proj_away, proj_diff = pick_realistic_nfl_score(total_est, pred_margin)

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
        if qb_elo_in_ensemble and "qb_elo_diff" in c:
            factors.append({"label": "Ventaja QB Elo", "points": round(float(c["qb_elo_diff"]), 2)})

        h_code = row["home_team"]
        a_code = row["away_team"]
        winner_code = h_code if pred_margin >= 0 else a_code

        # Alerta de Upset: cuando el modelo de EPA/Elo discrepa fuerte contra Vegas
        vegas_val = float(row["vegas_margin"]) if pd.notna(row["vegas_margin"]) else None
        upset_alert = False
        if vegas_val is not None and abs(vegas_val) >= 2.5:
            if (vegas_val > 0 and pred_margin < 0.5) or (vegas_val < 0 and pred_margin > -0.5):
                upset_alert = True

        # Datos de nfelo y consenso
        nfelo_prob = round(float(row["nfelo_home_prob"]), 1) if pd.notna(row.get("nfelo_home_prob")) else None
        consensus, consensus_picks = compute_consensus(home_win_prob, pred_margin, vegas_val, nfelo_prob)
        if consensus == "DIVIDIDO":
            upset_alert = True

        # Datos de QB Elo
        home_qb_name = str(row["home_qb"]).strip() if pd.notna(row.get("home_qb")) and str(row["home_qb"]).strip() else None
        away_qb_name = str(row["away_qb"]).strip() if pd.notna(row.get("away_qb")) and str(row["away_qb"]).strip() else None
        home_qb_elo = round(float(row["home_qb_elo"]), 1) if pd.notna(row.get("home_qb_elo")) else None
        away_qb_elo = round(float(row["away_qb_elo"]), 1) if pd.notna(row.get("away_qb_elo")) else None
        qb_elo_diff = round(float(row["qb_elo_diff"]), 1) if pd.notna(row.get("qb_elo_diff")) else None

        # Lesiones clave
        game_injuries = {
            "home": injuries_by_team.get(h_code, []),
            "away": injuries_by_team.get(a_code, [])
        }

        # Resultado real y acierto para partidos terminados
        is_final = pd.notna(row["home_score"]) and pd.notna(row["away_score"])
        if is_final:
            hs_int = int(round(float(row["home_score"])))
            as_int = int(round(float(row["away_score"])))
            actual_score = {"home": hs_int, "away": as_int}
            actual_margin_home = hs_int - as_int
            model_hit_winner = bool((pred_margin >= 0) == (actual_margin_home > 0)) if actual_margin_home != 0 else False
            model_hit_margin_6 = bool((margin_rec == "MAS_DE_6") == (abs(actual_margin_home) > 6))
        else:
            actual_score = None
            actual_margin_home = None
            model_hit_winner = None
            model_hit_margin_6 = None

        predictions.append({
            "game_id": str(row["game_id"]),
            "gameday": row["gameday"].strftime("%Y-%m-%d") if pd.notna(row["gameday"]) else "",
            "gametime": str(row["gametime"]) if "gametime" in row and pd.notna(row["gametime"]) else "",
            "status": "FINAL" if is_final else "PROGRAMADO",
            "home_abbr": h_code,
            "home_name": TEAM_NICKNAMES.get(h_code, h_code),
            "away_abbr": a_code,
            "away_name": TEAM_NICKNAMES.get(a_code, a_code),
            "home_elo": round(float(row["home_elo"]), 1),
            "away_elo": round(float(row["away_elo"]), 1),
            "home_qb": home_qb_name,
            "away_qb": away_qb_name,
            "home_qb_elo": home_qb_elo,
            "away_qb_elo": away_qb_elo,
            "qb_elo_diff": qb_elo_diff,
            "home_win_prob": home_win_prob,
            "away_win_prob": away_win_prob,
            "nfelo_home_prob": nfelo_prob,
            "consensus": consensus,
            "consensus_picks": consensus_picks,
            "predicted_winner_abbr": winner_code,
            "predicted_winner_name": TEAM_NICKNAMES.get(winner_code, winner_code),
            "predicted_margin_home": round(float(pred_margin), 2),
            "projected_score": {"home": proj_home, "away": proj_away},
            "projected_diff": proj_diff,
            "margin_tiebreaker": {
                "prob_over_6": prob_gt_6,
                "prob_6_or_less": prob_le_6,
                "recommendation": margin_rec
            },
            "actual_score": actual_score,
            "actual_margin_home": actual_margin_home,
            "model_hit_winner": model_hit_winner,
            "model_hit_margin_6": model_hit_margin_6,
            "confidence": confidence,
            "upset_alert": upset_alert,
            "vegas_spread_home": round(vegas_val, 1) if vegas_val is not None else None,
            "injuries": game_injuries,
            "weather": weather,
            "weather_impact": weather_impact,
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
            "training_games": int(len(hist)),
            "brier_score_before": round(brier_before, 5),
            "brier_score_after": round(brier_after, 5),
            "calibration_method": "platt_sigmoid" if use_platt else "normal_sigma",
            "qb_elo_in_ensemble": qb_elo_in_ensemble,
            "margin_6_acc_normal_pct": round(best_eval["margin_6_acc_normal"], 1),
            "margin_6_acc_empirical_pct": round(best_eval["margin_6_acc_empirical"], 1)
        },
        "season_record": season_record,
        "season_history": season_history,
        "games": predictions
    }

    output = sanitize_json(output)
    with open("predicciones.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, allow_nan=False)

    print(
        f"Listo: predicciones.json generado para Temporada {current_season}, Semana {target_week} "
        f"({len(predictions)} partidos)."
    )
    print(
        f"Validacion: acc={val_acc:.1f}%, MAE={val_mae:.2f} pts, "
        f"Brier {brier_before:.5f} -> {brier_after:.5f} ({'Platt' if use_platt else 'Sigma'}) | "
        f"Margin-6 Normal={best_eval['margin_6_acc_normal']:.1f}% vs Empirico={best_eval['margin_6_acc_empirical']:.1f}%"
    )
    print(
        f"Season Record {current_season}: {season_record['season_correct']}/{season_record['season_total']} "
        f"({season_record['season_accuracy_pct']}%) | Margin-6={season_record['season_correct_margin_6']}/{season_record['season_total']} | "
        f"Ultima semana completa (W{season_record['last_completed_week']}): "
        f"{season_record['last_week_correct']}/{season_record['last_week_total']} ({season_record['last_week_accuracy_pct']}%)"
    )


if __name__ == "__main__":
    main()
