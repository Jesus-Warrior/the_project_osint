#!/usr/bin/env python3
"""triangulationv1 — posición estimada a partir de torres celulares.

Flujo: CSV de torres (formato OpenCellID) → torres más cercanas a la última ubicación
conocida → consulta a Unwired Labs (token en la variable UNWIRED_LABS_TOKEN) → ajuste
por mínimos cuadrados en un plano local (ENU) → mapa HTML con folium.

Notas:
  * La estimación consolidada está anclada a la posición de la API: las distancias del
    ajuste son torre→posición API, con incertidumbre por torre. Aporta geometría y un
    radio de incertidumbre, pero NO es una medición independiente de la API.
  * Usar solo con datos que estés autorizado a analizar.
"""
import argparse
import logging
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import requests
from scipy.optimize import least_squares

LOGGER = logging.getLogger("triangulation")
API_URL = "https://us1.unwiredlabs.com/v2/process.php"
DEFAULT_TOKEN_ENV = "UNWIRED_LABS_TOKEN"
EARTH_RADIUS_M = 6371008.8
COLUMNS = ["Radio", "MCC", "MNC", "LAC", "CellID", "Unit", "Lon", "Lat", "Range",
           "Samples", "Changeable", "Created", "Updated", "AverageSignal"]
REQUIRED = ["Radio", "MCC", "MNC", "LAC", "CellID", "Lon", "Lat"]


# ───────────── geodesia ─────────────
def haversine_m(lat1, lon1, lat2, lon2):
    """Distancia de círculo máximo en metros (admite escalares o arreglos)."""
    p1, p2 = np.radians(np.asarray(lat1, float)), np.radians(np.asarray(lat2, float))
    dl = np.radians(np.asarray(lon2, float) - np.asarray(lon1, float))
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def destination_point(lat, lon, bearing_deg, distance_m):
    """(lat, lon) a `distance_m` metros del punto dado, siguiendo el rumbo en grados."""
    d, b = distance_m / EARTH_RADIUS_M, math.radians(bearing_deg)
    p1, l1 = math.radians(lat), math.radians(lon)
    p2 = math.asin(max(-1.0, min(1.0, math.sin(p1) * math.cos(d) + math.cos(p1) * math.sin(d) * math.cos(b))))
    l2 = l1 + math.atan2(math.sin(b) * math.sin(d) * math.cos(p1), math.cos(d) - math.sin(p1) * math.sin(p2))
    return math.degrees(p2), (math.degrees(l2) + 540) % 360 - 180


def _to_enu(lat, lon, lat0, lon0):
    """Proyección plana local (este, norte) en metros alrededor de (lat0, lon0)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    east = EARTH_RADIUS_M * math.cos(math.radians(lat0)) * np.radians((lon - lon0 + 180) % 360 - 180)
    return east, EARTH_RADIUS_M * np.radians(lat - lat0)


def _from_enu(east, north, lat0, lon0):
    lat = lat0 + math.degrees(north / EARTH_RADIUS_M)
    return lat, lon0 + math.degrees(east / (EARTH_RADIUS_M * math.cos(math.radians(lat0))))


def validate_coordinates(text):
    parts = [p.strip() for p in str(text).split(",")]
    if len(parts) != 2:
        raise ValueError("Formato de coordenadas: 'lat,lon'")
    try:
        lat, lon = float(parts[0]), float(parts[1])
    except ValueError:
        raise ValueError(f"Coordenadas no numéricas: {text!r}") from None
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"Coordenadas fuera de rango: {text!r}")
    return lat, lon


# ───────────── trilateración ─────────────
def trilaterate(towers, distances, sigmas=None, initial_guess=None, bounds_m=None):
    """Mínimos cuadrados ponderados en un plano local. `towers`: [(lat, lon), ...]."""
    pts = np.asarray(towers, float).reshape(-1, 2)
    n = len(pts)
    if n < 3:
        raise ValueError("Se necesitan al menos 3 torres")
    d = np.asarray(distances, float)
    if d.shape != (n,) or not np.all(np.isfinite(d)) or np.any(d < 0):
        raise ValueError("Distancias inválidas: una por torre, finitas y no negativas")
    sg = np.ones(n) if sigmas is None else np.asarray(sigmas, float)
    if sg.shape != (n,) or not np.all(np.isfinite(sg)) or np.any(sg <= 0):
        raise ValueError("Las incertidumbres deben ser positivas y finitas, una por torre")
    if bounds_m is not None and not (math.isfinite(bounds_m) and bounds_m > 0):
        raise ValueError("bounds_m debe ser un número positivo")

    lat0, lon0 = initial_guess if initial_guess is not None else (pts[:, 0].mean(), pts[:, 1].mean())
    east, north = _to_enu(pts[:, 0], pts[:, 1], lat0, lon0)

    def residuals(x):
        return (np.hypot(x[0] - east, x[1] - north) - d) / sg

    kw = {} if bounds_m is None else {"bounds": ([-bounds_m, -bounds_m], [bounds_m, bounds_m])}
    sol = least_squares(residuals, np.zeros(2), **kw)
    rms = float(np.sqrt(np.mean((residuals(sol.x) * sg) ** 2)))
    lat, lon = _from_enu(sol.x[0], sol.x[1], lat0, lon0)
    return {"success": bool(sol.success), "lat": float(lat), "lon": float(lon), "rms_m": rms, "n_towers": n}


# ───────────── datos de torres ─────────────
def load_towers(path):
    """Carga un CSV OpenCellID (con o sin cabecera) descartando filas inválidas y duplicados."""
    with open(path, encoding="utf-8") as f:
        has_header = f.readline().strip().lower().startswith("radio")
    df = pd.read_csv(path) if has_header else pd.read_csv(path, header=None, names=COLUMNS)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas en el CSV: {missing}")
    for c in ("MCC", "MNC", "LAC", "CellID", "Lon", "Lat", "Range"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    ok = (df["MCC"].between(100, 999) & df["Lat"].between(-90, 90) & df["Lon"].between(-180, 180)
          & df[["MNC", "LAC", "CellID"]].notna().all(axis=1))
    out = df[ok].copy()
    for c in ("MCC", "MNC", "LAC", "CellID"):
        out[c] = out[c].astype("int64")
    out["Radio"] = out["Radio"].astype(str).str.upper()
    out["Range"] = out["Range"].fillna(1000.0) if "Range" in out else 1000.0
    out = out.drop_duplicates(subset=["Radio", "MCC", "MNC", "LAC", "CellID"]).reset_index(drop=True)
    LOGGER.info("Torres válidas: %d de %d filas", len(out), len(df))
    return out


def select_nearest_towers(towers, lat, lon, n):
    out = towers.copy()
    out["distance_m"] = haversine_m(lat, lon, out["Lat"].to_numpy(float), out["Lon"].to_numpy(float))
    return out.sort_values("distance_m", kind="stable").head(n).reset_index(drop=True)


# ───────────── API Unwired Labs ─────────────
def query_api(cells, token, session=None, retries=3, backoff=1.0, url=API_URL, timeout=15):
    """Una sola consulta con todas las celdas. Reintenta 429/5xx/red/JSON roto con espera exponencial;
    los errores de aplicación (status != ok) y las respuestas fuera de rango no se reintentan."""
    if len(cells) == 0:
        raise ValueError("No hay celdas que consultar")
    first = cells.iloc[0]
    if len(cells[["Radio", "MCC", "MNC"]].drop_duplicates()) > 1:
        LOGGER.warning("Celdas con distinto radio/MCC/MNC: se usan los de la primera")
    payload = {"token": token, "radio": str(first["Radio"]).lower(), "mcc": int(first["MCC"]),
               "mnc": int(first["MNC"]), "address": 0,
               "cells": [{"lac": int(r["LAC"]), "cid": int(r["CellID"])} for _, r in cells.iterrows()]}
    session = session or requests.Session()
    last_err = None
    for attempt in range(retries + 1):
        if attempt:
            wait = backoff * 2 ** (attempt - 1)
            LOGGER.warning("Reintento %d/%d en %.1f s (%s)", attempt, retries, wait, last_err)
            time.sleep(wait)
        LOGGER.info("Consultando la API con %d celdas (intento %d)", len(cells), attempt + 1)
        try:
            resp = session.post(url, json=payload, timeout=timeout)
        except requests.RequestException as e:
            last_err = f"{type(e).__name__}"
            continue
        if resp.status_code == 429 or resp.status_code >= 500:
            last_err = f"HTTP {resp.status_code}"
            continue
        try:
            resp.raise_for_status()
        except requests.HTTPError as e:
            raise RuntimeError(f"La API rechazó la solicitud: {e}") from e
        try:
            data = resp.json()
        except ValueError:
            last_err = "respuesta no JSON"
            continue
        return _parse_api(data, payload["radio"])
    raise RuntimeError(f"La API no respondió tras {retries + 1} intentos: {last_err}")


def _parse_api(data, radio):
    if not isinstance(data, dict):
        raise RuntimeError("Respuesta inesperada de la API")
    if data.get("status") != "ok":
        raise RuntimeError(f"La API respondió status='{data.get('status')}': {data.get('message', 'sin detalle')}")
    try:
        lat, lon, acc = (float(data[k]) for k in ("lat", "lon", "accuracy"))
    except (KeyError, TypeError, ValueError):
        raise RuntimeError("Respuesta de la API sin lat/lon/accuracy válidos") from None
    if not (all(map(math.isfinite, (lat, lon, acc))) and -90 <= lat <= 90 and -180 <= lon <= 180 and acc > 0):
        raise RuntimeError(f"Respuesta de la API fuera de rango: lat={lat}, lon={lon}, accuracy={acc}")
    return {"lat": lat, "lon": lon, "accuracy": acc, "radio": radio.upper()}


# ───────────── estimación y mapa ─────────────
def estimate_position(towers, last_lat, last_lon, token, n_towers=3, api_url=API_URL, session=None):
    if n_towers < 3:
        raise ValueError("Se necesitan al menos 3 torres para triangular")
    if len(towers) < n_towers:
        raise ValueError(f"Hay {len(towers)} torres y se piden {n_towers} (mínimo 3 torres)")
    near = select_nearest_towers(towers, last_lat, last_lon, n_towers)
    api = query_api(near, token, url=api_url, session=session)
    lats, lons = near["Lat"].to_numpy(float), near["Lon"].to_numpy(float)
    east, north = _to_enu(lats, lons, api["lat"], api["lon"])
    dist = np.hypot(east, north)  # torre → posición API (NO la columna distance_m del CSV)
    rng = near["Range"].to_numpy(float) if "Range" in near else np.zeros(len(near))
    sigma = np.maximum(np.where(rng > 0, rng, api["accuracy"]), 1.0)
    fit = trilaterate(list(zip(lats, lons)), dist, sigma, initial_guess=(api["lat"], api["lon"]))
    if not fit["success"]:
        LOGGER.warning("El ajuste no convergió; se informa igualmente el resultado")
    est = {"lat": fit["lat"], "lon": fit["lon"], "rms_m": fit["rms_m"],
           "uncertainty_m": max(api["accuracy"], fit["rms_m"])}
    return {"estimated": est, "api": api, "nearest_towers": near, "last_lat": last_lat, "last_lon": last_lon,
            "distance_from_last_m": float(haversine_m(last_lat, last_lon, est["lat"], est["lon"]))}


def draw_map(output, result):
    try:
        import folium
    except ImportError as e:
        raise RuntimeError("Falta folium: instala con `pip install folium`") from e
    est, api = result["estimated"], result["api"]
    m = folium.Map(location=[est["lat"], est["lon"]], zoom_start=15)
    g_last = folium.FeatureGroup(name="Última ubicación conocida")
    for r, fill in ((30, True), (150, False)):  # "diana": punto + halo
        folium.Circle(location=[result["last_lat"], result["last_lon"]], radius=r, color="#2b8a3e",
                      fill=fill, fill_opacity=0.9).add_to(g_last)
    g_api = folium.FeatureGroup(name="Estimación API")
    folium.Marker(location=[api["lat"], api["lon"]], tooltip="Estimación API", icon=folium.Icon(color="orange")).add_to(g_api)
    folium.Circle(location=[api["lat"], api["lon"]], radius=api["accuracy"], color="orange", fill=True,
                  fill_opacity=0.1).add_to(g_api)
    g_est = folium.FeatureGroup(name="Estimación consolidada")
    folium.Marker(location=[est["lat"], est["lon"]], tooltip="Estimación consolidada", icon=folium.Icon(color="red")).add_to(g_est)
    folium.Circle(location=[est["lat"], est["lon"]], radius=est["uncertainty_m"], color="red", fill=True,
                  fill_opacity=0.1).add_to(g_est)
    g_tw = folium.FeatureGroup(name="Torres cercanas")
    for _, t in result["nearest_towers"].iterrows():
        html = (f"<b>CellID</b>: {int(t['CellID'])}<br><b>LAC</b>: {int(t['LAC'])}<br><b>MCC</b>: {int(t['MCC'])}"
                f"<br><b>MNC</b>: {int(t['MNC'])}<br><b>Distancia</b>: {t['distance_m']:.0f} m (a la última ubicación)"
                f"<br><b>Accuracy</b>: {t.get('Range', float('nan')):.0f} m")
        folium.Marker(location=[t["Lat"], t["Lon"]], popup=folium.Popup(html, max_width=260),
                      tooltip=f"Torre {int(t['CellID'])}", icon=folium.Icon(color="blue", icon="signal")).add_to(g_tw)
    for g in (g_last, g_api, g_est, g_tw):
        g.add_to(m)
    folium.LayerControl().add_to(m)
    m.save(output)


# ───────────── CLI ─────────────
def build_parser():
    p = argparse.ArgumentParser(description="Estimación de posición por torres celulares (OpenCellID + Unwired Labs)")
    p.add_argument("--csv", required=True, help="CSV de torres (formato OpenCellID)")
    p.add_argument("--last-location", required=True, help="Última ubicación conocida: 'lat,lon'")
    p.add_argument("--output", default="triangulation_map.html")
    p.add_argument("--n-towers", type=int, default=3, help="Torres más cercanas a usar (mínimo 3)")
    p.add_argument("--api-url", default=API_URL)
    p.add_argument("--token-env", default=DEFAULT_TOKEN_ENV, help="Variable de entorno con el token")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    token = os.environ.get(args.token_env)
    if not token:
        LOGGER.error("Falta el token: define la variable de entorno %s", args.token_env)
        return 1
    try:
        lat, lon = validate_coordinates(args.last_location)
        result = estimate_position(load_towers(args.csv), lat, lon, token, n_towers=args.n_towers, api_url=args.api_url)
        draw_map(args.output, result)
    except (ValueError, RuntimeError, OSError) as e:
        LOGGER.error("%s", e)
        return 1
    est, api = result["estimated"], result["api"]
    print(f"API:        {api['lat']:.6f}, {api['lon']:.6f}  (±{api['accuracy']:.0f} m)")
    print(f"Estimación: {est['lat']:.6f}, {est['lon']:.6f}  (±{est['uncertainty_m']:.0f} m)")
    print(f"A {result['distance_from_last_m']:.0f} m de la última ubicación · mapa: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
