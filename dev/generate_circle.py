#!/usr/bin/env python3
"""
generate_circle.py — Genera un círculo geodésico en KML.

Usa la fórmula de "punto destino" sobre esfera (radio medio terrestre),
mucho más precisa que la aproximación plana (dx/110540, dy/111320*cos).

Notas:
  * Colores KML en formato aabbggrr (alfa, azul, verde, rojo), no RGB.
  * Radio máximo: un cuarto de la circunferencia terrestre (~10 007 km),
    para que el polígono siga siendo un círculo "normal" en una semiesfera.
  * Si el círculo cruza el antimeridiano (±180°) o contiene un polo, el
    script avisa: algunos visores dibujan mal esos polígonos.
  * Prueba interna: `python3 generate_circle.py --selftest`
"""

import argparse
import math
import re
import sys
from datetime import datetime, timezone
from xml.sax.saxutils import escape

EARTH_RADIUS_KM = 6371.0088                      # radio medio terrestre (IUGG)
MAX_RADIUS_KM = math.pi * EARTH_RADIUS_KM / 2    # ~10 007 km
MIN_POINTS = 8
MAX_POINTS = 10_000
_KML_COLOR_RE = re.compile(r"^[0-9a-fA-F]{8}$")


# --------------------------------------------------------------------------
# Geodesia
# --------------------------------------------------------------------------
def destination_point(lat_deg, lon_deg, bearing_rad, distance_km):
    """(lat, lon) del punto a `distance_km` desde (lat, lon) en el rumbo dado."""
    lat1, lon1 = math.radians(lat_deg), math.radians(lon_deg)
    delta = distance_km / EARTH_RADIUS_KM

    sin_lat2 = (math.sin(lat1) * math.cos(delta)
                + math.cos(lat1) * math.sin(delta) * math.cos(bearing_rad))
    sin_lat2 = max(-1.0, min(1.0, sin_lat2))           # clamp por redondeo
    lat2 = math.asin(sin_lat2)

    lon2 = lon1 + math.atan2(
        math.sin(bearing_rad) * math.sin(delta) * math.cos(lat1),
        math.cos(delta) - math.sin(lat1) * math.sin(lat2),
    )
    lon2 = (lon2 + 3 * math.pi) % (2 * math.pi) - math.pi   # normalizar ±180°
    return math.degrees(lat2), math.degrees(lon2)


def haversine_km(lat1, lon1, lat2, lon2):
    """Distancia de círculo máximo (km). Se usa en las pruebas."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


# --------------------------------------------------------------------------
# Validación y construcción
# --------------------------------------------------------------------------
def validate_inputs(lat, lon, radius_km, num_points, line_color, fill_color, line_width):
    for label, value in (("Latitud", lat), ("Longitud", lon), ("Radio", radius_km)):
        if not math.isfinite(value):
            raise ValueError(f"{label} no es un número finito: {value}")
    if not -90 <= lat <= 90:
        raise ValueError(f"Latitud fuera de rango: {lat}")
    if not -180 <= lon <= 180:
        raise ValueError(f"Longitud fuera de rango: {lon}")
    if radius_km <= 0:
        raise ValueError("El radio debe ser positivo")
    if radius_km > MAX_RADIUS_KM:
        raise ValueError(f"El radio máximo soportado es {MAX_RADIUS_KM:.0f} km")
    if not MIN_POINTS <= num_points <= MAX_POINTS:
        raise ValueError(f"num_points debe estar entre {MIN_POINTS} y {MAX_POINTS}")
    for label, color in (("line_color", line_color), ("fill_color", fill_color)):
        if not _KML_COLOR_RE.match(color):
            raise ValueError(f"{label} debe ser hexadecimal aabbggrr de 8 dígitos: {color!r}")
    if line_width <= 0:
        raise ValueError("line_width debe ser positivo")


def circle_ring(lat, lon, radius_km, num_points):
    """Lista de (lat, lon) con el anillo cerrado (último punto == primero)."""
    ring = []
    for i in range(num_points):
        bearing = 2 * math.pi * i / num_points
        ring.append(destination_point(lat, lon, bearing, radius_km))
    ring.append(ring[0])                 # cierre exacto, sin error de redondeo
    return ring


def ring_warnings(ring, lat, radius_km):
    """Avisos sobre casos que algunos visores dibujan mal."""
    out = []
    lons = [p[1] for p in ring]
    if any(abs(b - a) > 180 for a, b in zip(lons, lons[1:])):
        out.append("El círculo cruza el antimeridiano (±180°); algunos visores "
                   "dibujarán una línea espuria. Considera dividirlo en dos polígonos.")
    angular_deg = math.degrees(radius_km / EARTH_RADIUS_KM)
    if abs(lat) + angular_deg >= 90:
        out.append("El círculo contiene un polo; el polígono KML no lo representará bien.")
    return out


def build_kml(ring, lat, lon, radius_km, name="Círculo",
              line_color="ff0000ff", fill_color="7d0000ff", line_width=2,
              include_center=False, include_timestamp=False):
    coords = " ".join(f"{p_lon:.8f},{p_lat:.8f},0" for p_lat, p_lon in ring)
    desc = f"Radio: {radius_km} km | Puntos: {len(ring) - 1}"
    if include_timestamp:
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        desc = f"Generado: {ts} | {desc}"

    center_pm = ""
    if include_center:
        center_pm = f"""
    <Placemark>
      <name>{escape(name)} — centro</name>
      <Point><coordinates>{lon:.8f},{lat:.8f},0</coordinates></Point>
    </Placemark>"""

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>{escape(name)}</name>
    <description>{escape(desc)}</description>
    <Style id="circ">
      <LineStyle><color>{line_color}</color><width>{line_width}</width></LineStyle>
      <PolyStyle><color>{fill_color}</color></PolyStyle>
    </Style>
    <Placemark>
      <name>{escape(name)}</name>
      <styleUrl>#circ</styleUrl>
      <Polygon>
        <tessellate>1</tessellate>
        <altitudeMode>clampToGround</altitudeMode>
        <outerBoundaryIs><LinearRing>
          <coordinates>{coords}</coordinates>
        </LinearRing></outerBoundaryIs>
      </Polygon>
    </Placemark>{center_pm}
  </Document>
</kml>
"""


def generate_circle_kml(lat, lon, radius_km, num_points=180, name="Círculo",
                        line_color="ff0000ff", fill_color="7d0000ff",
                        line_width=2, include_center=False, include_timestamp=False):
    """API de conveniencia: valida, calcula el anillo y devuelve el KML."""
    validate_inputs(lat, lon, radius_km, num_points, line_color, fill_color, line_width)
    ring = circle_ring(lat, lon, radius_km, num_points)
    return build_kml(ring, lat, lon, radius_km, name, line_color, fill_color,
                     line_width, include_center, include_timestamp)


# --------------------------------------------------------------------------
# Autoprueba
# --------------------------------------------------------------------------
def self_test():
    """Verifica que cada punto esté a `radius` km del centro y que el anillo cierre."""
    cases = [(19.9802, -102.2777, 10), (0, 0, 500), (-33.4, -70.6, 50),
             (60, 179.9, 100), (-80, 10, 300)]
    ok = True
    for lat, lon, r in cases:
        ring = circle_ring(lat, lon, r, 360)
        worst = max(abs(haversine_km(lat, lon, a, b) - r) for a, b in ring)
        closed = ring[0] == ring[-1]
        status = "OK " if worst < 1e-6 * max(r, 1) and closed else "FALLO"
        ok &= status == "OK "
        print(f"[{status}] centro=({lat},{lon}) r={r} km  error máx={worst:.2e} km  cerrado={closed}")
    for bad in (float("nan"), float("inf"), -1, 0, MAX_RADIUS_KM * 2):
        try:
            validate_inputs(0, 0, bad, 180, "ff0000ff", "7d0000ff", 2)
            print(f"[FALLO] radio {bad} debió rechazarse")
            ok = False
        except ValueError:
            print(f"[OK ] radio {bad} rechazado")
    return 0 if ok else 1


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Genera un círculo geodésico en KML")
    p.add_argument("--lat", type=float, default=19.9802)
    p.add_argument("--lon", type=float, default=-102.2777)
    p.add_argument("--radius", type=float, default=10.0, help="Radio en km")
    p.add_argument("--points", type=int, default=180,
                   help=f"Vértices ({MIN_POINTS}–{MAX_POINTS})")
    p.add_argument("--name", default="Círculo")
    p.add_argument("--output", default="circle.kml")
    p.add_argument("--line-color", default="ff0000ff",
                   help="Color de línea aabbggrr (default rojo opaco)")
    p.add_argument("--fill-color", default="7d0000ff",
                   help="Color de relleno aabbggrr (default rojo translúcido)")
    p.add_argument("--line-width", type=float, default=2)
    p.add_argument("--center", action="store_true", help="Añadir marcador del centro")
    p.add_argument("--timestamp", action="store_true",
                   help="Incluir fecha UTC en la descripción (salida no reproducible)")
    p.add_argument("--selftest", action="store_true", help="Ejecutar pruebas internas y salir")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.selftest:
        return self_test()
    try:
        validate_inputs(a.lat, a.lon, a.radius, a.points,
                        a.line_color, a.fill_color, a.line_width)
        ring = circle_ring(a.lat, a.lon, a.radius, a.points)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    for w in ring_warnings(ring, a.lat, a.radius):
        print(f"Aviso: {w}", file=sys.stderr)

    kml = build_kml(ring, a.lat, a.lon, a.radius, a.name, a.line_color,
                    a.fill_color, a.line_width, a.center, a.timestamp)
    try:
        with open(a.output, "w", encoding="utf-8") as f:
            f.write(kml)
    except OSError as e:
        print(f"Error al escribir {a.output}: {e}", file=sys.stderr)
        return 1
    print(f"KML generado: {a.output} ({a.points} pts, radio {a.radius} km)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
