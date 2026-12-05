# DarkVaderPsy — Suite OSINT / DFIR

[Español](#español) · [English](#english)

> ⚠️ **Uso exclusivamente autorizado / educativo.** Todas las técnicas de este
> proyecto (OSINT, análisis de metadatos, reconocimiento de subdominios y
> triangulación) deben ejecutarse **solo** contra sistemas, dominios e
> infraestructura para los que tengas **autorización explícita por escrito**.
> Escanear o perfilizar objetivos sin permiso puede ser ilegal.

---

## Español

### ¿Qué es?

DarkVaderPsy es una suite de escritorio construida con **Tkinter** que reúne
varias utilidades de **OSINT** (inteligencia de fuentes abiertas), **DFIR**
(análisis forense de imágenes y metadatos) y **reconocimiento de red** en un
único archivo Python autocontenido. Está pensada para laboratorios, CTF,
auditorías internas y aprendizaje, no para operaciones no autorizadas.

El archivo `darkvaderpsy.py` es un **artefacto generado**: se construye a
partir de las partes modulares de esta carpeta mediante `build_single.py`.
Edita las partes, nunca el archivo generado.

### Módulos

| Módulo | Qué hace | Entrada | Dependencias |
|---|---|---|---|
| **Sentimiento** | Analiza polaridad con TextBlob y VADER (positivo/negativo/neutral) | Texto (mejor en inglés) | `textblob`, `vaderSentiment` |
| **Rostros** | Detección de caras con cascada Haar y recortes automáticos | Imagen | `opencv-python` (<5 para el XML Haar) |
| **Objetos YOLO** | Detección de objetos con YOLOv3 + COCO y recortes | Imagen | `opencv-python` + `yolov3.cfg`, `yolov3.weights`, `coco.names` |
| **Metadatos** | Ejecuta ExifTool de forma recursiva, exporta CSV y genera estadísticas + heatmap de correlación | Archivo o carpeta | `exiftool`, `pandas`, `matplotlib` |
| **OSINT de dominios** | WHOIS, VirusTotal v3, certificado SSL y resolución de subdominios (A/AAAA) | Dominios + API key VirusTotal (opcional) | `whois`, `requests` |
| **Recon subdominios** | Amass → resolución DNS → filtro de alcance → Nmap → Nikto | Dominio + archivo de alcance | Linux, `amass`, `nmap`, `nikto`, `bash`, `getent` |
| **Torres celulares** | Trilateración con CSV OpenCellID y API de Unwired Labs; genera mapa HTML con folium | CSV OpenCellID + última ubicación + token | `scipy`, `pandas`, `folium`, token Unwired Labs |
| **Círculo KML** | Genera un círculo geodésico en KML a partir de centro y radio | `lat, lon, radio_km` | Solo librería estándar |

### Arquitectura

Este proyecto mantiene un modelo **modular → archivo único**:

- Las partes viven en esta carpeta (`darkvaderpsy_gui.py`, `generate_circle.py`,
  `triangulationv1.py`, `Nikto-Nmap-Amass.sh`).
- `build_single.py` embebe esas partes como literales en `_SRC` y `_RECON_SH`
  dentro de `darkvaderpsy.py`.
- Los módulos embebidos se cargan de forma perezosa con `_embedded()` (no se
  importan `scipy`/`pandas` al arrancar) y el script de recon se escribe en un
  directorio temporal con permisos `0700` mediante `_recon_script()`.
- Antes de escribir, `verify()` compila el resultado y comprueba que cada parte
  embebida coincida **exactamente** con su fuente; si algo falla, no toca el
  archivo anterior. El build es determinista.

Esto permite distribuir **un solo archivo** sin perder la mantenibilidad del
código fuente.

### Requisitos

**Python** (ver `requirements.txt`):

```
pandas>=2.0   requests>=2.28   numpy>=1.23   scipy>=1.9   folium>=0.14
pytest>=8.0   matplotlib>=3.5  textblob>=0.17 vaderSentiment>=3.3
opencv-python>=4.5.4,<5
```

**Sistema:**

- `python3-tk` (Tkinter), `exiftool`, `whois`
- Para Recon: `amass`, `nmap`, `nikto`, `bash`, `getent`, GNU `xargs`/`timeout`
- Para objetos: descargar `yolov3.cfg`, `yolov3.weights` y `coco.names` junto al script

**Credenciales opcionales (variables de entorno, nunca en el código):**

- `VT_API_KEY` — API key de VirusTotal para el módulo OSINT
- `UNWIRED_LABS_TOKEN` — token de Unwired Labs para la triangulación

### Instalación

```bash
pip install -r requirements.txt
sudo apt install python3-tk libimage-exiftool-perl whois
# Solo si vas a usar Recon:
sudo apt install amass nmap nikto
```

### Uso

Ejecuta la interfaz:

```bash
python3 darkvaderpsy.py
```

Cada módulo deja sus resultados en `output/`:

- Reportes `*.json` con el log y los datos de cada ejecución
- `*.kml` (círculo geodésico) y `*.html` (mapa de triangulación)
- `all_metadata_*.csv` + heatmap PNG de correlaciones
- Directorios `recon_*` con `summary.tsv`, resultados de Nmap/Nikto y `run.log`

### Compilar el archivo único y ejecutar pruebas

```bash
python3 dev/build_single.py          # regenera darkvaderpsy.py
cd dev && python3 -m pytest -q       # pruebas contra las partes sueltas
cd dev && DVP_SINGLE=1 python3 -m pytest -q
```

- `DVP_SINGLE` solo se activa con `1`, `true`, `yes` u `on`; cualquier otro
  valor (`0`, `false`, vacío) usa las partes sueltas.
- Las pruebas **no** necesitan `folium` (se sustituye `draw_map`); solo la
  generación real del mapa lo usa.
- Si distribuyes únicamente `darkvaderpsy.py`, las pruebas no corren: necesitan
  esta carpeta con las partes sueltas.
- Recon requiere Linux (`bash`, `/proc`, `getent`, `amass`, `nmap`, `nikto`).

### Estructura

Los archivos de desarrollo están en `dev/` (el generado `darkvaderpsy.py` vive en la raíz).

| Archivo | Papel |
|---|---|
| `dev/darkvaderpsy_gui.py` | Interfaz y módulos propios (sentimiento, rostros, objetos, metadatos, OSINT, recon, círculo, triangulación) |
| `dev/generate_circle.py` | Generación del círculo geodésico en KML |
| `dev/triangulationv1.py` | Trilateración con OpenCellID / Unwired Labs y mapa folium |
| `dev/Nikto-Nmap-Amass.sh` | Script de reconocimiento Amass → Nmap → Nikto |
| `dev/build_single.py` | Genera y verifica `darkvaderpsy.py` |
| `dev/test_build_single.py` | Pruebas del build, integridad y modo `DVP_SINGLE` |
| `dev/test_integration_smoke.py` | Humo de integración: círculo, puente de logs, guard Linux, `_kill`/`spare` |
| `dev/conftest.py` | Con `DVP_SINGLE=1` registra los módulos embebidos para las pruebas |

### Seguridad y buenas prácticas

- **Autorización primero:** el script de recon pide confirmación explícita;
  `--yes` solo debe usarse cuando ya tengas permiso escrito.
- **Limita el alcance:** usa `--scope` con un archivo de CIDR/IP autorizados
  para evitar tocar CDN o terceros. Sin `--scope` se escanea **todo** lo que
  resuelva el dominio.
- **Modo pasivo:** `--passive` reduce la huella de Amass.
- **Escaneos intrusivos:** `--vuln` añade el script NSE `vuln` de Nmap (lento e
  intrusivo); úsalo solo en entornos controlados.
- **Credenciales:** pasa API keys y tokens por variables de entorno; no los
  incrustes en el código ni los subas al repositorio.
- **Datos sensibles:** los reportes, mapas y CSV pueden contener información
  personal o de infraestructura. Protégelos y bórralos cuando termines.
- **Aislamiento:** ejecuta la suite en una VM o contenedor de laboratorio.

### Limitaciones

- El reconocimiento y la enumeración vía `/proc` solo funcionan en Linux.
- El módulo OSINT de dominios consulta WHOIS, VirusTotal, SSL y DNS; no hace
  scraping web ni búsqueda de personas.
- La precisión de la triangulación depende de la calidad del CSV y del servicio
  de Unwired Labs; el resultado es una **estimación**, no una posición exacta.
- Los pesos de YOLO no se incluyen (son pesados y externos).
- La detección Haar requiere una versión de OpenCV que incluya el XML
  (`opencv-python<5`).
- TextBlob/VADER están orientados a inglés; en otros idiomas la polaridad puede
  ser poco fiable.

---

## English

### What is it?

DarkVaderPsy is a **Tkinter** desktop suite that bundles several **OSINT**
(open-source intelligence), **DFIR** (image/metadata forensics) and **network
reconnaissance** utilities into a single self-contained Python file. It is
meant for labs, CTFs, internal audits and learning — not for unauthorized
operations.

`darkvaderpsy.py` is a **generated artifact** built from the modular parts in
this folder by `build_single.py`. Edit the parts, never the generated file.

### Modules

| Module | What it does | Input | Dependencies |
|---|---|---|---|
| **Sentiment** | Polarity analysis with TextBlob and VADER (positive/negative/neutral) | Text (best in English) | `textblob`, `vaderSentiment` |
| **Faces** | Haar cascade face detection with automatic crops | Image | `opencv-python` (<5 for the Haar XML) |
| **YOLO objects** | YOLOv3 + COCO object detection and crops | Image | `opencv-python` + `yolov3.cfg`, `yolov3.weights`, `coco.names` |
| **Metadata** | Runs ExifTool recursively, exports CSV, plus statistics and a correlation heatmap | File or folder | `exiftool`, `pandas`, `matplotlib` |
| **Domain OSINT** | WHOIS, VirusTotal v3, SSL certificate and subdomain resolution (A/AAAA) | Domains + optional VirusTotal API key | `whois`, `requests` |
| **Subdomain recon** | Amass → DNS resolution → scope filter → Nmap → Nikto | Domain + scope file | Linux, `amass`, `nmap`, `nikto`, `bash`, `getent` |
| **Cell towers** | Trilateration from an OpenCellID CSV and the Unwired Labs API; renders an HTML map with folium | OpenCellID CSV + last location + token | `scipy`, `pandas`, `folium`, Unwired Labs token |
| **KML circle** | Builds a geodesic KML circle from center and radius | `lat, lon, radius_km` | Standard library only |

### Architecture

The project follows a **modular → single-file** model:

- The parts live in this folder (`darkvaderpsy_gui.py`, `generate_circle.py`,
  `triangulationv1.py`, `Nikto-Nmap-Amass.sh`).
- `build_single.py` embeds those parts as literals in `_SRC` and `_RECON_SH`
  inside `darkvaderpsy.py`.
- Embedded modules are loaded lazily by `_embedded()` (so `scipy`/`pandas` are
  not imported at startup), and the recon script is written to a temporary
  directory with `0700` permissions by `_recon_script()`.
- Before writing, `verify()` compiles the result and checks that every embedded
  part matches its source **exactly**; on failure it leaves the previous file
  untouched. The build is deterministic.

This lets you ship **a single file** without giving up source maintainability.

### Requirements

**Python** (see `requirements.txt`):

```
pandas>=2.0   requests>=2.28   numpy>=1.23   scipy>=1.9   folium>=0.14
pytest>=8.0   matplotlib>=3.5  textblob>=0.17 vaderSentiment>=3.3
opencv-python>=4.5.4,<5
```

**System:**

- `python3-tk` (Tkinter), `exiftool`, `whois`
- For Recon: `amass`, `nmap`, `nikto`, `bash`, `getent`, GNU `xargs`/`timeout`
- For objects: download `yolov3.cfg`, `yolov3.weights` and `coco.names` next to the script

**Optional credentials (environment variables, never hard-coded):**

- `VT_API_KEY` — VirusTotal API key for the OSINT module
- `UNWIRED_LABS_TOKEN` — Unwired Labs token for triangulation

### Installation

```bash
pip install -r requirements.txt
sudo apt install python3-tk libimage-exiftool-perl whois
# Only if you plan to use Recon:
sudo apt install amass nmap nikto
```

### Usage

Launch the GUI:

```bash
python3 darkvaderpsy.py
```

Each module writes its results to `output/`:

- `*.json` reports with the log and data of each run
- `*.kml` (geodesic circle) and `*.html` (triangulation map)
- `all_metadata_*.csv` plus a PNG correlation heatmap
- `recon_*` directories with `summary.tsv`, Nmap/Nikto results and `run.log`

### Building the single file and running tests

```bash
python3 dev/build_single.py          # regenerates darkvaderpsy.py
cd dev && python3 -m pytest -q       # tests against the loose parts
cd dev && DVP_SINGLE=1 python3 -m pytest -q
```

- `DVP_SINGLE` only activates with `1`, `true`, `yes` or `on`; any other value
  (`0`, `false`, empty) uses the loose parts.
- The tests do **not** require `folium` (it replaces `draw_map`); only real map
  generation uses it.
- If you distribute only `darkvaderpsy.py`, the tests will not run: they need
  this folder with the loose parts.
- Recon requires Linux (`bash`, `/proc`, `getent`, `amass`, `nmap`, `nikto`).

### Layout

Development files live in `dev/` (the generated `darkvaderpsy.py` is at the repo root).

| File | Role |
|---|---|
| `dev/darkvaderpsy_gui.py` | GUI and built-in modules (sentiment, faces, objects, metadata, OSINT, recon, circle, triangulation) |
| `dev/generate_circle.py` | Geodesic KML circle generation |
| `dev/triangulationv1.py` | OpenCellID / Unwired Labs trilateration and folium map |
| `dev/Nikto-Nmap-Amass.sh` | Amass → Nmap → Nikto reconnaissance script |
| `dev/build_single.py` | Generates and verifies `darkvaderpsy.py` |
| `dev/test_build_single.py` | Build, integrity and `DVP_SINGLE` mode tests |
| `dev/test_integration_smoke.py` | Integration smoke tests: circle, log bridge, Linux guard, `_kill`/`spare` |
| `dev/conftest.py` | With `DVP_SINGLE=1`, registers embedded modules for the tests |

### Security and best practices

- **Authorization first:** the recon script asks for explicit confirmation;
  only use `--yes` when you already have written permission.
- **Limit scope:** use `--scope` with a file of authorized CIDR/IP ranges to
  avoid touching CDNs or third parties. Without `--scope`, **everything** the
  domain resolves to gets scanned.
- **Passive mode:** `--passive` reduces Amass's footprint.
- **Intrusive scans:** `--vuln` adds Nmap's `vuln` NSE script (slow and
  intrusive); use it only in controlled environments.
- **Credentials:** pass API keys and tokens through environment variables; do
  not embed them in code or commit them to the repository.
- **Sensitive data:** reports, maps and CSV files may contain personal or
  infrastructure information. Protect and delete them when done.
- **Isolation:** run the suite in a VM or lab container.

### Limitations

- Recon and `/proc`-based process enumeration only work on Linux.
- The domain OSINT module queries WHOIS, VirusTotal, SSL and DNS; it does not
  scrape the web or search for people.
- Triangulation accuracy depends on CSV quality and the Unwired Labs service;
  the result is an **estimate**, not an exact position.
- YOLO weights are not included (heavy and external).
- Haar detection needs an OpenCV version that ships the XML (`opencv-python<5`).
- TextBlob/VADER are English-oriented; polarity may be unreliable in other
  languages.
