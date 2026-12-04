#!/usr/bin/env python3
"""DarkVaderPsy - suite unificada con interfaz gráfica (Tkinter).
Dependencias: pip install textblob vaderSentiment opencv-python numpy pandas requests matplotlib
Sistema: exiftool, whois. Para objetos: yolov3.cfg/.weights y coco.names junto al script.
"""
import base64, io, json, logging, math, os, queue, re, shutil, signal, socket, ssl, subprocess, sys, threading
import tkinter as tk
from tkinter import filedialog, messagebox
from datetime import datetime
from functools import lru_cache
from pathlib import Path

BG, PANEL, CARD, LINE = "#0d0d17", "#11111c", "#181826", "#2a2a3d"
ACC, FG, MUT, RED = "#c6ff00", "#e8e8f0", "#8b8fa3", "#ff5c5c"
OUT = Path("output")
HERE = Path(__file__).resolve().parent
_PROC = {"p": None, "stop": False}  # proceso de recon en curso (para poder detenerlo)
F = lambda n, b=0: ("Helvetica", n, "bold" if b else "normal")
DOM = re.compile(r"^(?=.{1,253}\Z)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}\Z", re.I)


# ───────────────────────── módulos ─────────────────────────
def _img(path):
    import cv2
    im = cv2.imread(str(Path(path).expanduser().resolve()))
    if im is None:
        raise ValueError("No se pudo leer la imagen")
    return im


def _png(im, fit=None):
    import cv2
    h, w = im.shape[:2]
    fw, fh = fit or (700, 320)
    s = min(1, fw / w, fh / h)
    if s < 1:
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".png", im)[1].tobytes()


@lru_cache(maxsize=1)
def _cascade():
    import cv2
    n = "haarcascade_frontalface_alt2.xml"
    for p in (Path(cv2.data.haarcascades) / n, Path(__file__).parent / n):
        if p.is_file():
            c = cv2.CascadeClassifier(str(p))
            if not c.empty():
                return c
    raise RuntimeError(f"Tu OpenCV ({cv2.__version__}) no incluye {n}: copia ese XML junto al script "
                       "o instala una versión que lo traiga (p. ej. opencv-python<5)")


@lru_cache(maxsize=1)
def _yolo(cfg, weights, names):
    """Carga y cachea la red. La red compartida no es thread-safe: un worker a la vez."""
    import cv2
    net = cv2.dnn.readNet(weights, cfg)
    return net, [l.strip() for l in Path(names).read_text(encoding="utf-8").splitlines() if l.strip()]


def w_sentiment(a, log):
    from textblob import TextBlob
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer as S
    tb = TextBlob(a["text"]).sentiment.polarity
    vd = S().polarity_scores(a["text"])["compound"]
    lab = lambda v: "positivo" if v > .05 else "negativo" if v < -.05 else "neutral"
    log(f"TextBlob: {tb:.2f} ({lab(tb)})")
    log(f"VADER:    {vd:.2f} ({lab(vd)})")
    return {"bars": {"TextBlob": tb, "VADER": vd}}


def w_faces(a, log):
    import cv2
    img = _img(a["path"])
    gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    faces = _cascade().detectMultiScale(gray, 1.1, 3, minSize=(30, 30))
    d = OUT / "faces" / Path(a["path"]).stem
    d.mkdir(parents=True, exist_ok=True)
    ann = img.copy()  # recortes primero sobre el original, dibujo en la copia
    for i, (x, y, w, h) in enumerate(faces, 1):
        cv2.imwrite(str(d / f"face_{i}.png"), img[y:y + h, x:x + w])
        cv2.rectangle(ann, (x, y), (x + w, y + h), (0, 255, 198), 2)
    log(f"Rostros detectados: {len(faces)}\nRecortes en: {d}")
    return {"png": _png(ann, a.get("fit")), "data": [list(map(int, f)) for f in faces]}


def w_objects(a, log):
    import cv2, numpy as np
    here, f = Path(__file__).parent, {}
    for n in ("yolov3.cfg", "yolov3.weights", "coco.names"):
        p = next((q for q in (Path(n), here / n) if q.is_file()), None)
        if not p:
            raise FileNotFoundError(f"Falta {n} (carpeta actual o del script)")
        f[n] = p
    net, names = _yolo(str(f["yolov3.cfg"]), str(f["yolov3.weights"]), str(f["coco.names"]))
    img = _img(a["path"])
    H, W = img.shape[:2]
    net.setInput(cv2.dnn.blobFromImage(img, 1 / 255, (416, 416), (0, 0, 0), True, crop=False))
    boxes, confs, ids = [], [], []
    for o in net.forward(net.getUnconnectedOutLayersNames()):
        for d in o:
            sc = d[5:]
            c = int(np.argmax(sc))
            if sc[c] > .5:
                w, h = int(d[2] * W), int(d[3] * H)
                boxes.append([int(d[0] * W - w / 2), int(d[1] * H - h / 2), w, h])
                confs.append(float(sc[c]))
                ids.append(c)
    keep = np.array(cv2.dnn.NMSBoxes(boxes, confs, .5, .4)).flatten() if boxes else []
    d = OUT / "objects" / Path(a["path"]).stem
    d.mkdir(parents=True, exist_ok=True)
    ann, res = img.copy(), []
    for n, i in enumerate(keep, 1):
        x, y, w, h = boxes[i]
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if x1 > x0 and y1 > y0:
            cv2.imwrite(str(d / f"object_{n}.png"), img[y0:y1, x0:x1])
        cv2.rectangle(ann, (x, y), (x + w, y + h), (0, 255, 198), 2)
        cv2.putText(ann, f"{names[ids[i]]} {confs[i]:.2f}", (x0, max(y0 - 8, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 198), 2)
        res.append({"clase": names[ids[i]], "conf": round(confs[i], 3), "box": boxes[i]})
        log(f"{n}. {names[ids[i]]}  {confs[i]:.2f}")
    log(f"Objetos: {len(res)}  ·  recortes en {d}")
    return {"png": _png(ann, a.get("fit")), "data": res}


def _heatmap(num, log, fit=None):
    """Heatmap de correlación (PNG en bytes), hasta 12 columnas numéricas con varianza; None si no aplica."""
    num = num.loc[:, num.nunique() > 1].iloc[:, :12]
    if num.shape[1] < 2:
        log("Heatmap omitido: se necesitan 2+ columnas numéricas con valores distintos")
        return None
    try:
        from matplotlib.figure import Figure  # API OO: sin pyplot ni backend global, apta para hilos
    except ImportError:
        log("Heatmap omitido: matplotlib no instalado")
        return None
    try:
        c = num.corr()
        fw, fh = fit or (700, 330)
        fig = Figure(figsize=(fw / 100, fh / 100), dpi=100, facecolor=CARD)
        ax = fig.subplots()
        im = ax.imshow(c, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
        names = [str(n)[:14] for n in c.columns]
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right", color=FG, fontsize=7)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, color=FG, fontsize=7)
        fig.colorbar(im, ax=ax).ax.tick_params(colors=FG, labelsize=7)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=CARD)
        return buf.getvalue()
    except Exception as x:
        log(f"Heatmap no generado: {x}")
        return None


def w_metadata(a, log):
    if not shutil.which("exiftool"):
        raise RuntimeError("exiftool no instalado (sudo apt install libimage-exiftool-perl)")
    p = Path(a["path"]).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(p)
    OUT.mkdir(exist_ok=True)
    csvp = OUT / f"all_metadata_{datetime.now():%Y%m%d_%H%M%S}.csv"
    log("Ejecutando exiftool (puede tardar en carpetas grandes)…")
    try:
        with open(csvp, "wb") as f:
            proc = subprocess.run(["exiftool", "-r", "-csv", "-all", str(p)], stdout=f,
                                  stderr=subprocess.PIPE, timeout=120, check=False)
    except subprocess.TimeoutExpired:
        raise RuntimeError("exiftool excedió 120 s; prueba con una carpeta más pequeña")
    if proc.returncode != 0:
        log(f"exiftool rc={proc.returncode}: {proc.stderr.decode(errors='replace')[:300]}")
    import pandas as pd
    try:
        df = pd.read_csv(csvp, low_memory=False)
    except pd.errors.EmptyDataError:
        raise RuntimeError("exiftool no devolvió metadatos (¿ruta sin archivos soportados?)")
    log(f"Archivos: {len(df)}  ·  columnas: {df.shape[1]}\nCSV: {csvp}\n")
    num = df.select_dtypes("number")
    for c in num.columns[:30]:
        log(f"{c}: media={num[c].mean():.3f}  min={num[c].min()}  max={num[c].max()}")
    png = _heatmap(num, log, a.get("fit"))
    if png:
        (OUT / (csvp.stem + "_corr.png")).write_bytes(png)
    return {"png": png, "data": {"rows": len(df), "columns": list(df.columns)}}


def _vt(requests, url, key, log):
    """GET a VirusTotal v3: devuelve el JSON o None (explicando el motivo en el log)."""
    try:
        r = requests.get(url, headers={"x-apikey": key}, timeout=20)
    except Exception as x:
        log(f"VirusTotal falló: {x}")
        return None
    if r.status_code == 429:
        log("VirusTotal: límite de consultas (429); espera un minuto y reintenta")
    elif r.status_code in (401, 403):
        log(f"VirusTotal: HTTP {r.status_code}; revisa la API key y sus permisos")
    elif not r.ok:
        log(f"VirusTotal: HTTP {r.status_code}")
    else:
        try:
            return r.json()
        except ValueError:
            log("VirusTotal devolvió una respuesta que no es JSON")
    return None


def w_osint(a, log):
    key = a["key"] or os.environ.get("VT_API_KEY")
    requests = None
    if key:
        try:
            import requests
        except ImportError:
            log("requests no instalado, se omite VirusTotal")
            key = None
    res = {}
    for raw in a["domains"].split(","):
        d = re.sub(r"^https?://", "", raw.strip()).split("/")[0].split(":")[0].lower()
        if not d:
            continue
        if not DOM.match(d):
            log(f"✖ Dominio inválido: {raw.strip()}")
            continue
        log(f"\n══ {d} ══")
        e = res[d] = {}
        log("Consultando WHOIS…")
        if shutil.which("whois"):
            try:
                out = subprocess.run(["whois", d], capture_output=True, text=True, timeout=30).stdout
                g = lambda p: (re.search(p, out, re.I | re.M) or [None, "N/D"])[1].strip()
                e["whois"] = {"registrante": g(r"Registrant (?:Name|Organi[sz]ation):\s*(.+)"),
                              "creado": g(r"Creat(?:ed|ion) (?:On|Date):\s*(.+)"),
                              "expira": g(r"Expir\w+ (?:On|Date):\s*(.+)")}
                log("WHOIS: " + " · ".join(f"{k}={v}" for k, v in e["whois"].items()))
            except Exception as x:
                log(f"WHOIS falló: {x}")
        else:
            log("whois no instalado")
        subs = []
        if key:
            log("Consultando VirusTotal…")
            base = f"https://www.virustotal.com/api/v3/domains/{d}"
            j = _vt(requests, base, key, log)
            if j:
                try:
                    at = j["data"]["attributes"]
                    e["virustotal"] = at.get("last_analysis_stats", {})
                    log(f"VirusTotal: {e['virustotal']} · reputación {at.get('reputation')}")
                except (KeyError, TypeError):
                    log("VirusTotal: respuesta con formato inesperado")
                j = _vt(requests, base + "/subdomains?limit=20", key, log)
                subs = [x["id"] for x in (j or {}).get("data", []) if isinstance(x, dict) and "id" in x]
            else:
                log("Subdominios omitidos (la consulta anterior falló)")
        else:
            log("VirusTotal omitido (sin API key)")
        log("Comprobando certificado SSL…")
        try:
            with socket.create_connection((d, 443), timeout=10) as s0, \
                    ssl.create_default_context().wrap_socket(s0, server_hostname=d) as ss:
                c = ss.getpeercert()
            iss = dict(x[0] for x in c["issuer"])
            e["ssl"] = {"emisor": iss.get("organizationName"), "expira": c["notAfter"]}
            log(f"SSL: {e['ssl']['emisor']} · expira {c['notAfter']}")
        except Exception as x:
            log(f"SSL: {x}")
        for sd in subs[:10]:
            fam = {}
            for name, af in (("A", socket.AF_INET), ("AAAA", socket.AF_INET6)):
                try:
                    fam[name] = sorted({i[4][0] for i in socket.getaddrinfo(sd, 443, af, socket.SOCK_STREAM, socket.IPPROTO_TCP)})
                except OSError:
                    fam[name] = []  # sin registros de esa familia
            ips = fam["A"] + fam["AAAA"]
            tag = "  ⚖ varios registros (posible balanceo DNS)" if max(len(fam["A"]), len(fam["AAAA"])) > 1 else ""
            log(f"  {sd} → {', '.join(ips) or 'sin resolver'}{tag}")
            e.setdefault("subdominios", {})[sd] = fam
    return {"data": res}


def _session_procs(sid):
    """(pid, comm) de todos los procesos de la sesión `sid` (Linux, vía /proc)."""
    out = []
    try:
        pids = os.listdir("/proc")
    except OSError:  # sin /proc (no Linux): nada que enumerar
        return out
    for d in pids:
        if d.isdigit():
            try:
                st = Path(f"/proc/{d}/stat").read_text()
                comm, rest = st[st.index("(") + 1:st.rindex(")")], st[st.rindex(")") + 2:].split()
                if int(rest[3]) == sid:
                    out.append((int(d), comm))
            except (OSError, ValueError, IndexError):
                pass
    return out


def _kill(p, sig, spare=()):
    """Señal a TODA la sesión del recon: `timeout` crea su propio grupo y killpg no lo alcanzaría.
    En SIGTERM se respeta `tee` para que el script aún pueda escribir su resumen parcial."""
    for pid, comm in _session_procs(p.pid):
        if comm not in spare:
            try:
                os.kill(pid, sig)
            except OSError:
                pass


def w_circle(a, log):
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import generate_circle as gc
    try:
        lat, lon, r = (float(x) for x in a["path"].split(","))
    except ValueError:
        raise ValueError("Formato: lat, lon, radio_km  (ej. 19.9802, -102.2777, 10)")
    col = ("ff0000ff", "7d0000ff", 2)
    gc.validate_inputs(lat, lon, r, 180, *col)
    ring = gc.circle_ring(lat, lon, r, 180)
    for w in gc.ring_warnings(ring, lat, r):
        log(f"Aviso: {w}")
    OUT.mkdir(exist_ok=True)
    f = OUT / f"circle_{datetime.now():%Y%m%d_%H%M%S}.kml"
    f.write_text(gc.build_kml(ring, lat, lon, r, f"Círculo {r:g} km", *col, True, False), encoding="utf-8")
    log(f"KML: {f}  (centro {lat}, {lon} · radio {r:g} km · 180 vértices)")
    k = math.cos(math.radians(lat))  # vista previa plana, solo orientativa
    pts = [(((lo - lon + 180) % 360 - 180) * k, la - lat) for la, lo in ring]
    m = max(max(abs(u), abs(v)) for u, v in pts) or 1
    return {"poly": [(u / m, v / m) for u, v in pts], "data": {"kml": str(f), "lat": lat, "lon": lon, "radius_km": r}}


def w_recon(a, log):
    if sys.platform != "linux":
        raise RuntimeError("Recon requiere Linux (bash, /proc, getent, amass, nmap, nikto)")
    script = HERE / "Nikto-Nmap-Amass.sh"
    if not script.is_file():
        raise FileNotFoundError("Falta Nikto-Nmap-Amass.sh junto al script")
    if not shutil.which("bash"):
        raise RuntimeError("bash no disponible (requiere Linux)")
    out = OUT / f"recon_{datetime.now():%Y%m%d_%H%M%S}"
    cmd = ["bash", str(script), "-d", a["path"], "-o", str(out), "-y"]  # -y: la confirmación ya se pidió en la GUI
    if a.get("scope"):
        cmd += ["--scope", a["scope"]]
    if a.get("passive"):
        cmd.append("--passive")
    if a.get("vuln"):
        cmd.append("--vuln")
    log("$ " + " ".join(cmd))
    _PROC["stop"] = False
    p = _PROC["p"] = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                      errors="replace", start_new_session=True)
    for line in p.stdout:
        log(line.rstrip())
    rc = p.wait()
    _PROC["p"] = None
    if _PROC["stop"]:
        log("■ Detenido por el usuario; el resumen parcial queda en summary.tsv")
    elif rc != 0:
        raise RuntimeError(f"El script terminó con código {rc} (revisa {out}/run.log)")
    summ = out / "summary.tsv"
    if summ.is_file():
        log("\n" + summ.read_text(encoding="utf-8")[:3000])
    return {"data": {"outdir": str(out), "rc": rc}}


class _LogBridge(logging.Handler):
    """Reenvía los registros de un logger a la función log() de la GUI."""

    def __init__(s, fn):
        super().__init__()
        s.fn = fn

    def emit(s, r):
        s.fn(f"[{r.levelname}] {r.getMessage()}")


def w_triang(a, log):
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import triangulationv1 as tri
    token = a["key"] or os.environ.get(tri.DEFAULT_TOKEN_ENV)
    if not token:
        raise RuntimeError(f"Falta el token de Unwired Labs (campo derecho o variable {tri.DEFAULT_TOKEN_ENV})")
    lat, lon = tri.validate_coordinates(a["last"])
    h, old_level = _LogBridge(log), tri.LOGGER.level  # logs del módulo → GUI; se retira el handler al terminar
    tri.LOGGER.addHandler(h)
    tri.LOGGER.setLevel(logging.INFO)
    try:
        towers = tri.load_towers(a["path"])
        res = tri.estimate_position(towers, lat, lon, token)
    finally:
        tri.LOGGER.removeHandler(h)
        tri.LOGGER.setLevel(old_level)
    est, api = res["estimated"], res["api"]
    log(f"API:        {api['lat']:.6f}, {api['lon']:.6f}  (±{api['accuracy']:.0f} m)")
    log(f"Estimación: {est['lat']:.6f}, {est['lon']:.6f}  (±{est['uncertainty_m']:.0f} m)")
    log(f"A {res['distance_from_last_m']:.0f} m de la última ubicación · anclada a la posición de la API")
    OUT.mkdir(exist_ok=True)
    f = OUT / f"triangulation_{datetime.now():%Y%m%d_%H%M%S}.html"
    tri.draw_map(str(f), res)
    log(f"Mapa: {f}")
    return {"data": {"map": str(f), "estimated": est, "api": api, "distance_from_last_m": res["distance_from_last_m"]}}


MODS = {
    "sentiment": ("Sentimiento", "TextBlob + VADER · escribe el texto en inglés", "text", "◐"),
    "faces": ("Rostros", "Detección Haar con recortes automáticos", "file", "☺"),
    "objects": ("Objetos YOLO", "Requiere yolov3.cfg, yolov3.weights y coco.names", "file", "▣"),
    "metadata": ("Metadatos", "ExifTool sobre un archivo o carpeta + estadísticas", "path", "≡"),
    "osint": ("OSINT de dominios",
              "dominio1.com,dominio2.com  ·  campo derecho: API key VirusTotal (opcional)  ·  solo con autorización",
              "domains", "◎"),
    "recon": ("Recon subdominios",
              "Amass → Nmap → Nikto (solo Linux)  ·  Fila 1: dominio  ·  Fila 2: archivo de alcance (CIDR/IP autorizados; muy recomendado)  ·  solo con autorización escrita",
              "recon", "⚑"),
    "triang": ("Torres celulares",
               "CSV OpenCellID  ·  fila 2: última ubicación «lat,lon» + token Unwired Labs (o variable UNWIRED_LABS_TOKEN)  ·  genera un mapa HTML",
               "triang", "◉"),
    "circle": ("Círculo KML", "lat, lon, radio_km  ·  ej. 19.9802, -102.2777, 10  ·  genera un KML geodésico", "line", "○"),
}
WORKERS = {"sentiment": w_sentiment, "faces": w_faces, "objects": w_objects,
           "metadata": w_metadata, "osint": w_osint, "recon": w_recon, "circle": w_circle, "triang": w_triang}


# ───────────────────────── interfaz ─────────────────────────
def entry(p, **k):
    o = dict(bg=BG, fg=FG, insertbackground=ACC, relief="flat", font=F(11),
             highlightthickness=1, highlightbackground=LINE, highlightcolor=ACC)
    return tk.Entry(p, **{**o, **k})


class App(tk.Tk):
    def __init__(s):
        super().__init__()
        s.title("DarkVaderPsy")
        s.geometry("1120x820")
        s.configure(bg=BG)
        s.q, s.lines, s.btns, s.photo, s.mod = queue.Queue(), [], {}, None, None

        top = tk.Frame(s, bg=PANEL)
        top.pack(fill="x")
        tk.Label(top, text="Dark", bg=PANEL, fg=FG, font=F(18, 1)).pack(side="left", padx=(18, 0), pady=12)
        tk.Label(top, text="VaderPsy", bg=PANEL, fg=ACC, font=F(18, 1)).pack(side="left")
        tk.Label(top, text="   Suite de análisis · ExorciseThat", bg=PANEL, fg=MUT, font=F(10)).pack(side="left")
        tk.Label(top, text="⛨ Solo uso autorizado / educativo", bg=PANEL, fg=ACC, font=F(10),
                 padx=12, pady=4, highlightthickness=1, highlightbackground=ACC).pack(side="right", padx=18)

        body = tk.Frame(s, bg=BG)
        body.pack(fill="both", expand=True)
        side = tk.Frame(body, bg=PANEL, width=230)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        tk.Label(side, text="MÓDULOS", bg=PANEL, fg=MUT, font=F(9, 1)).pack(anchor="w", padx=20, pady=(22, 8))
        for k, (t, _, _, ic) in MODS.items():
            b = tk.Button(side, text=f"  {ic}   {t}", anchor="w", relief="flat", bd=0, font=F(11),
                          bg=PANEL, fg=FG, activebackground=CARD, activeforeground=ACC,
                          padx=16, pady=9, cursor="hand2", highlightthickness=0, command=lambda k=k: s.select(k))
            b.pack(fill="x", padx=8, pady=1)
            s.btns[k] = b

        m = tk.Frame(body, bg=BG)
        m.pack(side="left", fill="both", expand=True, padx=28, pady=20)
        s.h = tk.Label(m, bg=BG, fg=FG, font=F(26, 1))
        s.h.pack(anchor="w")
        s.d = tk.Label(m, bg=BG, fg=MUT, font=F(10), wraplength=760, justify="left")
        s.d.pack(anchor="w", pady=(0, 14))
        s.inp = tk.Frame(m, bg=CARD, highlightthickness=1, highlightbackground=LINE)
        s.inp.pack(fill="x")
        s.go = tk.Button(m, text="▶  Ejecutar", command=s.run, bg=ACC, fg=BG, relief="flat",
                         activebackground="#d9ff4d", font=F(11, 1), padx=18, pady=8, cursor="hand2", highlightthickness=0)
        s.go.pack(anchor="w", pady=14)
        s.log = tk.Text(m, height=7, bg=CARD, fg=FG, relief="flat", font=("monospace", 10), wrap="word",
                        highlightthickness=1, highlightbackground=LINE)
        s.log.pack(fill="x")
        s.log.config(state="disabled")
        s.cv = tk.Canvas(m, bg=CARD, highlightthickness=1, highlightbackground=LINE, height=340)
        s.cv.pack(fill="both", expand=True, pady=(14, 0))
        s.protocol("WM_DELETE_WINDOW", s._close)
        s.select("sentiment")
        s.after(100, s.poll)

    def _say(s, t):
        s.log.config(state="normal")
        s.log.insert("end", t)
        s.log.see("end")
        s.log.config(state="disabled")

    def _clear(s):
        s.log.config(state="normal")
        s.log.delete("1.0", "end")
        s.log.config(state="disabled")

    def select(s, k):
        s.mod = k
        t, d, kind, _ = MODS[k]
        s.h.config(text=t)
        s.d.config(text=d)
        for n, b in s.btns.items():
            b.config(bg=CARD if n == k else PANEL, fg=ACC if n == k else FG)
        for w in s.inp.winfo_children():
            w.destroy()
        s.txt = s.ent = s.key = s.scope = s.pas = s.vul = s.last = None
        if kind == "text":
            s.txt = tk.Text(s.inp, height=4, bg=BG, fg=FG, insertbackground=ACC, relief="flat", font=F(11),
                            highlightthickness=1, highlightbackground=LINE, highlightcolor=ACC)
            s.txt.pack(fill="x", padx=14, pady=12)
            return
        r = tk.Frame(s.inp, bg=CARD)
        r.pack(fill="x", padx=14, pady=12)
        s.ent = entry(r)
        s.ent.pack(side="left", fill="x", expand=True, ipady=6)
        if kind == "domains":
            s.key = entry(r, show="•", width=28)
            s.key.pack(side="left", padx=(8, 0), ipady=6)
        elif kind in ("file", "path", "triang"):
            tk.Button(r, text="Examinar…", command=lambda: s.browse("file" if kind == "triang" else kind), bg=LINE, fg=FG, relief="flat",
                      activebackground=ACC, padx=12, pady=5, cursor="hand2", highlightthickness=0).pack(side="left", padx=(8, 0))

        if kind == "triang":
            r2 = tk.Frame(s.inp, bg=CARD)
            r2.pack(fill="x", padx=14, pady=(0, 12))
            s.last = entry(r2)
            s.last.pack(side="left", fill="x", expand=True, ipady=6)
            s.key = entry(r2, show="•", width=28)
            s.key.pack(side="left", padx=(8, 0), ipady=6)
        if kind == "recon":
            r2 = tk.Frame(s.inp, bg=CARD)
            r2.pack(fill="x", padx=14, pady=(0, 12))
            s.scope = entry(r2)
            s.scope.pack(side="left", fill="x", expand=True, ipady=6)
            tk.Button(r2, text="Alcance…", command=lambda: s.browse("scope"), bg=LINE, fg=FG, relief="flat",
                      activebackground=ACC, padx=12, pady=5, cursor="hand2", highlightthickness=0).pack(side="left", padx=(8, 0))
            r3 = tk.Frame(s.inp, bg=CARD)
            r3.pack(fill="x", padx=14, pady=(0, 12))
            s.pas, s.vul = tk.BooleanVar(value=True), tk.BooleanVar()
            for txt, var in (("Amass pasivo", s.pas), ("Nmap NSE vuln (lento, intrusivo)", s.vul)):
                tk.Checkbutton(r3, text=txt, variable=var, bg=CARD, fg=FG, selectcolor=BG, activebackground=CARD,
                               activeforeground=ACC, highlightthickness=0).pack(side="left", padx=(0, 16))

    def browse(s, kind):
        p = filedialog.askopenfilename() if kind in ("file", "scope") else filedialog.askdirectory()
        if p:
            w = s.scope if kind == "scope" else s.ent
            w.delete(0, "end")
            w.insert(0, p)

    def run(s):
        if s.txt:
            a = {"text": s.txt.get("1.0", "end").strip()}
            ok = bool(a["text"])
        else:
            v = s.ent.get().strip()
            a = {"path": v, "domains": v, "key": s.key.get().strip() if s.key else ""}
            ok = bool(v)
        if not ok:
            return
        a["fit"] = (max(s.cv.winfo_width() - 24, 300), max(s.cv.winfo_height() - 24, 160))
        a["scope"] = s.scope.get().strip() if s.scope else ""
        a["last"] = s.last.get().strip() if s.last else ""
        a["passive"], a["vuln"] = (s.pas.get(), s.vul.get()) if s.pas else (False, False)
        if s.mod == "recon":  # el script exige autorización: aquí se confirma de forma explícita (por defecto, No)
            sc = a["scope"] or "SIN archivo de alcance: se escanearán TODAS las IP resueltas (pueden ser terceros/CDN)"
            if not messagebox.askyesno("Autorización requerida",
                                       f"Se ejecutará Amass → Nmap → Nikto contra:\n\n{a['path']}\n\nAlcance: {sc}\n\n"
                                       "¿Tienes autorización explícita por escrito para escanear este objetivo?",
                                       icon="warning", default="no"):
                return
        s.lines.clear()
        s._clear()
        s.cv.delete("all")
        if s.mod == "recon":
            s.go.config(text="■ Detener", command=s.stop)
        else:
            s.go.config(state="disabled", text="Procesando…")
        threading.Thread(target=s._work, args=(s.mod, a), daemon=True).start()

    def stop(s):
        p = _PROC["p"]
        if p and p.poll() is None:
            s._say("\n■ Deteniendo (SIGTERM al grupo de procesos)…\n")
            _PROC["stop"] = True
            _kill(p, signal.SIGTERM, spare=("tee",))
            s.after(8000, lambda: _kill(p, signal.SIGKILL))

    def _close(s):
        if _PROC["p"]:
            _PROC["stop"] = True
            _kill(_PROC["p"], signal.SIGTERM, spare=("tee",))
        s.destroy()

    def _work(s, mod, a):
        try:
            s.q.put(("done", (mod, WORKERS[mod](a, lambda t: s.q.put(("log", t))))))
        except Exception as e:
            s.q.put(("err", f"{type(e).__name__}: {e}"))

    def poll(s):
        try:
            while True:
                k, v = s.q.get_nowait()
                if k == "log":
                    s.lines.append(v)
                    s._say(v + "\n")
                else:
                    s.go.config(state="normal", text="▶  Ejecutar", command=s.run)
                    if k == "err":
                        s._say(f"✖ {v}\n")
                    else:
                        try:
                            s.show(*v)
                        except Exception as e:
                            s._say(f"✖ Error al mostrar resultado: {e}\n")
        except queue.Empty:
            pass
        finally:
            s.after(100, s.poll)

    def show(s, mod, r):
        s.photo = None  # libera la imagen anterior aunque este resultado no traiga PNG
        if not r:
            return
        w, ch = max(s.cv.winfo_width(), 400), max(s.cv.winfo_height(), 200)
        mid, amp = ch // 2 - 8, ch // 2 - 42
        if r.get("png"):
            img = tk.PhotoImage(data=base64.b64encode(r["png"]).decode())
            k = max(-(-img.width() // w), -(-img.height() // ch))  # reduce por enteros si no cabe
            s.photo = img.subsample(k) if k > 1 else img
            s.cv.create_image(w // 2, ch // 2, image=s.photo)
        if r.get("poly"):
            R = min(w, ch) / 2 - 24
            s.cv.create_polygon([c for u, v in r["poly"] for c in (w / 2 + u * R, ch / 2 - v * R)],
                                outline=ACC, fill="", width=2)
            s.cv.create_oval(w / 2 - 3, ch / 2 - 3, w / 2 + 3, ch / 2 + 3, fill=ACC, width=0)
        if r.get("bars"):
            s.cv.create_line(40, mid, w - 40, mid, fill=LINE)
            for i, (n, v) in enumerate(r["bars"].items(), 1):
                cx = w * i / 3
                s.cv.create_rectangle(cx - 50, mid - v * amp, cx + 50, mid, fill=ACC if v >= 0 else RED, width=0)
                s.cv.create_text(cx, mid - v * amp - (14 if v >= 0 else -14), text=f"{v:.2f}", fill=FG, font=F(11, 1))
                s.cv.create_text(cx, ch - 14, text=n, fill=MUT, font=F(10))
        OUT.mkdir(exist_ok=True)
        p = OUT / f"{mod}_{datetime.now():%Y%m%d_%H%M%S}.json"
        data = r["data"] if r.get("data") is not None else r.get("bars")
        p.write_text(json.dumps({"module": mod, "log": s.lines, "data": data},
                                ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        s._say(f"\nReporte: {p}\n")


if __name__ == "__main__":
    App().mainloop()
