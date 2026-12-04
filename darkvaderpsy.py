#!/usr/bin/env python3
"""DarkVaderPsy - suite unificada en UN SOLO archivo (generado por dev/build_single.py).
Dependencias: pip install textblob vaderSentiment opencv-python numpy pandas requests matplotlib scipy folium  (o: pip install -r requirements.txt)
Sistema: exiftool, whois. Para objetos: yolov3.cfg/.weights y coco.names junto al script.
"""
import atexit, base64, io, json, logging, math, os, queue, re, shutil, signal, socket, ssl, subprocess, sys, tempfile, threading, types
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
    gc = _embedded("generate_circle")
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
    script = _recon_script()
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
    tri = _embedded("triangulationv1")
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


# ═══════════════ Módulos embebidos (copias literales; fuente en dev/) ═══════════════
_SRC = {
    "generate_circle": r'''#!/usr/bin/env python3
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
''',
    "triangulationv1": r'''#!/usr/bin/env python3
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
''',
}
_RECON_SH = r'''#!/usr/bin/env bash
#
# Nikto-Nmap-Amass.sh — Reconocimiento de subdominios (Amass → Nmap → Nikto).
#
# USAR SOLO contra dominios e IP con autorización explícita por escrito.
# Requiere Linux (getent, GNU xargs/timeout) y las herramientas amass, nmap, nikto.
#
set -uo pipefail   # sin -e: queremos continuar si un escaneo individual falla

DOMAIN=""
OUTDIR="recon_$(date +%Y%m%d_%H%M%S)"
NMAP_TIMEOUT=600
NIKTO_TIMEOUT=300
AMASS_TIMEOUT=3600
PARALLEL=1
PASSIVE=0
VULN=0
ASSUME_YES=0
SCOPE_FILE=""

usage() {
  cat <<EOF
Uso: $0 -d DOMINIO [opciones]
  -d, --domain         Dominio objetivo (obligatorio)
  -o, --output         Directorio de salida (default: recon_YYYYMMDD_HHMMSS)
      --scope FILE     Archivo con CIDR/IP autorizados (uno por línea, # comentarios).
                       Las IP fuera de alcance se descartan. Requiere python3.
      --passive        Amass en modo pasivo (-passive; verifica tu versión con 'amass enum -h')
      --vuln           Añade el script NSE 'vuln' a Nmap (lento e intrusivo)
  -j, --parallel N     Escaneos simultáneos (default 1)
      --nmap-timeout S   Timeout por IP en Nmap (default 600)
      --nikto-timeout S  Timeout por objetivo web en Nikto (default 300)
      --amass-timeout S  Timeout total de Amass (default 3600)
  -y, --yes            Confirma que TIENES autorización y omite el aviso interactivo
  -h, --help           Ayuda

Flujo: Amass → limpieza → resolución DNS → (filtro de alcance) → confirmación
       → Nmap por IP única → Nikto por cada subdominio y puerto web detectado.
EOF
}

log()  { printf '[*] %s\n' "$*"; }
warn() { printf '[!] %s\n' "$*" >&2; }
die()  { printf '[x] %s\n' "$*" >&2; exit 1; }

need_val() { [[ $# -ge 2 && -n "${2:-}" ]] || die "Falta el valor de $1"; }
is_uint()  { [[ "$1" =~ ^[0-9]+$ ]] && [[ "$1" -gt 0 ]]; }

# ---- Argumentos ----
while [[ $# -gt 0 ]]; do
  case "$1" in
    -d|--domain)      need_val "$@"; DOMAIN="$2"; shift 2 ;;
    -o|--output)      need_val "$@"; OUTDIR="$2"; shift 2 ;;
    --scope)          need_val "$@"; SCOPE_FILE="$2"; shift 2 ;;
    -j|--parallel)    need_val "$@"; PARALLEL="$2"; shift 2 ;;
    --nmap-timeout)   need_val "$@"; NMAP_TIMEOUT="$2"; shift 2 ;;
    --nikto-timeout)  need_val "$@"; NIKTO_TIMEOUT="$2"; shift 2 ;;
    --amass-timeout)  need_val "$@"; AMASS_TIMEOUT="$2"; shift 2 ;;
    --passive)        PASSIVE=1; shift ;;
    --vuln)           VULN=1; shift ;;
    -y|--yes)         ASSUME_YES=1; shift ;;
    -h|--help)        usage; exit 0 ;;
    *) die "Argumento desconocido: $1" ;;
  esac
done

[[ -n "$DOMAIN" ]] || { usage; die "Falta -d/--domain"; }
DOMAIN=$(printf '%s' "$DOMAIN" | tr 'A-Z' 'a-z')
DOMAIN_RE='^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+$'
[[ "$DOMAIN" =~ $DOMAIN_RE ]] || die "Dominio inválido: $DOMAIN"

for v in NMAP_TIMEOUT NIKTO_TIMEOUT AMASS_TIMEOUT PARALLEL; do
  is_uint "${!v}" || die "$v debe ser un entero positivo (recibido: '${!v}')"
done
[[ -z "$SCOPE_FILE" || -r "$SCOPE_FILE" ]] || die "No se puede leer --scope: $SCOPE_FILE"

REQUIRED=(amass nmap nikto timeout getent awk xargs)
[[ -n "$SCOPE_FILE" ]] && REQUIRED+=(python3)
for cmd in "${REQUIRED[@]}"; do
  command -v "$cmd" >/dev/null 2>&1 || die "Herramienta requerida no encontrada: $cmd"
done

# ---- Directorios y log ----
mkdir -p "$OUTDIR" || die "No se pudo crear $OUTDIR"
LOG_FILE="$OUTDIR/run.log"
NMAP_DIR="$OUTDIR/nmap"; NIKTO_DIR="$OUTDIR/nikto"
STATUS_DIR="$OUTDIR/.status"; LOGS_DIR="$OUTDIR/logs"
mkdir -p "$NMAP_DIR" "$NIKTO_DIR" "$STATUS_DIR" "$LOGS_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

SUBS_RAW="$OUTDIR/amass_raw.txt"
SUBS="$OUTDIR/subdomains.txt"
RESOLVED_ALL="$OUTDIR/resolved_all.tsv"
TARGETS="$OUTDIR/targets.tsv"
SUMMARY="$OUTDIR/summary.tsv"

NMAP_SCRIPTS="http-enum,ssl-enum-ciphers"
(( VULN )) && NMAP_SCRIPTS+=",vuln"

# ---- Utilidades de escaneo (exportadas para xargs -P) ----

# Subdominios ya filtrados a [a-z0-9.-]; esto es una defensa extra para nombres de archivo.
safe_name() { printf '%s' "$1" | tr -c 'A-Za-z0-9.-' '_'; }

# Puertos abiertos de una IP (desde .gnmap): "80,443"
open_ports() {
  awk -F'Ports: ' '/Ports:/ {
        n = split($2, a, ", ")
        for (i = 1; i <= n; i++) {
          split(a[i], f, "/")
          if (f[2] == "open") printf "%s%s", (c++ ? "," : ""), f[1]
        }
      }' "$NMAP_DIR/$1.gnmap" 2>/dev/null
}

# Objetivos web de una IP: líneas "esquema puerto"
web_targets() {
  awk -F'Ports: ' '/Ports:/ {
        n = split($2, a, ", ")
        for (i = 1; i <= n; i++) {
          split(a[i], f, "/")
          if (f[2] == "open" && f[5] ~ /http/) {
            print ((f[5] ~ /ssl|https/) ? "https" : "http"), f[1]
          }
        }
      }' "$NMAP_DIR/$1.gnmap" 2>/dev/null
}

scan_nmap() {   # $1 = IP
  local ip="$1" rc
  log "Nmap  $ip"
  timeout "$((NMAP_TIMEOUT + 30))" nmap -sV -Pn -T4 \
      --host-timeout "${NMAP_TIMEOUT}s" --script="$NMAP_SCRIPTS" \
      -oA "$NMAP_DIR/$ip" "$ip" >/dev/null 2>"$LOGS_DIR/nmap_$ip.err"
  rc=$?
  if (( rc == 0 )); then echo ok > "$STATUS_DIR/nmap_$ip.txt"
  else echo "fail($rc)" > "$STATUS_DIR/nmap_$ip.txt"; warn "Nmap falló/timeout en $ip (rc=$rc)"; fi
}

scan_nikto() {  # $1 = "subdominio ip esquema puerto"
  local sub ip scheme port safe url out rc findings
  read -r sub ip scheme port <<<"$1"
  safe=$(safe_name "$sub")
  url="$scheme://$sub:$port"
  out="$NIKTO_DIR/${safe}_${port}.txt"
  log "Nikto $url"
  timeout "$((NIKTO_TIMEOUT + 30))" nikto -ask no -h "$url" \
      -maxtime "${NIKTO_TIMEOUT}s" -Format txt -output "$out" \
      >/dev/null 2>"$LOGS_DIR/nikto_${safe}_${port}.err"
  rc=$?
  # Conteo aproximado de hallazgos: líneas "+ ..." que no son cabecera/pie.
  findings=$(grep -E '^\+ ' "$out" 2>/dev/null \
      | grep -Eiv 'Target (IP|Hostname|Port)|Start Time|End Time|host\(s\) tested|SSL Info|^\+ Server:|No CGI' \
      | wc -l)
  (( rc == 0 )) || warn "Nikto falló/timeout en $url (rc=$rc)"
  printf '%s\t%s\t%s\t%s\t%s\n' "$sub" "$ip" "$port" "$([[ $rc -eq 0 ]] && echo ok || echo "fail($rc)")" \
      "$findings" > "$STATUS_DIR/nikto_${safe}_${port}.tsv"
}

build_summary() {
  local sub ip ports nst ntot nfind safe
  printf 'subdomain\tip\topen_ports\tnmap\tnikto_targets\tnikto_findings\n' > "$SUMMARY"
  [[ -s "$TARGETS" ]] || return 0
  while IFS=$'\t' read -r sub ip; do
    ports=$(open_ports "$ip")
    nst=$(cat "$STATUS_DIR/nmap_$ip.txt" 2>/dev/null || echo pendiente)
    safe=$(safe_name "$sub")
    read -r ntot nfind < <(cat "$STATUS_DIR/nikto_${safe}_"*.tsv 2>/dev/null \
        | awk -F'\t' '{n++; s += $5} END {print n+0, s+0}')
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$sub" "$ip" "${ports:--}" "$nst" "$ntot" "$nfind" >> "$SUMMARY"
  done < "$TARGETS"
}

cleanup() {
  trap - INT TERM
  warn "Interrumpido. Generando resumen parcial..."
  pkill -TERM -P "$$" 2>/dev/null
  build_summary
  log "Resumen parcial: $SUMMARY"
  sleep 0.3
  exit 130
}
trap cleanup INT TERM

export -f log warn safe_name open_ports web_targets scan_nmap scan_nikto
export NMAP_DIR NIKTO_DIR STATUS_DIR LOGS_DIR NMAP_TIMEOUT NIKTO_TIMEOUT NMAP_SCRIPTS

log "Salida:  $OUTDIR"
log "Dominio: $DOMAIN"
warn "Recuerda: solo escanear objetivos con autorización explícita por escrito."

# ---- 1) Amass ----
log "Enumerando subdominios con Amass..."
AMASS_ARGS=(enum -d "$DOMAIN" -o "$SUBS_RAW")
(( PASSIVE )) && AMASS_ARGS+=(-passive)
timeout "$AMASS_TIMEOUT" amass "${AMASS_ARGS[@]}" >"$OUTDIR/amass.log" 2>&1 \
  || warn "Amass terminó con error/timeout; se usa lo obtenido (ver $OUTDIR/amass.log)."

[[ -s "$SUBS_RAW" ]] || die "Amass no devolvió resultados. Abortando."

# Extrae FQDN del dominio, incluso desde líneas de relaciones de Amass v4
# ("a.ex.com (FQDN) --> a_record --> 1.2.3.4 (IPAddress)").
D_ESC=${DOMAIN//./\\.}
grep -Eiow "([A-Za-z0-9_-]+\.)*${D_ESC}" "$SUBS_RAW" \
  | tr 'A-Z' 'a-z' \
  | grep -E '^[a-z0-9]' | grep -v '_' \
  | awk 'length($0) <= 253' \
  | sort -u > "$SUBS"

N_SUB=$(wc -l < "$SUBS")
[[ "$N_SUB" -gt 0 ]] || die "Lista de subdominios vacía tras limpieza."
log "Subdominios únicos: $N_SUB"

# ---- 2) Resolución DNS ----
log "Resolviendo subdominios..."
: > "$RESOLVED_ALL"
while IFS= read -r s; do
  [[ -z "$s" ]] && continue
  while IFS= read -r ip; do
    [[ -z "$ip" ]] && continue
    case "$ip" in
      127.*|0.*) warn "Descartado $s → $ip (loopback/no enrutable)"; continue ;;
    esac
    printf '%s\t%s\n' "$s" "$ip" >> "$RESOLVED_ALL"
  done < <(getent ahostsv4 "$s" 2>/dev/null | awk '{print $1}' | sort -u)
done < "$SUBS"

[[ -s "$RESOLVED_ALL" ]] || die "Ningún subdominio resolvió a una IP válida."
log "Resueltos: $(cut -f1 "$RESOLVED_ALL" | sort -u | wc -l) subdominios, $(cut -f2 "$RESOLVED_ALL" | sort -u | wc -l) IP únicas"

# ---- 3) Filtro de alcance ----
if [[ -n "$SCOPE_FILE" ]]; then
  log "Aplicando alcance: $SCOPE_FILE"
  python3 - "$SCOPE_FILE" "$RESOLVED_ALL" > "$TARGETS" <<'PY' || die "Error al procesar --scope (¿CIDR inválido?)"
import sys, ipaddress
nets = []
for line in open(sys.argv[1]):
    line = line.split('#')[0].strip()
    if line:
        nets.append(ipaddress.ip_network(line, strict=False))
for line in open(sys.argv[2]):
    sub, ip = line.rstrip('\n').split('\t')
    if any(ipaddress.ip_address(ip) in n for n in nets):
        print(f"{sub}\t{ip}")
    else:
        print(f"[!] Fuera de alcance, descartado: {sub} -> {ip}", file=sys.stderr)
PY
  [[ -s "$TARGETS" ]] || die "Ningún objetivo dentro del alcance."
else
  cp "$RESOLVED_ALL" "$TARGETS"
  warn "Sin --scope: se escanearán TODAS las IP resueltas (pueden ser CDN/terceros)."
fi

# ---- 4) Confirmación ----
echo
log "Objetivos a escanear (subdominio → IP):"
sed 's/^/    /' "$TARGETS"
echo
if (( ASSUME_YES )); then
  log "Autorización confirmada con --yes."
else
  [[ -r /dev/tty ]] || die "Sin terminal interactiva: usa --yes para confirmar la autorización."
  printf '[?] ¿Tienes autorización escrita para escanear TODAS estas IP? [s/N] ' > /dev/tty
  read -r ans < /dev/tty
  [[ "$ans" == [sS] ]] || die "Cancelado por el usuario."
fi

# ---- 5) Nmap (una vez por IP única) ----
cut -f2 "$TARGETS" | sort -u > "$OUTDIR/ips.txt"
log "Nmap sobre $(wc -l < "$OUTDIR/ips.txt") IP únicas (paralelo: $PARALLEL)..."
xargs -a "$OUTDIR/ips.txt" -P "$PARALLEL" -I{} bash -c 'scan_nmap "$1"' _ {}

# ---- 6) Nikto (por subdominio y puerto web detectado) ----
JOBS="$OUTDIR/nikto_jobs.txt"
: > "$JOBS"
while IFS=$'\t' read -r sub ip; do
  while read -r scheme port; do
    [[ -n "${port:-}" ]] && printf '%s %s %s %s\n' "$sub" "$ip" "$scheme" "$port" >> "$JOBS"
  done < <(web_targets "$ip")
done < "$TARGETS"

if [[ -s "$JOBS" ]]; then
  log "Nikto sobre $(wc -l < "$JOBS") objetivos web (paralelo: $PARALLEL)..."
  xargs -a "$JOBS" -d '\n' -P "$PARALLEL" -I{} bash -c 'scan_nikto "$1"' _ {}
else
  warn "Nmap no detectó servicios web; se omite Nikto."
fi

# ---- 7) Resumen ----
build_summary
log "Escaneos completados."
log "Resumen: $SUMMARY"
log "Nmap   : $NMAP_DIR/"
log "Nikto  : $NIKTO_DIR/"
log "Log    : $LOG_FILE"
sleep 0.3   # deja que 'tee' vacíe su búfer antes de salir
'''
_EMB_MODULES, _EMB_FILES = {}, {}  # módulos Python embebidos / archivos embebidos (script .sh)


def _embedded(name):
    """Carga bajo demanda un módulo embebido (scipy/pandas no se importan al arrancar)."""
    if name not in _EMB_MODULES:
        m = types.ModuleType(name)
        m.__file__ = f"<embebido:{name}>"
        sys.modules[name] = m
        try:
            exec(compile(_SRC[name], m.__file__, "exec"), m.__dict__)
        except BaseException:
            sys.modules.pop(name, None)  # no dejar un módulo a medio inicializar (p. ej. si falta scipy)
            raise
        _EMB_MODULES[name] = m
    return _EMB_MODULES[name]


def _recon_script():
    """Escribe el script de recon embebido en un directorio temporal y devuelve su ruta."""
    if "sh" not in _EMB_FILES:
        d = Path(tempfile.mkdtemp(prefix="dvp_"))
        atexit.register(shutil.rmtree, d, ignore_errors=True)
        _EMB_FILES["sh"] = d / "Nikto-Nmap-Amass.sh"
        _EMB_FILES["sh"].write_text(_RECON_SH, encoding="utf-8")
        _EMB_FILES["sh"].chmod(0o700)
    return _EMB_FILES["sh"]


if __name__ == "__main__":
    App().mainloop()
