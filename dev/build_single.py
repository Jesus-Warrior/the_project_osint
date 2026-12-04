#!/usr/bin/env python3
"""Genera ../darkvaderpsy.py (archivo único) a partir de las partes de esta carpeta:
darkvaderpsy_gui.py + generate_circle.py + triangulationv1.py + Nikto-Nmap-Amass.sh.
Las partes se embeben como copias literales; edita las partes y vuelve a ejecutar este script.

Antes de escribir se verifica el resultado (sintaxis del archivo y de cada parte embebida, e integridad
de _SRC/_RECON_SH frente a las partes); si algo falla no se toca el archivo existente."""
import ast
import shutil
import subprocess
import warnings
from pathlib import Path

D = Path(__file__).resolve().parent
OUT = D.parent / "darkvaderpsy.py"


def read(name):
    return (D / name).read_text(encoding="utf-8").rstrip("\n") + "\n"


def lit(src):
    """Literal de cadena cruda (r'''...''' o r\"\"\"...\"\"\"), legible y sin escapes."""
    for q in ("'''", '"""'):
        if q not in src and not src.endswith("\\\n"):
            return f"r{q}{src}{q}"
    raise SystemExit("La fuente contiene ambos delimitadores triples")


def sub(text, old, new):
    assert text.count(old) == 1, f"patrón no único o ausente: {old[:60]!r}"
    return text.replace(old, new)


def parts():
    """Fuentes embebidas, tal como deben aparecer en el archivo generado."""
    return {
        "generate_circle": read("generate_circle.py"),
        "triangulationv1": read("triangulationv1.py"),
        "sh": read("Nikto-Nmap-Amass.sh"),
    }


TEMPLATE = '''# ═══════════════ Módulos embebidos (copias literales; fuente en dev/) ═══════════════
_SRC = {
    "generate_circle": @@GC@@,
    "triangulationv1": @@TRI@@,
}
_RECON_SH = @@SH@@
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


'''


def verify(text, src=None):
    """Comprueba el texto generado: compila, y _SRC/_RECON_SH coinciden EXACTAMENTE con las partes.
    Compilar el archivo no basta: las partes embebidas son cadenas y su sintaxis no se revisaría."""
    src = src or parts()
    compile(text, "darkvaderpsy.py", "exec")
    found = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in ("_SRC", "_RECON_SH"):
            found[node.targets[0].id] = ast.literal_eval(node.value)
    if set(found) != {"_SRC", "_RECON_SH"}:
        raise AssertionError("no se encontró _SRC/_RECON_SH en el archivo generado")
    for name in ("generate_circle", "triangulationv1"):
        assert found["_SRC"].get(name) == src[name], f"_SRC[{name!r}] no coincide con {name}.py"
        compile(src[name], f"{name}.py", "exec")  # error de sintaxis en la parte embebida
    assert set(found["_SRC"]) == {"generate_circle", "triangulationv1"}, "_SRC con claves inesperadas"
    assert found["_RECON_SH"] == src["sh"], "_RECON_SH no coincide con Nikto-Nmap-Amass.sh"
    if shutil.which("bash"):
        r = subprocess.run(["bash", "-n"], input=src["sh"], text=True, capture_output=True)
        assert r.returncode == 0, f"Nikto-Nmap-Amass.sh no pasa `bash -n`: {r.stderr.strip()}"
    else:
        warnings.warn("bash no disponible: se omite `bash -n` sobre Nikto-Nmap-Amass.sh")


def build(out=None, quiet=False):
    out = Path(out or OUT)  # se resuelve en la llamada, no al definir la función
    src = parts()
    gui = read("darkvaderpsy_gui.py")
    gui = sub(gui, "DarkVaderPsy - suite unificada con interfaz gráfica (Tkinter).",
              "DarkVaderPsy - suite unificada en UN SOLO archivo (generado por dev/build_single.py).")
    gui = sub(gui, "numpy pandas requests matplotlib\n",
              "numpy pandas requests matplotlib scipy folium  (o: pip install -r requirements.txt)\n")
    gui = sub(gui, "import base64, io, json, logging, math, os, queue, re, shutil, signal, socket, ssl, subprocess, sys, threading",
              "import atexit, base64, io, json, logging, math, os, queue, re, shutil, signal, socket, ssl, subprocess, sys, tempfile, threading, types")
    gui = sub(gui, "    if str(HERE) not in sys.path:\n        sys.path.insert(0, str(HERE))\n    import generate_circle as gc\n",
              '    gc = _embedded("generate_circle")\n')
    gui = sub(gui, "    if str(HERE) not in sys.path:\n        sys.path.insert(0, str(HERE))\n    import triangulationv1 as tri\n",
              '    tri = _embedded("triangulationv1")\n')
    gui = sub(gui, '    script = HERE / "Nikto-Nmap-Amass.sh"\n    if not script.is_file():\n        raise FileNotFoundError("Falta Nikto-Nmap-Amass.sh junto al script")\n',
              "    script = _recon_script()\n")
    block = (TEMPLATE.replace("@@GC@@", lit(src["generate_circle"]))
                     .replace("@@TRI@@", lit(src["triangulationv1"]))
                     .replace("@@SH@@", lit(src["sh"])))
    gui = sub(gui, 'if __name__ == "__main__":\n', block + 'if __name__ == "__main__":\n')
    verify(gui, src)  # antes de escribir: un fallo no deja un archivo roto ni pisa el anterior
    out.write_text(gui, encoding="utf-8")
    out.chmod(0o755)
    if not quiet:
        print(f"Generado: {out} ({out.stat().st_size // 1024} KB) — verificado")
    return out


if __name__ == "__main__":
    build()
