"""Pruebas de build_single.py y conftest.py: build determinista, integridad del archivo generado frente a las
partes (detecta ediciones manuales o un generado desactualizado) y registro de módulos en modo DVP_SINGLE."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import build_single as bs

D = Path(bs.__file__).resolve().parent
GEN = bs.OUT
try:
    import tkinter  # noqa: F401  (el conftest en modo single importa la app, que necesita Tk)
    HAS_TK = True
except ImportError:
    HAS_TK = False
needs_gen = pytest.mark.skipif(not GEN.is_file(), reason="aún no existe ../darkvaderpsy.py (ejecuta build_single.py)")


def test_build_is_deterministic(tmp_path):
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    bs.build(a, quiet=True)
    bs.build(b, quiet=True)
    assert a.read_bytes() == b.read_bytes()


def test_verify_detects_tampered_src(tmp_path):
    text = bs.build(tmp_path / "x.py", quiet=True).read_text(encoding="utf-8")
    # se altera el CONTENIDO del literal sin cambiar su forma (literal_eval no admite concatenar cadenas)
    i = text.index("_RECON_SH = r") + len("_RECON_SH = r") + 3  # justo tras el delimitador de apertura
    with pytest.raises(AssertionError, match="_RECON_SH"):
        bs.verify(text[:i] + "# editado a mano\n" + text[i:])


def test_build_rejects_syntax_error_in_embedded_part_and_writes_nothing(tmp_path, monkeypatch):
    broken = {**bs.parts(), "generate_circle": "def roto(:\n"}
    monkeypatch.setattr(bs, "parts", lambda: broken)  # el generado embebe lo mismo -> no hay desajuste previo
    out = tmp_path / "x.py"
    with pytest.raises(SyntaxError):
        bs.build(out, quiet=True)
    assert not out.exists()  # verify corre antes de escribir


@needs_gen
def test_generated_file_embeds_exact_parts():
    bs.verify(GEN.read_text(encoding="utf-8"))


@needs_gen
def test_generated_file_is_up_to_date(tmp_path):
    fresh = bs.build(tmp_path / "fresh.py", quiet=True)
    assert GEN.read_text(encoding="utf-8") == fresh.read_text(encoding="utf-8"), \
        "../darkvaderpsy.py difiere de las partes: ejecuta `python3 build_single.py` (no edites el generado)"


def _run_conftest(flag):
    code = ("import runpy, sys; runpy.run_path('conftest.py'); "
            "m = sys.modules.get('triangulationv1'); print(getattr(m, '__file__', None))")
    env = {**os.environ, "DVP_SINGLE": flag}
    r = subprocess.run([sys.executable, "-c", code], cwd=D, env=env, capture_output=True, text=True)
    return r


@needs_gen
@pytest.mark.skipif(not HAS_TK, reason="sin tkinter no se puede importar la app embebida")
def test_conftest_single_mode_registers_embedded_module():
    pytest.importorskip("tkinter")  # `import darkvaderpsy` (la app es Tkinter) lo necesita
    r = _run_conftest("1")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().startswith("<embebido:triangulationv1"), r.stdout


@pytest.mark.parametrize("flag", ["0", "false", ""])
def test_conftest_other_values_use_loose_parts(flag):
    r = _run_conftest(flag)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "None"  # no se registró ningún módulo embebido


def test_build_does_not_overwrite_on_verify_failure(tmp_path, monkeypatch):
    out = tmp_path / "x.py"
    out.write_text("ORIGINAL")
    real = bs.parts()
    monkeypatch.setattr(bs, "parts", lambda: {**real, "generate_circle": "def roto(:\n"})
    with pytest.raises(SyntaxError):
        bs.build(out, quiet=True)
    assert out.read_text() == "ORIGINAL"  # el contrato clave: un fallo no pisa el archivo anterior


@pytest.mark.skipif(shutil.which("bash") is None, reason="requiere bash")
def test_build_rejects_broken_shell_script(tmp_path, monkeypatch):
    out = tmp_path / "x.py"
    real = bs.parts()
    monkeypatch.setattr(bs, "parts", lambda: {**real, "sh": "if then\n"})  # embebido bien, pero .sh inválido
    with pytest.raises(AssertionError, match="bash -n"):
        bs.build(out, quiet=True)
    assert not out.exists()
