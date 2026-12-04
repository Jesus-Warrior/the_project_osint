"""Pruebas de humo de la integración (sin ventana): círculo, puente de logs de triangulación, guard de Linux,
_kill/spare y carga de módulos embebidos. No requieren folium (draw_map se sustituye)."""
import importlib
import sys
import types

import pytest

pytest.importorskip("tkinter")  # la app es Tkinter; sin Tk no se puede ni recolectar (skip, no error)

import triangulationv1 as tri  # con DVP_SINGLE=1 es el módulo embebido (ver conftest.py)

SINGLE = tri.__file__.startswith("<embebido")
g = importlib.import_module("darkvaderpsy" if SINGLE else "darkvaderpsy_gui")


class _Resp:
    def __init__(self, code, js=None):
        self.status_code, self._js = code, js

    def raise_for_status(self):
        pass

    def json(self):
        return self._js


def _fake_session():
    state = {"n": 0}  # el estado vive en el cierre: cada llamada a _fake_session() empieza desde cero

    class S:
        def post(self, url, json=None, timeout=None):
            state["n"] += 1  # 1.ª llamada: error transitorio; 2.ª: respuesta válida
            return _Resp(500) if state["n"] == 1 else _Resp(200, {"status": "ok", "lat": 40.4168, "lon": -3.7038, "accuracy": 300})
    return S


@pytest.fixture
def towers_csv(tmp_path):
    hdr = "Radio,MCC,MNC,LAC,CellID,Unit,Lon,Lat,Range,Samples,Changeable,Created,Updated,AverageSignal"
    pts = [tri.destination_point(40.4168, -3.7038, b, d) for b, d in zip((15, 105, 195, 285), (800, 1200, 1000, 1500))]
    rows = [f"LTE,214,7,{1000 + i},{2000 + i},2,{lo},{la},1500,5,0,0,0,-60" for i, (la, lo) in enumerate(pts)]
    f = tmp_path / "towers.csv"
    f.write_text("\n".join([hdr] + rows) + "\n")
    return str(f)


def test_circle_module(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    lines = []
    res = g.w_circle({"path": "19.9802, -102.2777, 10"}, lines.append)
    assert len(res["poly"]) == 181 and list((tmp_path / "output").glob("circle_*.kml"))
    with pytest.raises(ValueError):
        g.w_circle({"path": "abc"}, lines.append)


def test_triang_logs_reach_gui_without_accumulating_handlers(tmp_path, monkeypatch, towers_csv):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tri.time, "sleep", lambda s: None)
    maps = []
    monkeypatch.setattr(tri, "draw_map", lambda path, res: maps.append(path))  # sin folium: aquí solo importan los logs
    level_before, handlers_before = tri.LOGGER.level, list(tri.LOGGER.handlers)
    a = {"key": "TOKEN_SECRETO", "last": "40.4168,-3.7038", "path": towers_csv}
    shared = []
    for run in (1, 2):
        # sesión NUEVA en cada ejecución: si se reutilizara, la 2.ª no fallaría y no habría reintento que contar
        monkeypatch.setattr(tri.requests, "Session", _fake_session())
        g.w_triang(a, shared.append)
        assert sum("Reintento" in l for l in shared) == run, "los avisos se duplican entre ejecuciones"
    assert len(maps) == 2
    assert any("Torres válidas" in l for l in shared) and any("Consultando la API" in l for l in shared)
    assert not any("TOKEN_SECRETO" in l for l in shared)
    assert tri.LOGGER.handlers == handlers_before and tri.LOGGER.level == level_before


def test_recon_requires_linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(RuntimeError, match="Linux"):
        g.w_recon({"path": "example.test"}, lambda t: None)


def test_session_procs_without_proc(monkeypatch):
    def boom(_):
        raise FileNotFoundError("/proc")
    # se reemplaza solo el nombre `os` dentro del módulo de la GUI; el módulo os real no se toca
    monkeypatch.setattr(g, "os", types.SimpleNamespace(listdir=boom))
    assert g._session_procs(1) == []


def _kill_with(monkeypatch, procs, fail_on=()):
    killed = []

    def fake_kill(pid, sig):
        if pid in fail_on:
            raise ProcessLookupError(pid)
        killed.append((pid, sig))  # se registra también la señal enviada
    monkeypatch.setattr(g, "_session_procs", lambda sid: procs)
    monkeypatch.setattr(g, "os", types.SimpleNamespace(kill=fake_kill))
    return killed


def test_kill_skips_spared_comm(monkeypatch):
    killed = _kill_with(monkeypatch, [(1, "bash"), (2, "tee"), (3, "nmap")])
    g._kill(types.SimpleNamespace(pid=42), 15, spare=("tee",))
    assert killed == [(1, 15), (3, 15)]


def test_kill_without_spare_hits_everything_and_ignores_dead_pids(monkeypatch):
    killed = _kill_with(monkeypatch, [(1, "bash"), (2, "tee"), (3, "nmap")], fail_on=(1,))
    g._kill(types.SimpleNamespace(pid=42), 9)
    assert killed == [(2, 9), (3, 9)]  # pid muerto (1) no interrumpe a los demás; y la señal es SIGKILL (9)


@pytest.mark.skipif(not SINGLE, reason="_embedded solo existe en el archivo único (DVP_SINGLE=1)")
def test_embedded_failed_load_leaves_nothing_registered(monkeypatch):
    if not hasattr(g, "_embedded"):  # red de seguridad si se quita/ignora el skipif
        pytest.skip("_embedded solo existe en el archivo único (DVP_SINGLE=1)")
    monkeypatch.setitem(g._SRC, "roto", "import modulo_que_no_existe_xyz\n")
    with pytest.raises(ImportError):
        g._embedded("roto")
    assert "roto" not in sys.modules and "roto" not in g._EMB_MODULES
