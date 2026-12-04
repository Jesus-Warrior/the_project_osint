"""Con DVP_SINGLE=1 (o true/yes/on) las pruebas corren contra los módulos EMBEBIDOS en ../darkvaderpsy.py
en lugar de contra los archivos sueltos de esta carpeta. Cualquier otro valor (0, false, vacío) usa los sueltos."""
import os
import sys
from pathlib import Path

if os.environ.get("DVP_SINGLE", "").strip().lower() in ("1", "true", "yes", "on"):
    try:
        import tkinter  # noqa: F401
    except ImportError:
        pass  # sin Tk la app no se importa; las pruebas que la necesitan se saltan solas (importorskip)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        sys.modules.pop("triangulationv1", None)
        import darkvaderpsy
        darkvaderpsy._embedded("triangulationv1")  # queda en sys.modules; `import triangulationv1` lo reutiliza
