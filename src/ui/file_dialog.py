"""Native file selection for room projects."""

from pathlib import Path
from tkinter import TclError, Tk, filedialog
from typing import Optional


class FileDialogError(RuntimeError):
    """Raised when the native project-file dialog cannot be opened."""


def choose_dxf_file() -> Optional[Path]:
    try:
        root = Tk()
        root.withdraw()
        try:
            selected = filedialog.askopenfilename(
                parent=root,
                title="Abrir projeto",
                filetypes=(("Ficheiros DXF", "*.dxf"), ("Todos os ficheiros", "*.*")),
            )
        finally:
            root.destroy()
    except TclError as error:
        raise FileDialogError(
            "Não foi possível abrir o seletor de ficheiros: {}".format(error)
        ) from error
    return Path(selected) if selected else None
