"""Native file selection for room projects.

Pygame has no file dialog, so the operating system's one is opened through
Tkinter (part of the Python standard library).
"""

from pathlib import Path
from tkinter import TclError, Tk, filedialog
from typing import Optional


class FileDialogError(RuntimeError):
    """Raised when the native project-file dialog cannot be opened."""


def choose_dxf_file() -> Optional[Path]:
    """Ask the user to pick a ``.dxf`` file.

    Returns the chosen path, or ``None`` if the dialog was cancelled.

    Raises:
        FileDialogError: If Tk is not available (e.g. no display).
    """
    try:
        # Tk needs a root window; it is created hidden and destroyed right
        # after, so only the dialog itself appears.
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
    # askopenfilename returns "" when the user cancels.
    return Path(selected) if selected else None
