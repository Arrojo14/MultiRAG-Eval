"""Prompt texts shipped as `<name>.txt` files beside this module.

Each file holds its prompt exactly: `load` returns the bytes verbatim, nothing stripped, so a
one-line prompt is saved without a trailing newline and the judge brief keeps the one it ends
with. The SubQ prompt-cache prefix depends on the answer prompt and the context preamble.
"""

from importlib import resources

_SUFFIX = ".txt"


def load(name: str) -> str:
    """Read one prompt file verbatim.

    Args:
        name: The file name without its `.txt` suffix, e.g. `answer_system`.

    Returns:
        The prompt text, byte-identical to the file.

    Raises:
        FileNotFoundError: If no prompt file has that name.
    """
    return resources.files(__name__).joinpath(f"{name}{_SUFFIX}").read_bytes().decode("utf-8")
