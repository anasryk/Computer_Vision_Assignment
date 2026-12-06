from pathlib import Path

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parent
NOTEBOOKS = (
    ROOT / "Roll_No_24" / "Computer_Vision_Roll_24.ipynb",
    ROOT / "Roll_No_21" / "Computer_Vision_Roll_21.ipynb",
)


for notebook_path in NOTEBOOKS:
    notebook = nbformat.read(notebook_path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=600,
        kernel_name="computer-vision-assignment",
        resources={"metadata": {"path": str(notebook_path.parent)}},
    )
    client.execute()
    nbformat.write(notebook, notebook_path)
    print(f"Executed successfully: {notebook_path}")
