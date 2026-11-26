# Install

Part of the mindmap collection: installed as `mindmap-synaptome`, imported as `synaptome`.
It needs Python 3.10 or later. Its dependencies are NumPy, pandas, SciPy, Matplotlib and PyArrow.

=== "pip"

    ```bash
    pip install git+https://github.com/NinoHerve/mindmap-synaptome
    ```

=== "uv"

    ```bash
    uv add git+https://github.com/NinoHerve/mindmap-synaptome
    ```

To run the tutorials, add JupyterLab:

```bash
pip install jupyterlab
jupyter lab tutorials/
```

[Tutorial 00](tutorials/00_setup.ipynb) walks through a fresh setup and checks it.

## For development

```bash
git clone https://github.com/NinoHerve/mindmap-synaptome
cd mindmap-synaptome
uv sync --extra dev            # tests, linting, notebooks
uv sync --extra dev --extra docs   # and this site (mkdocs serve)
```

See [contributing](development/contributing.md).
