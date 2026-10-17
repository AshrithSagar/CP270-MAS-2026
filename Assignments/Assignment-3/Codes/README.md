# Setup

This project uses `uv` for dependency management.
See <https://docs.astral.sh/uv/getting-started/installation/>
TL;DR, run:

```shell
curl -LsSf https://astral.sh/uv/install.sh | sh
```

---

**Installing dependencies**:

```shell
uv sync --all-groups --all-extras
```

**Running**:

To view the results in the terminal, run:

```shell
uv run q5.py
```

and to generate the `q5-results.txt` file, run:

```shell
uv run q5.py > q5-results.txt
```
