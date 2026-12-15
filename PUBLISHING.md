# Publishing checklist

This directory is ready for public deposition. Four tokens must be replaced
with real values **before** upload, because no publishing credentials were
available at build time:

| Token | Meaning | Where it appears |
|---|---|---|
| `{{ZENODO_DOI}}` | DOI of the Zenodo archive, e.g. `10.5281/zenodo.12345678` | `pyproject.toml`, `CITATION.cff`, manuscript Code availability |
| `{{GITHUB_URL}}` | Public source repository, e.g. `https://github.com/<owner>/lamina` | `pyproject.toml`, `CITATION.cff`, manuscript Code availability |
| `{{PYPI_URL}}` | PyPI project page, normally `https://pypi.org/project/lamina-spatial/` | manuscript Code availability |
| `{{AUTHOR_LIST}}` | Final author names in Zenodo/CITATION.cff order | `.zenodo.json`, `CITATION.cff`, `LICENSE` |

## 1. Local verification

```bash
cd lamina
python -m unittest discover -s tests -v
python examples/run_demo.py
python -m pip install --upgrade build twine
python -m build
python -m twine check dist/*
```

`dist/` will contain `lamina_spatial-0.1.0.tar.gz` and
`lamina_spatial-0.1.0-py3-none-any.whl`.

## 2. Public source repository

The public repository already exists at
`https://github.com/sunxuwu/lamina-spatial` and contains the v0.1.0 source tree
(`LICENSE`, `CITATION.cff`, `.zenodo.json`, `README.md`, `CHANGELOG.md`, `src/`,
`tests/` and `examples/`). To make a new release, commit locally and push to
`main`.

## 3. Deposit the archived release on Zenodo

Upload the source tarball from `dist/` to a new Zenodo record of type
*software*, set licence to MIT, and paste the contents of `.zenodo.json` into
the metadata form (or use the Zenodo API with a personal access token).
Zenodo can also be linked to the GitHub repository for automatic archiving.
Publishing the record mints a permanent DOI.

## 4. Publish to PyPI (optional but recommended)

```bash
python -m twine upload --repository testpypi dist/*
python -m pip install --index-url https://test.pypi.org/simple/ lamina-spatial
python -m twine upload dist/*
```

Requires a PyPI API token stored in `TWINE_USERNAME=__token__` and
`TWINE_PASSWORD=<your-token>` (or a configured `.pypirc`).

## 5. Fill in the real identifiers everywhere

From the project root:

```bash
python analysis/finalize_release.py \
  --doi 10.5281/zenodo.<RECORD_ID> \
  --repo https://github.com/<owner>/lamina \
  --pypi https://pypi.org/project/lamina-spatial/
```

This script substitutes the four tokens in `pyproject.toml`, `CITATION.cff`,
the manuscript sources and the Word-source markdown, rebuilds the package
distributions with the final metadata, and emits a new Word manuscript
(`稿件_LAMINA_顶刊手稿_软件发布版.docx`). Re-run `python -m build` afterwards if
the Python metadata has changed.

## Licence and attribution

MIT. Authors must be finalised before public deposition; the placeholder
"The LAMINA authors" is used because the manuscript author list is not yet
complete.
