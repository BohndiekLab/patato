# Contributing to PATATO

We'd love to get more people involved with PATATO to add additional features and make it better. Feel free to take a look at the list of issues on our GitHub repository or fork the repository and make your own updates.

* Please add tests for any new features.
* Please add documentation to any new features (see the existing codebase for examples). 
* Please follow the existing code style.
* Consider adding to the documentation (e.g. an example script to illustrate any new functionality). 

If you'd like to help out or for more information,
please contact Thomas Else at [telse@ic.ac.uk](mailto:telse@ic.ac.uk).

## Getting started

To get started, fork this repository on GitHub ([here](https://github.com/BohndiekLab/patato)). You should then clone your fork of the repository to your local machine and install it as editable, where you can make changes as desired. PATATO supports Python 3.11 to 3.14. We use [uv](https://docs.astral.sh/uv/) to manage the development environment (a C++ compiler is required, as PATATO includes a small C++ extension).

```bash
git clone https://github.com/YOUR_USER_NAME/patato.git
cd patato
uv sync
```

This installs PATATO in editable mode along with the development tools (for example the documentation tools). If you prefer pip, `pip install -e .` also works.

## Running tests

Please add tests corresponding to any code you would like to contribute. The test suites are currently located in the /tests directory. Please add them here. The following sequence of commands should then run successfully (from the patato root directory).

```bash
cd tests
uv run python -m unittest
```

Note that running the tests currently modifies `tests/test_data.hdf5`. Please do not commit changes to this file (restore it with `git checkout tests/test_data.hdf5`).

## Linting

We use [ruff](https://docs.astral.sh/ruff/) for linting and formatting; the configuration is in `pyproject.toml`. From the patato root directory:

```bash
uv run ruff check .          # lint (add --fix to apply safe fixes)
uv run ruff format .         # format
```

CI checks both. You can also run them automatically on every commit with [pre-commit](https://pre-commit.com/):

```bash
uvx pre-commit install
```

## Rebuilding the documentation

If you contribute to the documentation, you can test that documentation will build properly by running the following commands (from the patato root directory).

```bash
uv run sphinx-build -b html docs docs/_build/html
```

The documentation tools are in the `docs` dependency group, so if you only want to build the docs you can install just those with `uv sync --no-default-groups --group docs`.

This will build the documentation in html format in the `docs/_build/html` directory.
