Running Tests
=====================================================================

Unit tests cover the main reconstruction, spectral unmixing, file-reading and command-line workflows of PATATO.
To run them, first get the source and install the development environment with `uv <https://docs.astral.sh/uv/>`_
(this builds a small C++ extension, so a C++ compiler is required):

.. code-block:: console

    git clone https://github.com/BohndiekLab/patato
    cd patato
    uv sync

Then run the tests from the ``tests`` directory:

.. code-block:: console

    cd tests
    uv run python -m unittest

This will output ok for each successful test. Note some of the tests will not run without a GPU, decreasing the coverage.

.. note::
    Running the tests currently modifies ``tests/test_data.hdf5``. Please do not commit changes to this file
    (restore it with ``git checkout tests/test_data.hdf5``).
