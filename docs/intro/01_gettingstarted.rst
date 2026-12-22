Installation
================
In order to use PATATO, you must have a Python environment set up on your computer. PATATO supports Python 3.11 to 3.14. We recommend using uv (https://docs.astral.sh/uv/) to run Python. This will help you to avoid dependency conflicts. You can alternatively use Anaconda or virtual environments.

.. tip::
    If you are using Anaconda, you may wish to create a new environment before installing PATATO. This can be
    done by running the following command in the Anaconda prompt:

        conda create -n patato python=3.11

    Then activate the environment by running:

        conda activate patato

    You can then install PATATO as normal.

Installation
+++++++++++++

Option 1: Install using uv
------------------------------------------------------

Once you have Python installed and uv setup, you can install PATATO using uv. Pre-built wheels are published for Linux (x86_64), Windows and macOS (Apple silicon), so no compiler is needed on those platforms:

.. code-block:: bash
   :caption: Install PATATO using uv.

        uv add patato

To add GPU support, follow the guide on the JAX official guide here: (https://github.com/google/jax#installation).

Option 2: Install using pip
------------------------------------------------------

Once you have Python installed, you can install PATATO using pip:

.. code-block:: bash
   :caption: Install PATATO using pip.

        pip install patato

To add GPU support, follow the guide on the JAX official guide here: (https://github.com/google/jax#installation).

Option 3: Install from source
------------------------------------

To install the most recent version of PATATO from GitHub (this builds a small C++ extension, so a C++ compiler is required):

.. code-block:: bash
   :caption: Install PATATO from GitHub.

    pip install git+https://github.com/BohndiekLab/patato

Option 4: Install from source (editable)
----------------------------------------------------------

To install the development version of PATATO from GitHub and allow editing for development purposes:

.. code-block:: bash
   :caption: Install PATATO from source.

        cd /path/to/installation/directory
        git clone https://github.com/BohndiekLab/patato
        cd patato
        pip install -e .

Optional features
------------------------------------

Some features need extra packages, which can be installed as "extras":

.. code-block:: bash

    pip install "patato[ipasc]"   # export to the IPASC data format
    pip install "patato[opencl]"  # OpenCL-accelerated reconstruction

CuPy (for CUDA GPUs) is not installed as an extra because the right package depends on your CUDA version (for example ``cupy-cuda12x``).
