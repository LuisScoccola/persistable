.. image:: pictures/logo.svg
  :width: 550
  :align: center

|

Persistent and stable clustering (Persistable) is a density-based clustering algorithm intended for exploratory data analysis.
What distinguishes Persistable from other clustering algorithms is its visualization capabilities.
Persistable's interactive mode lets you visualize multi-scale and multi-density cluster structure present in the data.
This is used to guide the choice of parameters that lead to the final clustering.


Installing
----------

From a checkout, install the core library with:

.. code-block::

    python -m pip install .

To use ``PersistableInteractive``, install the ``interactive`` extra instead:

.. code-block::

    python -m pip install '.[interactive]'

Published versions are available on `PyPI <https://pypi.org/project/persistable-clustering/>`_.


Contents
--------

.. toctree::
    :maxdepth: 2

    quickstart
    introductiontopersistable
    abitoftheory 
    links
    api
