Pyvisgrid v0.3.0 (2026-12-14)
=============================


API Changes
-----------

- Added the argument ``normalized`` to ``Gridder.from_pyvisgen`` to scale visibilities that were simulated with ``normalize=True`` in ``pyvisgen`` back to the standard convention, in which an unpolarised source has ``V_11 = V_22 = I``. [`#90 <https://github.com/radionets-project/pyvisgrid/pull/90>`__]


Bug Fixes
---------

- - Fixed missing MJD to hours conversion in ungridded uv plot times [`#35 <https://github.com/radionets-project/pyvisgrid/pull/35>`__]

- - Fixes ``ValueError`` and ensures that the ``Time`` object is only created when ``show_times`` is ``True``. [`#39 <https://github.com/radionets-project/pyvisgrid/pull/39>`__]

- Fixed a bug where the dimensions of the visibility data were not checked correctly. This had allowed data with wrong dimensions to pass the check. [`#64 <https://github.com/radionets-project/pyvisgrid/pull/64>`__]

- Added cartopy and mergedeep dependencies.

  Fixed a bug in `Gridder.from_pyvisgen` that would raise an exception when `vis_data` was a Tensor and on a different device than `cpu`. [`#72 <https://github.com/radionets-project/pyvisgrid/pull/72>`__]

- Fixed the extraction of the Stokes components from the visibilities of ``pyvisgen``. The correlations were paired as ``[XX, XY, YX, YY]`` although ``pyvisgen`` provides them as ``[V_11, V_22, V_12, V_21]``, which gave a wrong Stokes I for polarised sources and wrong Stokes Q, U and V. The Stokes visibilities now follow the standard convention, e.g. :math:`I = (V_{11} + V_{22}) / 2`, and the factors of 2 and 0.5 that were added as workarounds in ``Gridder.from_pyvisgen`` and ``Gridder.from_ms`` are removed. ``Gridder.from_fits`` now uses the mean of the parallel hands instead of their sum, ``Gridder.from_ms`` uses the parallel hands of measurement sets with four correlations, and ``Gridder.from_uvh5`` scales the visibilities back if the file was simulated with ``normalize=True``. [`#90 <https://github.com/radionets-project/pyvisgrid/pull/90>`__]


Data Model Changes
------------------


New Features
------------

- ``pyvisgrid`` is now available on ``conda-forge`` and can be installed via ``mamba`` or ``pixi`` [`#44 <https://github.com/radionets-project/pyvisgrid/pull/44>`__]

- - Add ``GridDataSeries``` class
  - Add ``plotting.animations``` submodule
  - Update docstrings of ``plotting`` and ``core`` modules [`#50 <https://github.com/radionets-project/pyvisgrid/pull/50>`__]

- Added :meth:`pyvisgrid.core.gridder.Gridder.from_uvh5` to the Gridder class. This method allows gridding from `uvh5` files as implemented in pyvisgen. The keyword argument `station_ids_unavail` allows reducing the active antennas, thus reducing the operational capacity of the array without the need for full simulation rerun. [`#64 <https://github.com/radionets-project/pyvisgrid/pull/64>`__]

- Added ra/dec readout for uvh5 files to comply with Gridder class and new UVH5 file structure [`#65 <https://github.com/radionets-project/pyvisgrid/pull/65>`__]

- * Make animations module mandatory
  * Move dependencies of animations module from optional to mandatory [`#73 <https://github.com/radionets-project/pyvisgrid/pull/73>`__]

- - Add dirty beam to ``GridData`` class
  - Add plot of the dirty beam (PSF) to plotting and animation [`#88 <https://github.com/radionets-project/pyvisgrid/pull/88>`__]


Maintenance
-----------


Refactoring and Optimization
----------------------------

Pyvisgrid 0.2.0 (2025-09-25)
============================


API Changes
-----------


Bug Fixes
---------

- Downgraded the pinned version for ``numpy`` in ``pyproject.toml`` to avoid potential conflicts.
- Updated the docstring for the ``vis_data`` attribute in `GridData` to specify its shape for better clarity.
- Improved data selection and masking logic in ``GridData.from_ms`` to ensure correct row selection, flag masking, and shape alignment for measurement and channel data. This also fixes the handling of flagged data and ensures that the returned arrays are correctly filtered and shaped. [`#29 <https://github.com/radionets-project/pyvisgrid/pull/29>`__]


Data Model Changes
------------------


New Features
------------


Maintenance
-----------


Refactoring and Optimization
----------------------------
