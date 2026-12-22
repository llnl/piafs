3D Navier-Stokes Examples
==========================

Examples for 3D viscous compressible flow.

Available Examples
------------------

3D Vortex Convection
~~~~~~~~~~~~~~~~~~~~

**Locations:**

* ``Examples/3D_NavierStokes/VortexConvection/XY``
* ``Examples/3D_NavierStokes/VortexConvection/XZ``
* ``Examples/3D_NavierStokes/VortexConvection/YZ``

Isentropic vortex in different planes.

Density Sine Wave
~~~~~~~~~~~~~~~~~

**Location:** ``Examples/3D_NavierStokes/DensitySineWave``

3D density wave advection.

Direct Numerical Simulation of Turbulence Decay
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Location:** ``Examples/3D_NavierStokes/DNS_IsotropicTurbulenceDecay``

Isotropic turbulence decay simulation. Requires:

* Large grid (128³ or higher)
* Parallel execution
* Significant computational resources

2D Riemann in 3D
~~~~~~~~~~~~~~~~

**Locations:**

* ``Examples/3D_NavierStokes/2D_RiemannCase4/XY``
* ``Examples/3D_NavierStokes/2D_RiemannCase4/XZ``
* ``Examples/3D_NavierStokes/2D_RiemannCase4/YZ``

2D Riemann problems in different planes (tests 3D implementation).

Beam-Induced Density Modulation and Density Fluctuations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

See :doc:`chemistry`.

Running 3D Examples
-------------------

3D examples typically require more resources:

.. code-block:: bash

   cd Examples/3D_NavierStokes/VortexConvection/XY
   cd aux && g++ init.C -o INIT && cd ..
   ./aux/INIT
   mpiexec -n 16 /path/to/piafs/bin/PIAFS-gcc-mpi

Visualization
-------------

.. code-block:: bash

   export PIAFS_DIR=/path/to/piafs
   python $PIAFS_DIR/Examples/Python/plotPrimitiveVars_xy_3DBinary.py
   python $PIAFS_DIR/Examples/Python/plotPrimitiveVars_xz_3DBinary.py
