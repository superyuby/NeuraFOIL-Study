"""Airfoil geometry, prepared CFD cases and training features.

The data moves through these files in order:

- openfoam.py (or cache.py) reads the raw simulation results.
- preprocessing.py turns each simulation into 200 stations per surface and saves it.
- io.py loads the saved cases again and checks them.
- normalization.py measures averages and typical errors on the training cases.
- dataset.py builds the inputs and targets for the network.

Three helpers sit next to them. grid.py defines the 200 stations, naca.py draws standard airfoil
shapes from a formula, and forces.py adds up pressure and friction to check the sampling.
"""
