"""Airfoil prediction with local convolutions and optional global self-attention.

An airfoil is the cross-section of a wing. Given its shape and the speed and angle of the air,
this package predicts how hard the air pushes and rubs on its surface.

Words used everywhere in this package:

- Chord: the straight distance from the nose to the tail. All lengths are divided by it.
- x/c: position along the chord, about 0 at the nose and exactly 1 at the tail.
- Station: one of the 200 fixed x positions where we store or predict a value.
- Leading edge: the nose. Trailing edge: the tail.
- AoA: angle of attack (also "incidence"), the angle between the airfoil and the incoming air.
- Re: Reynolds number. It combines speed, size and viscosity into one number.
- Cp: pressure on the surface, scaled to have no units. Negative means suction.
- Cf: friction on the surface, scaled the same way. Here, only its part along the wind.
- Cl and Cd: total lift and total drag, scaled the same way.
- CFD: the physics simulation (OpenFOAM) that gives us the "true" answers to learn from.

A good reading order: data/grid.py, data/openfoam.py, data/preprocessing.py, data/io.py,
data/normalization.py, data/dataset.py, model.py, training.py, inference.py, metrics.py,
evaluation.py, report.py.
"""
