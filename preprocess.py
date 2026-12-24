"""Prepare the AirfRANS OpenFOAM dataset on 200 Chebyshev–Lobatto stations.

This is a small starter file. The real code is in neurafoil/cli/preprocess.py. Run this first,
because training and evaluation need the prepared data.
"""

from neurafoil.cli.preprocess import main

if __name__ == "__main__":
    main()
