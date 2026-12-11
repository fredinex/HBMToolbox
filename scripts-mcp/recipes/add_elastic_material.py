"""Add a linear elastic material (*MAT_ELASTIC), for parts made from scratch.

Parameters
----------
title : str
density : float
youngs_modulus : float
poisson : float
    All in the deck's own units: steel in t-mm-s is 7.85e-9, 210000, 0.3; in kg-mm-ms
    7.85e-6, 210, 0.3.

Prints the new material's id.
"""


def run(deck, *, title, density, youngs_modulus, poisson=0.3):
    if not (density > 0 and youngs_modulus > 0 and -1 < poisson < 0.5):
        raise SystemExit("density and Young's modulus are positive, Poisson's ratio below "
                         "0.5 -- the run fails and makes no version")
    mat = deck.add_material_elastic(deck.get_new_material_id(), str(title))
    mat.ro, mat.e, mat.pr = float(density), float(youngs_modulus), float(poisson)
    print(f"material {mat.mid}: {title}")
