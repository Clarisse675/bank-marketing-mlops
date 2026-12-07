"""Tests unitaires de la recherche d'hyperparamètres."""

import pytest

from src.mlops_projet.models.pipeline import MODELES, build_pipeline
from src.mlops_projet.models.tuning import GRILLES, rechercher


@pytest.mark.parametrize("model", MODELES)
def test_noms_grille_valides(model):
    params_test = {nom: valeurs[0] for nom, valeurs in GRILLES[model].items()}
    pipe = build_pipeline(model)
    pipe.set_params(**params_test)


def test_rechercher_logreg(jeu):
    X, y = jeu
    grid = rechercher("logreg", "standard", X, y)
    assert grid.best_params_["modele__C"] in GRILLES["logreg"]["modele__C"]
