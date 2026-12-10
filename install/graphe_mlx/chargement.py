"""Charger le graphe MLX-LM avec la provenance de ses tenseurs d’experts."""
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from sysconfig import get_config_var

from mlx_lm.utils import _get_classes, load_model

from .experts import adapter


@lru_cache(maxsize=1)
def lecteur_origines():
    chemin = Path(__file__).resolve().parents[2] / 'build/graphe_mlx' / ('_splash_origines' + get_config_var('EXT_SUFFIX'))
    if not chemin.is_file():
        return None
    spec = spec_from_file_location('_splash_origines', chemin)
    extension = module_from_spec(spec)
    spec.loader.exec_module(extension)
    return extension.Origines


def charger_graphe(dossier, budget):
    dossier = Path(dossier)
    lecteur = lecteur_origines()
    if lecteur is None:
        modele, config = load_model(dossier, lazy=True, trust_remote_code=False)
        return modele, config, adapter(modele, dossier, budget)

    origines = []

    def classes(config):
        classe, arguments = _get_classes(config)

        class ModeleAvecSources(classe):
            def sanitize(self, poids):
                # MLX-LM remet ici les tableaux bruts, avant les renommages,
                # empilements ou conversions propres à l’architecture.
                origines.append(lecteur(poids))
                normaliser = getattr(super(), 'sanitize', None)
                return normaliser(poids) if normaliser else poids

        return ModeleAvecSources, arguments

    modele, config = load_model(dossier, lazy=True, get_model_classes=classes, trust_remote_code=False)
    return modele, config, adapter(modele, dossier, budget, origines=origines.pop())
