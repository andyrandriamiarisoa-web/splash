"""Charger le graphe MLX-LM avec la provenance de ses tenseurs d’experts."""
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from sysconfig import get_config_var

from mlx.utils import tree_flatten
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


def charger_graphe(dossier, budget, *, plafond_resident=None, plafond_partage=None, contexte=None):
    dossier = Path(dossier)
    lecteur = lecteur_origines()
    origines = []

    def classes(config):
        classe, arguments = _get_classes(config)

        class ModeleAvecSources(classe):
            def sanitize(self, poids):
                # MLX-LM remet ici les tableaux bruts, avant les renommages,
                # empilements ou conversions propres à l’architecture.
                if lecteur:
                    origines.append(lecteur(poids))
                normaliser = getattr(super(), 'sanitize', None)
                return normaliser(poids) if normaliser else poids

            def __call__(self, *args, **kwargs):
                partage = getattr(self, '_cache_kv_experts_splash', None)
                limite_kv = getattr(self, '_octets_kv_resident_splash', None)
                if partage is None and limite_kv is None:
                    return super().__call__(*args, **kwargs)
                # MLX-LM transmet le cache de la requête à chaque préremplissage
                # et à chaque pas de décodage. Il n’y a qu’une génération active.
                cache = kwargs.get('cache')
                if len(args) > 1 and 'cache' not in kwargs:
                    from inspect import signature
                    cache = signature(super().__call__).bind(*args, **kwargs).arguments.get('cache')
                if limite_kv is not None:
                    def verifier():
                        if cache and sum(couche.nbytes for couche in cache) > limite_kv:
                            raise ValueError('Les états KV dépassent la place réservée avec les experts résidents')
                    verifier()
                    sortie = super().__call__(*args, **kwargs)
                    verifier()
                    return sortie
                partage.kv = cache if cache is not None else ()
                try:
                    partage.stock.nouveau_routage()
                    partage.ajuster()
                    sortie = super().__call__(*args, **kwargs)
                    partage.ajuster()
                    return sortie
                finally:
                    partage.kv = ()

        return ModeleAvecSources, arguments

    modele, config = load_model(dossier, lazy=True, get_model_classes=classes if lecteur or plafond_partage is not None else _get_classes,
                                trust_remote_code=False)
    if plafond_resident is not None and plafond_partage is None:
        # Le graphe peut réorganiser ou convertir les poids. Compter ses tenseurs
        # définitifs avant leur évaluation, même si les fichiers étaient plus petits.
        octets = sum(p.nbytes for _, p in tree_flatten(modele.parameters()))
        if 0 < octets <= plafond_resident:
            return modele, config, None
    nombre = adapter(modele, dossier, budget, origines=origines.pop() if origines else None,
                     plafond_partage=plafond_partage, contexte=contexte)
    return modele, config, nombre
