"""Projections routées MLX. Les activations et le routeur restent ceux du modèle."""

import ctypes as c
import math
import os
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import weakref

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_unflatten
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchLinear
from install.delta import layout


class PlanPoids:
    def __init__(self, fichier, description, nom, poids, nombre):
        (dtype, forme), self.debut, fin = description
        if tuple(forme) != tuple(poids.shape) or forme[0] != nombre or nombre < 1:
            raise ValueError(f'Dimensions incompatibles : {nom}')
        if DTYPE_SAFETENSORS.get(poids.dtype) != dtype:
            raise ValueError(f'Type de poids incompatible : {nom}')
        self.fichier = fichier
        self.forme = forme[1:]
        self.dtype = poids.dtype
        self.stockage = np.dtype({'BF16': '<u2', 'F16': '<f2', 'F32': '<f4', 'U32': '<u4', 'U8': 'u1'}[dtype])
        self.octets = math.prod(self.forme) * self.stockage.itemsize
        if fin - self.debut != self.octets * nombre:
            raise ValueError(f'Taille incompatible : {nom}')

    def lire(self, expert):
        brut = os.pread(self.fichier.fileno(), self.octets, self.debut + expert * self.octets)
        if len(brut) != self.octets:
            raise OSError('Lecture incomplète du poids d’expert')
        tableau = np.frombuffer(brut, self.stockage).reshape(1, *self.forme)
        return mx.array(tableau).view(self.dtype)


class CacheExperts:
    def __init__(self, places):
        lib = c.CDLL(str(Path(__file__).resolve().parents[2] / "build/libsplash_arc.dylib"))
        lib.splash_arc_creer.argtypes = [c.c_uint32]
        lib.splash_arc_creer.restype = c.c_void_p
        lib.splash_arc_liberer.argtypes = [c.c_void_p]
        lib.splash_arc_liberer.restype = None
        lib.splash_arc_planifier.argtypes = [c.c_void_p, c.POINTER(c.c_uint64), c.c_size_t, c.c_bool, c.POINTER(c.c_int32)]
        self._lib = lib
        self._cache = lib.splash_arc_creer(places)
        if not self._cache:
            raise MemoryError("Création du cache ARC impossible")
        self._fin = weakref.finalize(self, lib.splash_arc_liberer, self._cache)
        self.valeurs = [None] * places

    def charger(self, projection, experts, lecture, balayage):
        cles = (c.c_uint64 * len(experts))(*((projection << 32) | int(e) for e in experts))
        places = (c.c_int32 * len(experts))()
        if self._lib.splash_arc_planifier(self._cache, cles, len(experts), balayage, places):
            raise RuntimeError("Plan de lecture des experts impossible")
        for place in places:
            if place < 0:
                self.valeurs[~place] = None
        resultat = []
        for expert, place in zip(experts, places):
            if place < 0:
                place = ~place
            if self.valeurs[place] is None:
                self.valeurs[place] = lecture(int(expert))
            resultat.append(self.valeurs[place])
        return resultat


class Projection(nn.Module):
    def __init__(self, numero, reference, plans, cache):
        super().__init__()
        self.numero = numero
        self.experts = reference.num_experts
        self._plans = plans
        self._cache = cache
        self.quantification = None
        if isinstance(reference, QuantizedSwitchLinear):
            self.quantification = dict(bits=reference.bits, group_size=reference.group_size, mode=reference.mode)

    def _lire(self, expert):
        return {nom: plan.lire(expert) for nom, plan in self._plans.items()}

    def __call__(self, x, indices, sorted_indices=False):
        # Un préremplissage peut router plus d’experts que le cache ne contient de places.
        routes = np.asarray(indices).reshape(-1)
        if not len(routes) or routes.max() >= self.experts or routes.min() < 0:
            raise ValueError("Indice d’expert hors limites")
        aplati = mx.broadcast_to(x, (*indices.shape, *x.shape[-2:])).reshape(-1, *x.shape[-2:])
        resultats = []
        taille = len(self._cache.valeurs)
        for debut in range(0, len(routes), taille):
            fin = min(debut + taille, len(routes))
            experts, locaux = np.unique(routes[debut:fin], return_inverse=True)
            lignes = self._cache.charger(self.numero, experts, self._lire, len(routes) >= 3 * self.experts)
            poids = {nom: mx.concatenate([ligne[nom] for ligne in lignes]) for nom in self._plans}
            ids = mx.array(locaux.astype(np.uint32))
            entree = aplati[debut:fin]
            if self.quantification is None:
                y = mx.gather_mm(entree, poids['weight'].swapaxes(-1, -2), rhs_indices=ids, sorted_indices=sorted_indices)
            else:
                y = mx.gather_qmm(entree, poids['weight'], poids['scales'], poids.get('biases'), rhs_indices=ids,
                                  transpose=True, sorted_indices=sorted_indices, **self.quantification)
            if 'bias' in poids:
                y = y + mx.expand_dims(poids['bias'][ids], -2)
            mx.eval(y)  # Libère les poids temporaires avant le lot suivant.
            resultats.append(y)
        y = mx.concatenate(resultats) if len(resultats) > 1 else resultats[0]
        return y.reshape(*indices.shape, *y.shape[-2:])


def adapter(modele, dossier, budget):
    """À appeler après load(lazy=True), avant la première évaluation des poids."""
    with ExitStack() as fichiers:
        sources = {}
        for chemin in sorted(Path(dossier).glob('model*.safetensors')):
            fichier = fichiers.enter_context(chemin.open('rb'))
            for nom, description in layout(chemin.name, fichier, os.fstat(fichier.fileno()).st_size).items():
                if nom in sources:
                    raise ValueError(f'Poids en double : {nom}')
                sources[nom] = fichier, description
        projections = []
        tailles = Counter()
        for nom, module in modele.named_modules():
            if type(module) not in (SwitchLinear, QuantizedSwitchLinear):
                continue
            plans = {}
            octets = 0
            for parametre, poids in module.parameters().items():
                cle = f'{nom}.{parametre}'
                if cle not in sources:
                    raise ValueError(f'Projection absente sous son nom MLX : {cle}')
                plan = PlanPoids(*sources[cle], cle, poids, module.num_experts)
                plans[parametre] = plan
                octets += plan.octets
            tailles[octets] += module.num_experts
            projections.append((nom, module, plans, octets))
        minimum = sum(tailles)
        if not projections or budget < minimum:
            raise ValueError(f'Projections routées absentes ou cache insuffisant (minimum {minimum} octets)')
        total = sum(n * octets for octets, n in tailles.items())
        caches = {octets: CacheExperts(min(n, 1 + (budget - minimum) * n // total)) for octets, n in tailles.items()}
        remplacements = [(nom, Projection(i, module, plans, caches[octets])) for i, (nom, module, plans, octets) in enumerate(projections)]
        modele.update_modules(tree_unflatten(remplacements))
        # Garder les fichiers ouverts tant que les projections peuvent demander leurs tranches.
        modele._fichiers_splash = fichiers.pop_all()
    return len(projections)


DTYPE_SAFETENSORS = {mx.uint32: 'U32', mx.uint8: 'U8', mx.float16: 'F16', mx.float32: 'F32', mx.bfloat16: 'BF16'}
