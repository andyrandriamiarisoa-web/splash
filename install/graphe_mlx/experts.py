"""Projections routées MLX. Les activations et le routeur restent ceux du modèle."""

import ctypes as c
import math
import os
from copy import copy
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import weakref

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_unflatten
from mlx_lm.models.cache import KVCache, RotatingKVCache, make_prompt_cache
from mlx_lm.models.dbrx import SparseMoeBlock as BlocDbrx
from mlx_lm.models.deepseek_v2 import DeepseekV2MoE
from mlx_lm.models.glm4_moe import MoE as BlocGlm4
from mlx_lm.models.mixtral import MixtralSparseMoeBlock
from mlx_lm.models.olmoe import OlmoeSparseMoeBlock
from mlx_lm.models.qwen3_moe import Qwen3MoeSparseMoeBlock
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchLinear
from install.delta import layout


def pas_lignes(forme):
    """Pas en éléments d’un tenseur safetensors contigu, axe intérieur en dernier."""
    produit, pas = 1, []
    for taille in reversed(forme):
        pas.append(produit)
        produit *= taille
    return tuple(reversed(pas))


class PlanPoids:
    def __init__(self, fichier, description, nom, poids, nombre, transpose=False, debuts=None):
        (dtype, forme), debut, fin = description
        forme = tuple(forme)
        vue = tuple(reversed(poids.shape)) if transpose else tuple(poids.shape)
        if debuts is None:
            if vue != forme:
                raise ValueError(f'Dimensions incompatibles : {nom}')
            debuts = (0,) * len(vue)
        if (len(debuts) != len(forme) or len(vue) != len(forme)
                or any(d < 0 or n < 1 or d + n > f for d, n, f in zip(debuts, vue, forme))
                or (nombre is not None and (not vue or vue[0] != nombre or nombre < 1))):
            raise ValueError(f'Dimensions incompatibles : {nom}')
        if DTYPE_SAFETENSORS.get(poids.dtype) != dtype:
            raise ValueError(f'Type de poids incompatible : {nom}')
        self.fichier, self.transpose, self.dtype = fichier, transpose, poids.dtype
        self.stockage = np.dtype({'BF16': '<u2', 'F16': '<f2', 'F32': '<f4', 'U32': '<u4', 'U8': 'u1'}[dtype])
        octet = self.stockage.itemsize
        if fin - debut != math.prod(forme) * octet:
            raise ValueError(f'Taille incompatible : {nom}')
        pas = pas_lignes(forme)
        self.debut = debut + sum(d * p for d, p in zip(debuts, pas)) * octet
        self.nombre = nombre or 1
        self.pas_expert = pas[0] * octet if nombre is not None else 0
        self.forme = vue[1:] if nombre is not None else vue
        pas = pas[1:] if nombre is not None else pas
        self.octets = math.prod(self.forme) * octet
        # Coalescer le suffixe contigu. Une coupe gate/up sur les lignes tient
        # en une lecture par expert. Une coupe de colonnes ne lit que ses lignes.
        bloc = 1
        axes = len(self.forme)
        while axes and (self.forme[axes - 1] == 1 or pas[axes - 1] == bloc):
            axes -= 1
            bloc *= self.forme[axes]
        self.bloc = bloc * octet
        self.preforme = self.forme[:axes]
        self.pas_blocs = tuple(p * octet for p in pas[:axes])

    def _bloc(self, position):
        brut = os.pread(self.fichier.fileno(), self.bloc, position)
        if len(brut) != self.bloc:
            raise OSError('Lecture incomplète du poids d’expert')
        return brut

    def lire(self, expert):
        if not 0 <= expert < self.nombre:
            raise ValueError('Indice d’expert hors limites')
        position = self.debut + expert * self.pas_expert
        if not self.preforme:
            brut = self._bloc(position)
        else:
            brut = bytearray(self.octets)
            for i, coord in enumerate(np.ndindex(self.preforme)):
                adresse = position + sum(c * p for c, p in zip(coord, self.pas_blocs))
                brut[i * self.bloc:(i + 1) * self.bloc] = self._bloc(adresse)
        tableau = np.frombuffer(brut, self.stockage).reshape(1, *self.forme)
        valeur = mx.array(tableau).view(self.dtype)
        return valeur.swapaxes(-1, -2) if self.transpose else valeur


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
        if not self.valeurs:
            return [lecture(int(e)) for e in experts]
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

    def capacite(self):
        return max(1, len(self.valeurs))

    def nouveau_routage(self):
        debut = self._lib.splash_arc_debut_routage
        debut.argtypes, debut.restype = [c.c_void_p], None
        debut(self._cache)

    def redimensionner(self, places):
        if places == len(self.valeurs):
            return
        indices = (c.c_int32 * places)()
        futurs = [None] * places
        redimensionner = self._lib.splash_arc_redimensionner
        redimensionner.argtypes = [c.c_void_p, c.c_uint32, c.POINTER(c.c_int32)]
        if redimensionner(self._cache, places, indices):
            raise RuntimeError('Redimensionnement du cache ARC impossible')
        for i, ancien in enumerate(indices):
            if ancien >= 0:
                futurs[i] = self.valeurs[ancien]
        self.valeurs = futurs


class CacheKVExperts:
    """Un emplacement ARC par expert de couche, partagé entre ses projections."""
    def __init__(self, projections, plafond_experts, plafond_global):
        groupes = {}
        self.groupe = []
        for _, nom, module, _, octets in projections:
            nombre = getattr(module, 'num_experts', 1)
            parent = (nom.rpartition('.')[0], nombre)
            identite, taille = groupes.get(parent, (len(groupes), 0))
            groupes[parent] = identite, taille + octets
            self.groupe.append(identite)
        # Des emplacements uniformes permettent à ARC de comparer tous les experts
        # et bornent les octets retenus même pour des couches de tailles différentes.
        self.octets_expert = max(taille for _, taille in groupes.values())
        self.maximum = min(sum(n for _, n in groupes), plafond_experts // self.octets_expert)
        self.plafond = plafond_global
        self.kv = ()
        self.stock = CacheExperts(max(1, min(self.maximum, plafond_global // self.octets_expert)))
        self.ajuster()

    def ajuster(self):
        utilises = sum(cache.nbytes for cache in self.kv)
        libres = self.plafond - utilises
        self.stock.redimensionner(min(self.maximum, max(0, libres) // self.octets_expert))
        if libres < 0:
            raise ValueError(f'Le cache KV seul dépasse le plafond partagé ({utilises} > {self.plafond} octets)')

    def capacite(self):
        self.ajuster()
        return self.stock.capacite()

    def charger(self, projection, experts, lecture, balayage):
        self.ajuster()
        entrees = self.stock.charger(self.groupe[projection], experts, lambda _: {}, balayage)
        for expert, entree in zip(experts, entrees):
            if projection not in entree:
                entree[projection] = lecture(int(expert))
        return [entree[projection] for entree in entrees]


def borne_kv_resident(modele, contexte):
    """Dimensionner les caches MLX ordinaires sur toute la fenêtre servie."""
    kv = make_prompt_cache(modele)
    if not kv or any(type(couche) not in (KVCache, RotatingKVCache) for couche in kv):
        return None
    # Un pas paresseux sur un cache jetable révèle les formes par couche sans
    # évaluer les logits. Le cache de la première requête sera créé séparément.
    modele(mx.array([[0]], dtype=mx.uint32), cache=kv)
    borne = 0
    for couche in kv:
        for etat in (couche.keys, couche.values):
            if etat is None or etat.ndim != 4 or etat.shape[0] != 1 or etat.shape[2] < 1:
                return None
            # La dernière allocation peut dépasser la fenêtre de step - 1
            # positions. Compter aussi les volumes rotatifs comme des volumes
            # pleins et réserver au moins quatre octets par composante.
            ligne = etat.shape[1] * etat.shape[3] * max(4, etat.itemsize)
            borne += ligne * (contexte + couche.step - 1)
    return borne


class PlansParExpert:
    """Un tenseur safetensors par expert, parfois répartis sur plusieurs fragments."""
    def __init__(self, sources, cles, poids):
        tranche = poids[0]
        self.plans = [PlanPoids(*sources[cle], cle, tranche, None) for cle in cles]
        self.octets = self.plans[0].octets

    def lire(self, expert):
        return self.plans[expert].lire(0)


class ProjectionIndividuelle(nn.Module):
    """Projection d’un expert appelé directement par le routeur du modèle."""
    def __init__(self, numero, reference, plans, cache):
        super().__init__()
        self.numero = numero
        self._plans = plans
        self._cache = cache
        self._gabarit = copy(reference)
        for parametre in plans:
            del self._gabarit[parametre]

    def _lire(self, _):
        projection = copy(self._gabarit)
        for nom, plan in self._plans.items():
            projection[nom] = plan.lire(0)[0]
        return projection

    def __call__(self, x):
        projection, = self._cache.charger(self.numero, [0], self._lire, False)
        resultat = projection(x)
        mx.eval(resultat)
        return resultat


def lots_de_routes(routes, places, nombre_experts):
    """Un lot conserve l’ordre et contient au plus autant d’experts distincts que de places."""
    if places >= nombre_experts or len(routes) <= places:
        yield 0, len(routes)
        return
    debut = 0
    presents = set()
    for i, expert in enumerate(routes):
        if expert not in presents and len(presents) == places:
            yield debut, i
            debut = i
            presents.clear()
        presents.add(expert)
    yield debut, len(routes)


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
        taille = self._cache.capacite()
        for debut, fin in lots_de_routes(routes, taille, self.experts):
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


def sources_dbrx(parent, module, sources):
    """Reproduit la découpe et la transposition de dbrx.Model.sanitize dans les en-têtes."""
    resultat = {}
    racine = '.'.join(filter(None, (parent, 'experts')))
    nombre = len(module.experts)
    for projection in ('v1', 'w1', 'w2'):
        cle = f'{racine}.mlp.{projection}'
        if cle not in sources:
            continue
        fichier, ((dtype, forme), debut, fin) = sources[cle]
        if len(forme) != 2 or not nombre or forme[0] % nombre or (fin - debut) % nombre:
            raise ValueError(f'Table d’experts invalide : {cle}')
        octets = (fin - debut) // nombre
        tranche = (dtype, (forme[0] // nombre, forme[1]))
        for i in range(nombre):
            nom = f'{racine}.{i}.{projection}.weight'
            if nom in sources:
                raise ValueError(f'Deux représentations du poids : {nom}')
            ligne = debut + i * octets
            resultat[nom] = fichier, (tranche, ligne, ligne + octets), projection == 'w2'
    return resultat


def sources_separees(nom, parametre, poids, nombre, modules, sources):
    parent, marque, projection = nom.rpartition('.switch_mlp.')
    if not marque:
        return None
    type_bloc = type(modules.get(parent))
    if projection not in ('gate_proj', 'down_proj', 'up_proj') or parametre not in ('weight', 'scales', 'biases'):
        return None
    # Ces graphes empilent les experts dans l’ordre du routeur dans Model.sanitize.
    if type_bloc is MixtralSparseMoeBlock:
        source = {'gate_proj': 'w1', 'down_proj': 'w2', 'up_proj': 'w3'}[projection]
    elif (type_bloc in (DeepseekV2MoE, BlocGlm4, OlmoeSparseMoeBlock)
          or type_bloc is Qwen3MoeSparseMoeBlock and parametre == 'weight'):
        source = projection
    else:
        return None
    cles = [f'{parent}.experts.{i}.{source}.{parametre}' for i in range(nombre)]
    if not any(cle in sources for cle in cles):
        return None
    for cle in cles:
        if cle not in sources:
            raise ValueError(f'Projection d’expert manquante : {cle}')
    if f'{nom}.{parametre}' in sources:
        raise ValueError(f'Deux représentations du poids : {nom}.{parametre}')
    return PlansParExpert(sources, cles, poids)


def ouvrir_fragments(dossier, fichiers):
    sources = {}
    for chemin in sorted(Path(dossier).glob('model*.safetensors')):
        fichier = fichiers.enter_context(chemin.open('rb'))
        for nom, description in layout(chemin.name, fichier, os.fstat(fichier.fileno()).st_size).items():
            if nom in sources:
                raise ValueError(f'Poids en double : {nom}')
            sources[nom] = fichier, description
    return sources


def experts_individuels(modules, sources):
    # Seules les projections dans la liste des experts sont routées. Le linéaire
    # qui calcule leurs scores, et les experts partagés, restent dans le graphe.
    individuels, tranches = set(), {}
    for parent, module in modules.items():
        experts = module.get('experts')
        if not isinstance(experts, (list, tuple)) or not all(isinstance(e, nn.Module) for e in experts):
            continue
        if type(module) is BlocDbrx:
            tranches.update(sources_dbrx(parent, module, sources))
        for i, expert in enumerate(experts):
            for feuille, projection in expert.named_modules():
                if type(projection) in (nn.Linear, nn.QuantizedLinear):
                    individuels.add('.'.join(filter(None, (parent, 'experts', str(i), feuille))))
    return individuels, tranches


def plan_parametre(nom, parametre, poids, nombre, modules, sources, tranches, origines):
    cle = f'{nom}.{parametre}'
    if origines is not None:
        source = origines.projection(poids)
        if isinstance(source, str):
            if source != cle and cle in sources:
                raise ValueError(f'Deux représentations du poids : {cle}')
            return PlanPoids(*sources[source], source, poids, nombre)
        if isinstance(source, tuple):
            brut, debuts = source
            if brut != cle and cle in sources:
                raise ValueError(f'Deux représentations du poids : {cle}')
            return PlanPoids(*sources[brut], brut, poids, nombre, debuts=debuts)
        if isinstance(source, list) and nombre is not None and len(source) == nombre:
            if cle in sources:
                raise ValueError(f'Deux représentations du poids : {cle}')
            return PlansParExpert(sources, source, poids)
        if cle not in tranches:
            raise ValueError(f'Transformation de poids sans lecture équivalente : {cle}')
    elif nombre is not None:
        plan = sources_separees(nom, parametre, poids, nombre, modules, sources)
        if plan is not None:
            return plan
    if cle in tranches:
        fichier, description, transpose = tranches[cle]
        return PlanPoids(fichier, description, cle, poids, nombre, transpose=transpose)
    if cle not in sources:
        raise ValueError(f'Projection absente sous son nom MLX : {cle}')
    return PlanPoids(*sources[cle], cle, poids, nombre)


def adapter(modele, dossier, budget, *, origines=None, plafond_partage=None, contexte=None):
    """À appeler après load(lazy=True), avant la première évaluation des poids."""
    with ExitStack() as fichiers:
        sources = ouvrir_fragments(dossier, fichiers)
        modules = dict(modele.named_modules())
        individuels, tranches = experts_individuels(modules, sources)
        projections, tailles = [], Counter()
        for nom, module in modules.items():
            if nom in individuels:
                nombre, classe = None, ProjectionIndividuelle
            elif type(module) in (SwitchLinear, QuantizedSwitchLinear):
                nombre, classe = module.num_experts, Projection
            else:
                continue
            plans = {p: plan_parametre(nom, p, poids, nombre, modules, sources, tranches, origines)
                     for p, poids in module.parameters().items()}
            octets = sum(plan.octets for plan in plans.values())
            tailles[octets] += nombre or 1
            projections.append((classe, nom, module, plans, octets))
        minimum = sum(tailles)
        if not projections or (plafond_partage is None and budget < minimum):
            raise ValueError(f'Projections routées absentes ou cache insuffisant (minimum {minimum} octets)')
        total = sum(n * octets for octets, n in tailles.items())
        if contexte and plafond_partage is None and total <= budget:
            return None
        if plafond_partage is not None and contexte and total <= min(budget, plafond_partage):
            borne = borne_kv_resident(modele, contexte)
            if borne is not None and total + borne <= plafond_partage:
                modele._octets_kv_resident_splash = plafond_partage - total
                return None
        if plafond_partage is None:
            caches = {octets: CacheExperts(min(n, 1 + (budget - minimum) * n // total)) for octets, n in tailles.items()}
        else:
            partage = CacheKVExperts(projections, budget, plafond_partage)
            modele._cache_kv_experts_splash = partage
            caches = dict.fromkeys(tailles, partage)
        remplacements = [(nom, classe(i, module, plans, caches[octets]))
                         for i, (classe, nom, module, plans, octets) in enumerate(projections)]
        modele.update_modules(tree_unflatten(remplacements))
        # Garder les fichiers ouverts tant que les projections peuvent demander leurs tranches.
        modele._fichiers_splash = fichiers.pop_all()
        weakref.finalize(modele, modele._fichiers_splash.close)
    return len(projections)


DTYPE_SAFETENSORS = {mx.uint32: 'U32', mx.uint8: 'U8', mx.float16: 'F16', mx.float32: 'F32', mx.bfloat16: 'BF16'}
