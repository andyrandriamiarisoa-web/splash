"""Compare les sorties routées à MLX pour un lot trié et pour un lot ordinaire."""

import json
import os
from contextlib import ExitStack
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.cache import KVCache, make_prompt_cache
from mlx_lm.models import dbrx, deepseek_v2, gemma4_text, glm4_moe, mistral4, mixtral, olmoe, phimoe, qwen3_moe
from mlx_lm.models.switch_layers import SwitchLinear
from mlx_lm.utils import load_model

from install.graphe_mlx.chargement import charger_graphe, lecteur_origines
from install.graphe_mlx.experts import CacheKVExperts, PlanPoids, adapter, borne_kv_resident, ouvrir_fragments


class Projections(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = SwitchLinear(64, 32, 7, bias=True)
        self.affine = SwitchLinear(64, 32, 7, bias=True).to_quantized(group_size=32)


class TestProjections(unittest.TestCase):
    def test_eviction_globale_par_expert_quand_le_kv_grandit(self):
        module = SwitchLinear(2, 4, 3)
        p = [(None, 'couche.experts.' + nom, module, {}, 32) for nom in ('gate', 'up')]
        cache = CacheKVExperts(p, 192, 192)
        kv = KVCache()
        kv.step = 1
        cache.kv = [kv]
        lectures = []
        def lire(projection, expert):
            def charger(i):
                lectures.append((projection, i))
                return (projection, i)
            self.assertEqual(cache.charger(projection, [expert], charger, False), [(projection, expert)])
        # Le plus récent (0) doit quitter le cache avant les experts déjà réutilisés.
        for expert in (1, 2, 1, 2, 0):
            cache.stock.nouveau_routage()
            lire(0, expert)
            lire(1, expert)
        self.assertEqual(lectures, [(0, 1), (1, 1), (0, 2), (1, 2), (0, 0), (1, 0)])
        bloc = mx.zeros((1, 1, 1, 8), mx.float32)
        kv.update_and_fetch(bloc, bloc)
        cache.ajuster()
        self.assertEqual(len(cache.stock.valeurs), 2)
        for expert in (1, 2):
            lire(0, expert)
            lire(1, expert)
        self.assertEqual(len(lectures), 6)
        lire(0, 0)
        self.assertEqual(lectures[-1], (0, 0))
        for _ in range(2):
            kv.update_and_fetch(bloc, bloc)
        cache.ajuster()
        self.assertEqual(len(cache.stock.valeurs), 0)
        lire(0, 1)
        lire(0, 1)
        self.assertEqual(lectures[-2:], [(0, 1), (0, 1)])
        kv.update_and_fetch(bloc, bloc)
        with self.assertRaisesRegex(ValueError, 'cache KV seul'):
            cache.ajuster()
        cache.kv = []
        cache.ajuster()
        self.assertEqual(len(cache.stock.valeurs), 3)

    def test_poids_separes_des_graphes_mlx(self):
        commun = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, num_experts_per_tok=2)
        mistral = mixtral.ModelArgs('mixtral', num_local_experts=4, **commun)
        qwen = qwen3_moe.ModelArgs('qwen3_moe', num_experts=4, decoder_sparse_step=1, mlp_only_layers=[],
                                   moe_intermediate_size=64, rms_norm_eps=1e-6, head_dim=16, rope_theta=10000,
                                   tie_word_embeddings=False, max_position_embeddings=32, norm_topk_prob=True,
                                   **commun)
        olmo = olmoe.ModelArgs('olmoe', num_experts=4, rms_norm_eps=1e-6, **commun)
        deepseek = deepseek_v2.ModelArgs(n_routed_experts=4, n_shared_experts=1, kv_lora_rank=16,
                                        q_lora_rank=None, qk_rope_head_dim=8, qk_nope_head_dim=8,
                                        v_head_dim=16, moe_intermediate_size=64, rope_scaling={'factor': 1.0}, **commun)
        glm = glm4_moe.ModelArgs('glm4_moe', n_routed_experts=4, n_shared_experts=1, n_group=2,
                                 topk_group=1, first_k_dense_replace=0, head_dim=16, moe_intermediate_size=64,
                                 use_qk_norm=False, norm_topk_prob=True, routed_scaling_factor=1.0,
                                 max_position_embeddings=32, rms_norm_eps=1e-6, rope_theta=10000,
                                 rope_scaling=None, partial_rotary_factor=1.0, attention_bias=False,
                                 tie_word_embeddings=False, **commun)
        cas = [(mixtral, mistral, False), (mixtral, mistral, True), (qwen3_moe, qwen, False),
               (olmoe, olmo, False), (olmoe, olmo, True), (deepseek_v2, deepseek, False),
               (deepseek_v2, deepseek, True), (glm4_moe, glm, False), (glm4_moe, glm, True)]
        if lecteur_origines() is not None:
            phi = phimoe.ModelArgs(num_local_experts=4, max_position_embeddings=32,
                                   original_max_position_embeddings=32, rope_scaling={
                                       'short_factor': [1.0] * 8, 'long_factor': [1.0] * 8,
                                       'short_mscale': 1.0, 'long_mscale': 1.0}, **commun)
            cas.extend([(phimoe, phi, False), (phimoe, phi, True)])
        for module, args, quantifie in cas:
            with self.subTest(modele=args.model_type, quantifie=quantifie), tempfile.TemporaryDirectory() as dossier:
                repertoire = Path(dossier)
                config = asdict(args)
                reference = module.Model(args)
                if quantifie:
                    config['quantization'] = {'group_size': 32, 'bits': 4}
                    # Les petits axes d’attention latente du banc restent flottants.
                    if module in (deepseek_v2, glm4_moe):
                        nn.quantize(reference, **config['quantization'],
                                    class_predicate=lambda _, module: isinstance(module, SwitchLinear))
                    else:
                        nn.quantize(reference, **config['quantization'])
                reference.eval()
                (repertoire / 'config.json').write_text(json.dumps(config))
                poids = dict(tree_flatten(reference.parameters()))
                for nom in list(poids):
                    if '.switch_mlp.' not in nom:
                        continue
                    parent, feuille = nom.split('.switch_mlp.')
                    projection, parametre = feuille.split('.')
                    if module in (mixtral, phimoe):
                        projection = {'gate_proj': 'w1', 'down_proj': 'w2', 'up_proj': 'w3'}[projection]
                    tenseur = poids.pop(nom)
                    for i in range(4):
                        poids[f'{parent}.experts.{i}.{projection}.{parametre}'] = tenseur[i]
                noms = sorted(poids)
                for i in range(2):
                    mx.save_safetensors(str(repertoire / f'model-{i}.safetensors'),
                                        {k: poids[k] for k in noms[i::2]})
                modele, _, projections = charger_graphe(repertoire, 32 * 64 * 4)
                self.assertEqual(projections, 3)
                jetons = mx.array([[7, 11, 33]])
                self.assertTrue(mx.allclose(modele(jetons), reference(jetons), atol=1e-5, rtol=1e-5).item())

    @unittest.skipUnless(lecteur_origines(), 'Extension de provenance MLX absente')
    def test_ordre_exact_du_graphe_et_refus_des_transformations(self):
        morceaux = {nom: mx.ones((4, 3)) for nom in ('vert', 'bleu', 'rouge')}
        origines = lecteur_origines()(morceaux)
        ordre = ('rouge', 'vert', 'bleu')
        pile = mx.stack([morceaux[nom] for nom in ordre])
        self.assertEqual(origines.projection(pile), list(ordre))
        self.assertEqual(origines.projection(mx.stack([morceaux['vert']])), ['vert'])
        self.assertEqual(origines.projection(morceaux['vert']), 'vert')
        self.assertIsNone(origines.projection(pile + 1))
        self.assertIsNone(origines.projection(mx.stack(list(morceaux.values()), axis=1)))
        self.assertIsNone(origines.projection(mx.stack([morceaux[n].T for n in ordre])))

    @unittest.skipUnless(lecteur_origines(), 'Extension de provenance MLX absente')
    def test_partitions_imbriquees_ne_lisent_que_les_octets_de_lexpert(self):
        brut = mx.arange(4 * 6 * 8, dtype=mx.float32).reshape(4, 6, 8)
        noms = {'table': brut}
        vue = mx.split(brut, [1, 3], axis=0)[1]
        vue = mx.contiguous(mx.split(vue, [1, 5], axis=1)[1])
        vue = mx.split(vue, [2, 6], axis=2)[1]
        lecteur = lecteur_origines()(noms)
        nom, debuts = lecteur.projection(vue)
        self.assertEqual((nom, debuts), ('table', [1, 1, 2]))
        self.assertIsNone(lecteur.projection(mx.split(brut + 1, 2, axis=1)[0]))
        with tempfile.TemporaryDirectory() as dossier, ExitStack() as fichiers:
            mx.save_safetensors(str(Path(dossier) / 'model.safetensors'), noms)
            sources = ouvrir_fragments(dossier, fichiers)
            plan = PlanPoids(*sources[nom], nom, vue, 2, debuts=debuts)
            with patch.object(os, 'pread', wraps=os.pread) as lire:
                obtenu = plan.lire(1)[0]
            self.assertTrue(mx.array_equal(obtenu, brut[2, 1:5, 2:6]).item())
            fichier, (_, base, _) = sources[nom]
            self.assertEqual([app.args for app in lire.call_args_list],
                             [(fichier.fileno(), 16, base + ((2 * 6 + r) * 8 + 2) * 4) for r in range(1, 5)])

    @unittest.skipUnless(lecteur_origines(), 'Extension de provenance MLX absente')
    def test_poids_fusionnes_gemma4_et_mistral4(self):
        commun = dict(vocab_size=64, hidden_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, intermediate_size=64,
                      moe_intermediate_size=48, max_position_embeddings=32)
        gemma = gemma4_text.ModelArgs(num_kv_shared_layers=0, head_dim=16, global_head_dim=16,
                                     vocab_size_per_layer_input=64, hidden_size_per_layer_input=0,
                                     enable_moe_block=True, num_experts=4, top_k_experts=2, **commun)
        mistral = mistral4.ModelArgs('mistral4', n_shared_experts=1, n_routed_experts=4,
                                     routed_scaling_factor=1, kv_lora_rank=16, q_lora_rank=None,
                                     norm_topk_prob=True, rms_norm_eps=1e-6, topk_group=1,
                                     num_experts_per_tok=2, first_k_dense_replace=0, n_group=1,
                                     qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16,
                                     rope_parameters={'rope_type': 'default', 'llama_4_scaling_beta': 0.0,
                                                      'original_max_position_embeddings': 32}, **commun)
        for module, args in ((gemma4_text, gemma), (mistral4, mistral)):
            with self.subTest(modele=args.model_type), tempfile.TemporaryDirectory() as dossier:
                repertoire = Path(dossier)
                (repertoire / 'config.json').write_text(json.dumps(asdict(args)))
                reference = module.Model(args)
                reference.eval()
                poids = dict(tree_flatten(reference.parameters()))
                if module is gemma4_text:
                    base = 'model.layers.0.experts'
                    feuilles = base + '.switch_glu'
                else:
                    base = 'model.layers.0.mlp.experts'
                    feuilles = 'model.layers.0.mlp.switch_mlp'
                gate = poids.pop(feuilles + '.gate_proj.weight')
                up = poids.pop(feuilles + '.up_proj.weight')
                fusion = mx.concatenate([gate, up], axis=1)
                poids[base + '.down_proj'] = poids.pop(feuilles + '.down_proj.weight')
                mx.save_safetensors(str(repertoire / 'model-1.safetensors'), poids)
                mx.save_safetensors(str(repertoire / 'model-2.safetensors'), {base + '.gate_up_proj': fusion})
                taille = sum(p.nbytes for _, p in tree_flatten(reference.parameters()))
                for plafond, projections in [(None, 3), (taille - 1, 3), (taille, None)]:
                    modele, _, n = charger_graphe(repertoire, gate[0].nbytes, plafond_resident=plafond)
                    self.assertEqual(n, projections)
                    for jetons in (mx.array([[3, 5, 11, 17]]), mx.array([[7]])):
                        self.assertTrue(mx.allclose(modele(jetons), reference(jetons), atol=1e-5, rtol=1e-5).item())
                modele, _, n = charger_graphe(repertoire, taille, plafond_partage=taille)
                self.assertEqual(n, 3)
                jetons = mx.array([[3, 5, 11, 17]])
                kv = make_prompt_cache(modele)
                attendu = reference(jetons, cache=make_prompt_cache(reference))
                self.assertTrue(mx.allclose(modele(jetons, cache=kv), attendu, atol=1e-5, rtol=1e-5).item())
                partage = modele._cache_kv_experts_splash
                self.assertLessEqual(len(partage.stock.valeurs) * partage.octets_expert + sum(c.nbytes for c in kv), taille)
                experts = 4 * partage.octets_expert
                borne = borne_kv_resident(reference, 32)
                self.assertIsNotNone(borne)
                for limite, n_attendu in [(experts + borne - 1, 3), (experts + borne, None)]:
                    candidat, _, n = charger_graphe(repertoire, experts, plafond_partage=limite, contexte=32)
                    self.assertEqual(n, n_attendu)
                    kv = make_prompt_cache(candidat)
                    self.assertTrue(mx.allclose(candidat(jetons, cache=kv), attendu, atol=1e-5, rtol=1e-5).item())

    def test_modele_dbrx_brut_depuis_deux_fragments(self):
        args = dbrx.ModelArgs('dbrx', 64, 32, {'ffn_hidden_size': 48, 'moe_num_experts': 4,
                                                'moe_top_k': 2},
                              {'kv_n_heads': 1, 'clip_qkv': 8, 'rope_theta': 10000}, 1, 2)
        with tempfile.TemporaryDirectory() as dossier:
            repertoire = Path(dossier)
            (repertoire / 'config.json').write_text(json.dumps(asdict(args)))
            reference = dbrx.Model(args)
            reference.eval()
            poids = dict(tree_flatten(reference.parameters()))
            racine = 'transformer.blocks.0.ffn.experts'
            for nom in ('v1', 'w1', 'w2'):
                lignes = [poids.pop(f'{racine}.{i}.{nom}.weight') for i in range(4)]
                poids[f'{racine}.mlp.{nom}'] = mx.concatenate([w.T if nom == 'w2' else w for w in lignes])
            noms = sorted(poids)
            for i in range(2):
                mx.save_safetensors(str(repertoire / f'model-{i}.safetensors'),
                                    {k: poids[k] for k in noms[i::2]})
            modele, _ = load_model(repertoire, lazy=True)
            self.assertEqual(adapter(modele, repertoire, 48 * 32 * 4), 12)
            mx.eval(modele.parameters())
            jetons = mx.array([[4, 17, 8, 41]])
            self.assertTrue(mx.allclose(modele(jetons), reference(jetons), atol=1e-5, rtol=1e-5).item())
            modele._fichiers_splash.close()

    def test_routeur_dbrx_et_experts_individuels(self):
        args = dbrx.ModelArgs('dbrx', 64, 64, {'ffn_hidden_size': 64, 'moe_num_experts': 4,
                                                'moe_top_k': 2}, {}, 1, 1)
        with tempfile.TemporaryDirectory() as dossier:
            mx.random.seed(18)
            for quantifie in (False, True):
                reference = dbrx.SparseMoeBlock(args)
                modele = dbrx.SparseMoeBlock(args)
                if quantifie:
                    for graphe in (reference, modele):
                        nn.quantize(graphe, group_size=32, bits=4)
                poids = dict(tree_flatten(reference.parameters()))
                noms = sorted(poids)
                for i in range(2):
                    mx.save_safetensors(str(Path(dossier) / f'model-{i}.safetensors'),
                                        {k: poids[k] for k in noms[i::2]})
                modele.load_weights(list(poids.items()))
                reference.eval()
                modele.eval()
                taille = sum(v.nbytes for v in reference.experts[0].w1.parameters().values())
                with patch.object(PlanPoids, 'lire', autospec=True, side_effect=PlanPoids.lire) as lecture:
                    self.assertEqual(adapter(modele, dossier, taille), 12)
                    self.assertEqual(lecture.call_count, 0)
                    exemple = mx.ones((1, 64))
                    par_expert = len(reference.experts[0].w1.parameters())
                    for expert, defauts in ((0, 1), (0, 1), (1, 2), (0, 3)):
                        modele.experts[expert].w1(exemple)
                        self.assertEqual(lecture.call_count, defauts * par_expert)
                self.assertEqual(type(modele.router.layer), type(reference.router.layer))
                for x in (mx.eye(64)[:5][None, ...], mx.ones((1, 1, 64))):
                    self.assertTrue(mx.allclose(modele(x), reference(x), atol=1e-5, rtol=1e-5).item())
                modele._fichiers_splash.close()

    def test_sorties_et_evictions(self):
        with tempfile.TemporaryDirectory() as dossier:
            mx.random.seed(42)
            reference = Projections()
            # Les échelles bfloat16 de certains checkpoints doivent conserver leurs bits au chargement.
            reference.affine.scales = reference.affine.scales.astype(mx.bfloat16)
            reference.affine.biases = reference.affine.biases.astype(mx.bfloat16)
            poids = dict(tree_flatten(reference.parameters()))
            mx.save_safetensors(str(Path(dossier) / 'model.safetensors'), poids)
            modele = Projections()
            modele.load_weights(list(poids.items()))
            minimum = sum(p.nbytes // 7 for p in poids.values())
            self.assertEqual(adapter(modele, dossier, minimum * 2), 2)
            indices = mx.array([[[6, 1, 3], [0, 0, 4], [3, 5, 6]]], dtype=mx.uint32)
            x = mx.random.normal((1, 3, 1, 1, 64))
            for nom in ('dense', 'affine'):
                for trie in (False, True):
                    ids = mx.sort(indices.flatten()) if trie else indices
                    entree = mx.random.normal((ids.size, 1, 64)) if trie else x
                    attendu = reference[nom](entree, ids, sorted_indices=trie)
                    valeur = modele[nom](entree, ids, sorted_indices=trie)
                    self.assertEqual(valeur.shape, attendu.shape)
                    self.assertTrue(mx.allclose(valeur, attendu, atol=1e-5, rtol=1e-5).item(), nom)
            # Deux places servent 48 routes répétées dans un seul appel au noyau.
            entree = mx.random.normal((48, 1, 64))
            repetees = mx.array([1, 4] * 24)
            attendu = reference.dense(entree, repetees)
            with patch.object(mx, 'gather_mm', wraps=mx.gather_mm) as noyau:
                valeur = modele.dense(entree, repetees)
                self.assertEqual(noyau.call_count, 1)
            self.assertTrue(mx.allclose(valeur, attendu, atol=1e-5, rtol=1e-5).item())
            # Un poids absent est refusé avant le remplacement des modules.
            incomplet = dict(poids)
            del incomplet['affine.scales']
            mx.save_safetensors(str(Path(dossier) / 'model.safetensors'), incomplet)
            with self.assertRaisesRegex(ValueError, 'affine.scales'):
                adapter(Projections(), dossier, minimum)


if __name__ == '__main__':
    unittest.main()
