"""Compare les sorties routées à MLX pour un lot trié et pour un lot ordinaire."""

import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.switch_layers import SwitchLinear

from install.graphe_mlx.experts import adapter


class Projections(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = SwitchLinear(64, 32, 7, bias=True)
        self.affine = SwitchLinear(64, 32, 7, bias=True).to_quantized(group_size=32)


class TestProjections(unittest.TestCase):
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
            # Un poids absent est refusé avant le remplacement des modules.
            incomplet = dict(poids)
            del incomplet['affine.scales']
            mx.save_safetensors(str(Path(dossier) / 'model.safetensors'), incomplet)
            with self.assertRaisesRegex(ValueError, 'affine.scales'):
                adapter(Projections(), dossier, minimum)


if __name__ == '__main__':
    unittest.main()
