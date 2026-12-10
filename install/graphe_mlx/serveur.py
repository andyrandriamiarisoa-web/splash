"""Serveur de texte local MLX avec le cache d’experts de Splash."""

import argparse
import json
import sys
from threading import Event
from pathlib import Path
from http.server import ThreadingHTTPServer

import mlx.core as mx
from mlx_lm.utils import load_tokenizer
from mlx_lm import server

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from install.graphe_mlx.chargement import charger_graphe


class ModeleLocal(server.ModelProvider):
    def __init__(self, args):
        super().__init__(args)
        self._model_map[args.alias] = args.model
        self.pret = Event()
        self.erreur = None

    def load_default(self):
        # Le graphe et ses flux Metal sont créés par le fil qui fera chaque génération.
        try:
            super().load_default()
        except Exception as erreur:
            self.erreur = erreur
            raise
        finally:
            self.pret.set()

    def _load(self, model_path, adapter_path=None, draft_model_path=None):
        if model_path != self.cli_args.model or adapter_path or draft_model_path or self.is_distributed:
            raise ValueError('Seul le modèle local configuré est disponible')
        modele, config, n = charger_graphe(model_path, self.cli_args.cache_experts,
                                           plafond_resident=self.cli_args.plafond_poids_residents,
                                           plafond_partage=self.cli_args.cache_kv_et_experts,
                                           contexte=self.cli_args.contexte)
        tokenizer = load_tokenizer(model_path, eos_token_ids=config.get('eos_token_id'))
        mx.eval(modele.parameters())
        self.model, self.tokenizer = modele, tokenizer
        self.model_key = (model_path, None, None)
        self.is_batchable = False
        print('Splash MLX : poids résidents' if n is None else f'Splash ARC actif sur {n} projections routées',
              flush=True)


class Generation(server.ResponseGenerator):
    def _tokenize(self, tokenizer, request, args):
        resultat = super()._tokenize(tokenizer, request, args)
        if args.max_tokens < 1 or len(resultat[0]) + args.max_tokens > self.cli_args.contexte:
            raise ValueError('La demande dépasse le contexte réservé')
        return resultat


class API(server.APIHandler):
    def handle_models_request(self):
        modele = self.response_generator.cli_args.alias
        self._set_completion_headers(200)
        self.end_headers()
        self.wfile.write(json.dumps({'object': 'list', 'data': [{'id': modele, 'object': 'model'}]}).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=lambda s: str(Path(s).resolve(strict=True)))
    parser.add_argument('--alias', required=True)
    parser.add_argument('--port', required=True, type=int)
    parser.add_argument('--contexte', required=True, type=int)
    parser.add_argument('--cache-experts', required=True, type=int)
    parser.add_argument('--cache-kv-et-experts', type=int,
                        help='Plafond partagé entre le cache KV actif et les poids d’experts conservés, en octets')
    parser.add_argument('--plafond-poids-residents', type=int,
                        help='Garder le graphe MLX en mémoire si ses poids tiennent dans ce budget en octets')
    parser.add_argument('--memoire', required=True, type=int)
    args = parser.parse_args()
    if not 0 < args.cache_experts < args.memoire or args.contexte < 1:
        parser.error('Budget mémoire ou contexte invalide')
    if args.plafond_poids_residents is not None and not 0 < args.plafond_poids_residents < args.memoire:
        parser.error('Budget des poids résidents invalide')
    if args.cache_kv_et_experts is not None and not 0 < args.cache_kv_et_experts <= args.memoire:
        parser.error('Budget partagé KV et experts invalide')
    args.adapter_path = args.draft_model = args.chat_template = args.kv_bits = None
    args.trust_remote_code = args.pipeline = args.use_default_chat_template = False
    args.allowed_origins = []
    args.chat_template_args = {}
    args.temp, args.top_p, args.top_k, args.min_p = 0.0, 1.0, 0, 0.0
    args.num_draft_tokens = 0
    args.prefill_step_size = min(128, args.contexte)
    args.decode_concurrency = args.prompt_concurrency = 1
    args.prompt_cache_bytes = 0
    args.kv_group_size, args.quantized_kv_start = 64, 0
    args.max_tokens = min(512, args.contexte)
    mx.set_memory_limit(args.memoire)
    mx.set_cache_limit(0)
    fournisseur = ModeleLocal(args)
    generation = Generation(fournisseur, server.LRUPromptCache(0))
    fournisseur.pret.wait()
    if fournisseur.erreur is not None:
        generation.stop_and_join()
        raise fournisseur.erreur
    server._run_http_server('127.0.0.1', args.port, generation, ThreadingHTTPServer, API)


if __name__ == '__main__':
    main()
