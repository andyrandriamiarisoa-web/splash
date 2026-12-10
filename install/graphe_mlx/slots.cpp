#include "model/SlotRecycler.hpp"
#include <limits>
#include <unordered_set>

namespace {
struct Cache {
  splash::model::SlotRecycler slots;
  uint64_t lecture = 0;
  bool parRoutage = false;
  std::unordered_set<uint64_t> expertsDuPas;
};
}

extern "C" void *splash_arc_creer(uint32_t taille) noexcept {
  if (!taille || taille > INT32_MAX) return nullptr;
  try { return new Cache{splash::model::SlotRecycler(taille)}; }
  catch (...) { return nullptr; }
}

extern "C" void splash_arc_liberer(void *cache) noexcept { delete static_cast<Cache *>(cache); }

extern "C" void splash_arc_debut_routage(void *cache) noexcept {
  auto &c = *static_cast<Cache *>(cache);
  c.parRoutage = true;
  c.expertsDuPas.clear();
}

// Pour chaque emplacement conservé, indiquer son ancienne position à MLX.
// La compaction native choisit les victimes ARC avant de déplacer les survivants.
extern "C" int splash_arc_redimensionner(void *cache, uint32_t taille, int32_t *origines) noexcept {
  if (!cache || taille > INT32_MAX || (taille && !origines)) return -1;
  auto &slots = static_cast<Cache *>(cache)->slots;
  try {
    for (uint32_t i = 0; i < taille; ++i) origines[i] = i < slots.size() ? static_cast<int32_t>(i) : -1;
    if (taille < slots.size()) {
      slots.compact(taille, [&](uint32_t i) { if (i < taille) origines[i] = -1; },
                    [&](uint32_t de, uint32_t vers) { origines[vers] = static_cast<int32_t>(de); });
    } else {
      slots.resize(taille);
    }
    return 0;
  } catch (...) { return -1; }
}

// Les clés du lot sont distinctes. Un emplacement négatif encode un poids à lire.
extern "C" int splash_arc_planifier(void *cache, const uint64_t *cles, size_t n, bool balayage, int32_t *sortie) noexcept {
  if (!cache || !cles || !sortie) return -1;
  auto &c = *static_cast<Cache *>(cache);
  if (n > c.slots.size() || c.lecture == UINT64_MAX) return -1;
  try {
    ++c.lecture;
    for (size_t i = 0; i < n; ++i) {
      auto s = c.slots.find(cles[i]);
      // Les trois projections consomment une décision du routeur. Protéger
      // leurs entrées durant le lot sans convertir ces lectures en trois votes.
      const bool dejaChoisi = c.parRoutage && !c.expertsDuPas.insert(cles[i]).second;
      if (s) c.slots.touch(*s, c.lecture, balayage || dejaChoisi);
      sortie[i] = s ? static_cast<int32_t>(*s) : -1;
    }
    for (size_t i = 0; i < n; ++i)
      if (sortie[i] == -1) sortie[i] = ~static_cast<int32_t>(c.slots.claim(cles[i], c.lecture, balayage));
    return 0;
  } catch (...) { return -1; }
}
