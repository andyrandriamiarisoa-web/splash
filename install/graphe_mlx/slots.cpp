#include "model/SlotRecycler.hpp"
#include <limits>

namespace {
struct Cache {
  splash::model::SlotRecycler slots;
  uint64_t lecture = 0;
};
}

extern "C" void *splash_arc_creer(uint32_t taille) noexcept {
  if (!taille || taille > INT32_MAX) return nullptr;
  try { return new Cache{splash::model::SlotRecycler(taille)}; }
  catch (...) { return nullptr; }
}

extern "C" void splash_arc_liberer(void *cache) noexcept { delete static_cast<Cache *>(cache); }

// Les clés du lot sont distinctes. Un emplacement négatif encode un poids à lire.
extern "C" int splash_arc_planifier(void *cache, const uint64_t *cles, size_t n, bool balayage, int32_t *sortie) noexcept {
  if (!cache || !cles || !sortie) return -1;
  auto &c = *static_cast<Cache *>(cache);
  if (n > c.slots.size() || c.lecture == UINT64_MAX) return -1;
  try {
    ++c.lecture;
    for (size_t i = 0; i < n; ++i) {
      auto s = c.slots.find(cles[i]);
      if (s) c.slots.touch(*s, c.lecture, balayage);
      sortie[i] = s ? static_cast<int32_t>(*s) : -1;
    }
    for (size_t i = 0; i < n; ++i)
      if (sortie[i] == -1) sortie[i] = ~static_cast<int32_t>(c.slots.claim(cles[i], c.lecture, balayage));
    return 0;
  } catch (...) { return -1; }
}
