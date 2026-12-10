// Retrouver les tenseurs du fichier qui forment une projection, avant mx.eval.
#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <unordered_map>
#include <vector>

#include <mlx/array.h>
#include <mlx/primitives.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

namespace nb = nanobind;
namespace mx = mlx::core;

class Origines {
public:
    explicit Origines(nb::dict tenseurs) {
        for (auto [nom, valeur] : tenseurs) {
            auto tableau = nb::cast<mx::array>(valeur);
            // Garder le nœud en vie empêche la réutilisation de son identifiant
            // par un résultat temporaire de la normalisation.
            sources.emplace(tableau.id(), nb::cast<std::string>(nom));
            entrees.push_back(std::move(tableau));
        }
    }

    nb::object projection(const mx::array &poids) const {
        if (const auto *nom = source(poids)) {
            return nb::str(nom->c_str());
        }
        if (!poids.has_primitive() || poids.ndim() == 0) {
            return nb::none();
        }
        if (const auto *nom = source_ligne(poids)) {
            nb::list unique;
            unique.append(nb::str(nom->c_str()));
            return unique;
        }
        // Chaque entrée a une première dimension de 1. L’axe concaténé est
        // donc l’axe des experts si sa taille finale est leur nombre.
        if (std::string_view(poids.primitive().name()) != "Concatenate" ||
                poids.inputs().size() != static_cast<size_t>(poids.shape(0))) {
            return nb::none();
        }
        nb::list noms;
        for (const auto &ligne : poids.inputs()) {
            const auto *nom = source_ligne(ligne);
            if (!nom) {
                return nb::none();
            }
            noms.append(nb::str(nom->c_str()));
        }
        return noms;
    }

private:
    const std::string *source(const mx::array &valeur) const {
        auto it = sources.find(valeur.id());
        return it == sources.end() ? nullptr : &it->second;
    }

    const std::string *source_ligne(const mx::array &ligne) const {
        if (ligne.inputs().size() != 1 || !ligne.has_primitive()) {
            return nullptr;
        }
        const auto &entree = ligne.inputs().front();
        const std::string_view op = ligne.primitive().name();
        if (op != "ExpandDims" && op != "Reshape") {
            return nullptr;
        }
        if (ligne.ndim() != entree.ndim() + 1 || ligne.shape(0) != 1 || ligne.dtype() != entree.dtype()) {
            return nullptr;
        }
        if (!std::equal(entree.shape().begin(), entree.shape().end(), ligne.shape().begin() + 1)) {
            return nullptr;
        }
        return source(entree);
    }

    std::unordered_map<std::uintptr_t, std::string> sources;
    std::vector<mx::array> entrees;
};

NB_MODULE(_splash_origines, m) {
    nb::class_<Origines>(m, "Origines")
        .def(nb::init<nb::dict>())
        .def("projection", &Origines::projection);
}
