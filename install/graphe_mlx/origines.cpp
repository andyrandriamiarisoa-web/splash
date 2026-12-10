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
#include <nanobind/stl/vector.h>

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

    nb::object projection(const mx::array &valeur) const {
        const auto &poids = sans_copie(valeur);
        if (const auto *nom = source(poids)) {
            return nb::str(nom->c_str());
        }
        if (!poids.has_primitive() || poids.ndim() == 0) {
            return nb::none();
        }
        if (std::string_view(poids.primitive().name()) == "Split") {
            return partition(poids);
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

    static const mx::array &sans_copie(const mx::array &valeur) {
        const mx::array *courant = &valeur;
        while (courant->has_primitive() && std::string_view(courant->primitive().name()) == "Contiguous" &&
               courant->inputs().size() == 1) {
            courant = &courant->inputs().front();
        }
        return *courant;
    }

    // Une partition conserve l’ordre et la forme des autres axes. La position
    // de la sortie et les tailles de ses sœurs donnent son origine dans l’entrée.
    static bool situer(const mx::array &sortie, const mx::array &entree, std::vector<int64_t> &debuts) {
        if (sortie.ndim() != entree.ndim() || sortie.dtype() != entree.dtype()) {
            return false;
        }
        const auto dim = std::mismatch(sortie.shape().begin(), sortie.shape().end(), entree.shape().begin()).first;
        if (dim == sortie.shape().end()) {
            return true;
        }
        const size_t axe = dim - sortie.shape().begin();
        int64_t total = 0;
        const auto soeurs = sortie.outputs();
        for (size_t i = 0; i < soeurs.size(); ++i) {
            const auto &forme = soeurs[i].shape();
            if (forme.size() != entree.ndim()) {
                return false;
            }
            for (size_t j = 0; j < forme.size(); ++j) {
                if (j != axe && forme[j] != entree.shape(j)) {
                    return false;
                }
            }
            if (static_cast<int>(i) == sortie.sibling_position()) {
                debuts[axe] += total;
            }
            total += forme[axe];
        }
        return total == entree.shape(axe);
    }

    nb::object partition(const mx::array &sortie) const {
        std::vector<int64_t> debuts(sortie.ndim(), 0);
        const mx::array *courant = &sortie;
        while (courant->has_primitive() && std::string_view(courant->primitive().name()) == "Split" &&
               courant->inputs().size() == 1) {
            const auto &entree = sans_copie(courant->inputs().front());
            if (!situer(*courant, entree, debuts)) {
                return nb::none();
            }
            courant = &entree;
        }
        if (const auto *nom = source(*courant)) {
            return nb::make_tuple(*nom, debuts);
        }
        return nb::none();
    }

    const std::string *source_ligne(const mx::array &valeur) const {
        const auto &ligne = sans_copie(valeur);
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
