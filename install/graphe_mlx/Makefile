RACINE := ../..
BIBLIOTHEQUE := $(RACINE)/build/libsplash_arc.dylib

$(BIBLIOTHEQUE): slots.cpp $(RACINE)/runtime/model/SlotRecycler.cpp $(RACINE)/runtime/model/SlotRecycler.hpp
	mkdir -p $(RACINE)/build
	$(CXX) -O2 -std=c++20 -dynamiclib -I$(RACINE)/runtime slots.cpp $(RACINE)/runtime/model/SlotRecycler.cpp -o $@.tmp
	mv $@.tmp $@

PYTHON ?= python3
CONFIGURATION := $(RACINE)/build/graphe_mlx
.PHONY: mlx
mlx: $(BIBLIOTHEQUE)
	cmake -S . -B $(CONFIGURATION) -DPython_EXECUTABLE="$$(command -v "$(PYTHON)")" -DCMAKE_BUILD_TYPE=Release
	cmake --build $(CONFIGURATION) --parallel 2
