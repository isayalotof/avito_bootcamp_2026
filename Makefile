CXXFLAGS = -std=c++17 -O3 -march=native -fopenmp
PYTHON ?= python
export OMP_NUM_THREADS ?= 7
export OPENBLAS_NUM_THREADS = 1

.PHONY: all prepare extra check

all: work/features prepare
	$(PYTHON) output.py

prepare: work/partition work/profile
	$(PYTHON) prepare.py
	work/partition
	work/profile

extra: work/features prepare
	$(PYTHON) output.py --extra

check:
	$(PYTHON) prepare.py
	$(PYTHON) output.py --check --extra

work/features: src/features.cpp $(wildcard src/*.h src/*.inc) | work
	$(CXX) $(CXXFLAGS) -mprefer-vector-width=512 $< -o $@

work/%: src/%.cpp src/common.h | work
	$(CXX) $(CXXFLAGS) $< -o $@

work:
	mkdir -p work
