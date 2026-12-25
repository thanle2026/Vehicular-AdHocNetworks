# Falsified reports against client selection in vehicular FL
paper/  LaTeX sources (pdflatex main, twice)
code/   capsim.py simulator; experiments.py runs (python3 experiments.py all); scale.py; check_theory.py checks every formal statement;
        analyze.py regenerates all tables, figures and numbers from runs/; build_traces.py converts SUMO FCD output to traces/
runs/   one JSON log per run (3545). traces/ processed traffic traces
Not included: Fashion-MNIST (put the four .gz files in data/) and the SUMO scenarios (Bologna: DLR-TS/sumo-scenarios; LuST: lcodeca/LuSTScenario).
Needs Python 3, numpy, scipy, torch, matplotlib. The Oort selector is a port of SymbioticLab/Oort.
