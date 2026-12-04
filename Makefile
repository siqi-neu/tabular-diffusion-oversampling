PY ?= python3

.PHONY: data main grid ablation figures all clean

data:            ## download the three UCI datasets
	bash scripts/download_data.sh

main:            ## 3 datasets x natural ratio x 5-fold CV, 8 arms x 2 classifiers
	$(PY) src/run_experiments.py --stage main

grid:            ## controlled imbalance ratios 1:25 / 1:100
	$(PY) src/run_experiments.py --stage grid

ablation:        ## generator design choices on bank @ 1:50
	$(PY) src/run_experiments.py --stage ablation

figures:         ## rebuild all figures from results/*.csv
	$(PY) src/figures.py

all: main grid ablation figures

clean:
	rm -f results/*.csv results/*.log figures/*.png
