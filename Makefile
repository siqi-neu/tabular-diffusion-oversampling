PY ?= python3
TYPST ?= typst

.PHONY: data main grid ablation repair analysis figures report all clean

data:            ## download the three UCI datasets
	bash scripts/download_data.sh

main:            ## 3 datasets x natural ratio x 5-fold CV, 8 arms x 2 classifiers (~47 min)
	$(PY) src/run_experiments.py --stage main

grid:            ## controlled imbalance ratios 1:25 / 1:100 (~25 min)
	$(PY) src/run_experiments.py --stage grid

ablation:        ## generator design choices on bank @ 1:50 (~15 min)
	$(PY) src/run_experiments.py --stage ablation

repair:          ## raw vs argmax-projected SMOTE on every setting of main/grid (~5 min)
	$(PY) src/run_experiments.py --stage repair

analysis:        ## summary tables, paired Wilcoxon tests, all figures
	$(PY) src/analyze.py

figures: analysis ## alias for `analysis`

report: analysis ## compile the Typst report (needs typst >= 0.11)
	cd report && $(TYPST) compile --root .. report.typ

all: main grid ablation repair analysis report

clean:
	rm -f results/*.csv results/*.log figures/*.png
