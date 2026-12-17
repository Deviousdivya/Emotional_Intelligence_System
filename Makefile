.PHONY: run test check eval bench

run:    ## start the local server on http://127.0.0.1:8001
	python app.py

test:   ## run the unit and HTTP tests
	python -m unittest discover -s tests -t . -v

check:  ## health-check the training data
	python data_quality.py

eval:   ## cross-validated accuracy, calibration and confusion matrix
	python evaluate.py --temperature --matrix

bench:  ## training time and analyze() latency
	python bench.py
