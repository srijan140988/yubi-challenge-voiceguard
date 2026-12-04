IMAGE := voiceguard:1.0
.PHONY: run build test local local-test sample clean

run: build            ## one command: build image + full pipeline (train, generate, audit, evaluate, benchmark)
	docker run --rm -v $(CURDIR)/out:/app/out $(IMAGE)

build:
	docker build -q -t $(IMAGE) .

test: build           ## invariant + unit suite inside the container
	docker run --rm --entrypoint python $(IMAGE) -m pytest -q -p no:cacheprovider

local:                ## same pipeline without Docker (Python >= 3.11)
	PYTHONPATH=src python -m voiceguard pipeline --calls 3000 --workers 4 --out out

local-test:
	PYTHONPATH=src python -m pytest -q -p no:cacheprovider

sample:               ## regenerate the committed sample dataset
	PYTHONPATH=src python -m voiceguard generate --calls 200 --seed 42 --bank holdout --adversarial --out data/sample

clean:
	rm -rf out
