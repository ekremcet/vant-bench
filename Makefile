# vant-bench: common tasks for running the benchmark from scratch.
#
#   make install            install dependencies from uv.lock into .venv/
#   make smoke              end-to-end CPU synthetic pipeline check (seconds)
#   make quickstart         run all quickstart scenarios from scratch
#   make scenarios          run all scenarios (exit code 3 if optional libopus/traces missing)
#   make download           download trace archive and benchmark workloads from Hugging Face
#   make test               run Python unit and integration tests
#   make rust-test          run Rust live transport harness unit tests
#   make sync-docs          copy AGENTS.md -> docs/agents.md and llms.txt -> docs/llms.txt
#   make docs               build the MkDocs documentation site (site/)
#   make testbed-config     validate the 3-container Docker Compose Linux tc/netem testbed
#   make docker-eval        build the CPU evaluation container (libopus 1.6.1 + vant-bench)
#   make docker-smoke       run `vant-bench smoke` inside the eval container
#   make docker-quickstart  run quickstart scenarios + codec-opus-loss inside the eval container
#   make docker-harness     build the privileged Linux netns live transport harness container

DOCKER ?= docker
export PYTHONDONTWRITEBYTECODE = 1

.PHONY: install smoke quickstart scenarios download test rust-test sync-docs docs testbed-config docker-eval docker-smoke docker-quickstart docker-harness

install:
	uv sync --extra dev

smoke:
	uv run vant-bench smoke

quickstart:
	uv run vant-bench scenario run --tag quickstart

scenarios:
	uv run vant-bench scenario run --all

download:
	uv run vant-bench download --what all --out data

test:
	uv run pytest -q tests

rust-test:
	cd harness/voicebench && cargo test --locked

sync-docs:
	cp AGENTS.md docs/agents.md
	cp llms.txt docs/llms.txt

docs:
	uv run mkdocs build --strict

testbed-config:
	$(DOCKER) compose -f testbed/docker-compose.yml config >/dev/null

docker-eval:
	$(DOCKER) build -f docker/Dockerfile.eval -t vant-bench:eval .

docker-smoke: docker-eval
	$(DOCKER) run --rm vant-bench:eval vant-bench smoke

docker-quickstart: docker-eval
	$(DOCKER) run --rm vant-bench:eval vant-bench scenario run --tag quickstart codec-opus-loss

docker-harness:
	$(DOCKER) build -f docker/Dockerfile.harness -t vant-bench:harness .
