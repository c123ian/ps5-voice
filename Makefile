# Requires `make` — available in Git Bash by default.
# If not found: winget install GnuWin32.Make
PYTHON := .venv/Scripts/python

run:
	$(PYTHON) assistant.py

test:
	$(PYTHON) llmtest.py

install:
	python -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt

.PHONY: run test install
