#!/usr/bin/env bash
#
# run.sh — one-command launcher for SiliconSage.
#
# Steps (in order):
#   1. Print a banner
#   2. Verify clang++ is available (needed for the C++ vector search)
#   3. Compile the C++ shared library (skip if it already exists)
#   4. Ensure Python dependencies are installed
#   5. Download datasheets (setup/download_data.py)
#   6. Build the RAG index (rag/indexer.py)
#   7. Launch the app (main.py)
#
# Usage:  bash run.sh   (or ./run.sh after chmod +x run.sh)

set -e  # exit on first error

# ---- colors ---------------------------------------------------------------
BLUE="\033[1;34m"; GREEN="\033[1;32m"; RED="\033[1;31m"; YELLOW="\033[1;33m"
NC="\033[0m"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

section() { echo -e "\n${BLUE}==== $1 ====${NC}"; }

# ---- banner ---------------------------------------------------------------
echo -e "${GREEN}"
echo "  ____  _ _ _                 ____                    "
echo " / ___|(_) (_) ___ ___  _ __ / ___|  __ _  __ _  ___  "
echo " \\___ \\| | | |/ __/ _ \\| '_ \\\\___ \\ / _\` |/ _\` |/ _ \\ "
echo "  ___) | | | | (_| (_) | | | |___) | (_| | (_| |  __/ "
echo " |____/|_|_|_|\\___\\___/|_| |_|____/ \\__,_|\\__, |\\___| "
echo "                                          |___/       "
echo -e "  Intelligent Embedded Datasheet Assistant${NC}"

# Pick a python interpreter.
PYTHON="python3"; command -v python3 >/dev/null 2>&1 || PYTHON="python"

# ---- 1. check clang++ -----------------------------------------------------
section "1/6 Checking build tools"
if ! command -v clang++ >/dev/null 2>&1; then
  echo -e "${RED}clang++ not found.${NC}"
  echo "Install Xcode Command Line Tools with:  xcode-select --install"
  exit 1
fi
echo -e "${GREEN}clang++ found:$(clang++ --version | head -n1)${NC}"

# ---- 2. compile C++ -------------------------------------------------------
section "2/6 Compiling C++ vector search"
if [ -f "vector_search.dylib" ]; then
  echo -e "${YELLOW}vector_search.dylib already exists — skipping compile.${NC}"
else
  (cd cpp && make)
fi

# ---- 3. virtual environment ----------------------------------------------
# We create an isolated venv (.venv) so SiliconSage's dependencies never
# conflict with your system/global Python packages. Created once, reused after.
section "3/7 Setting up virtual environment (.venv)"
if [ ! -d ".venv" ]; then
  echo -e "${YELLOW}Creating .venv (first run)...${NC}"
  $PYTHON -m venv .venv
else
  echo -e "${GREEN}.venv already exists — reusing it.${NC}"
fi
# Activate the venv and pin PYTHON to the venv interpreter for all later steps.
# shellcheck disable=SC1091
source .venv/bin/activate
PYTHON="python"
echo -e "${GREEN}Using interpreter: $(which python)${NC}"

# ---- 4. python deps -------------------------------------------------------
section "4/7 Checking Python dependencies"
if ! $PYTHON -c "import fastapi, sentence_transformers, fitz, rich, httpx" \
      >/dev/null 2>&1; then
  echo -e "${YELLOW}Installing Python packages into .venv (first run)...${NC}"
  $PYTHON -m pip install --upgrade pip
  $PYTHON -m pip install -r requirements.txt
else
  echo -e "${GREEN}Core Python packages present.${NC}"
fi

# ---- 5. download data -----------------------------------------------------
section "5/7 Downloading datasheets"
$PYTHON setup/download_data.py || echo -e "${YELLOW}Some downloads failed — continuing.${NC}"

# ---- 6. build index -------------------------------------------------------
section "6/7 Building RAG index"
$PYTHON rag/indexer.py

# ---- 7. launch ------------------------------------------------------------
section "7/7 Launching SiliconSage"
$PYTHON main.py
