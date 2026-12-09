#!/bin/bash
set -euo pipefail

echo "Setting up WSL environment..."

# Check and install system packages
if ! command -v clang &> /dev/null || ! command -v opt &> /dev/null || ! command -v llc &> /dev/null || ! command -v python3 &> /dev/null; then
    echo "Installing system dependencies..."
    sudo apt-get update
    sudo apt-get install -y clang llvm llvm-dev build-essential cmake ninja-build python3 python3-pip python3-venv time
else
    echo "System dependencies already installed."
fi

# Create virtual environment
if [ ! -d ".venv" ]; then
    echo "Creating Python virtual environment..."
    python3 -m venv .venv
else
    echo "Virtual environment already exists."
fi

# Install Python requirements
echo "Installing Python dependencies..."
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Verification
echo "Verifying installation..."
clang --version
opt --version
llc --version
python3 -c "import numpy; import pandas; import sklearn; import xgboost; print('Python imports successful!')"

echo "Setup completed successfully!"
