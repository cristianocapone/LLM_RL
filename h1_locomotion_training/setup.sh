#!/bin/bash

# H1 Locomotion Training - Setup Script
# This script prepares your environment for H1 robot training

echo "================================"
echo "H1 Locomotion Training Setup"
echo "================================"
echo ""

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python version: $python_version"

# Create virtual environment
echo ""
echo "Creating Python virtual environment..."
python3 -m venv h1_env
source h1_env/bin/activate

echo "✓ Virtual environment created and activated"

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install PyTorch
echo ""
echo "Installing PyTorch..."
echo "Select your setup:"
echo "1) CPU only"
echo "2) CUDA 11.8 (NVIDIA GPU)"
echo "3) CUDA 12.1 (NVIDIA GPU)"
echo "4) Metal (Apple Silicon)"
read -p "Enter choice (1-4): " choice

case $choice in
    1)
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
        ;;
    2)
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
        ;;
    3)
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
        ;;
    4)
        pip install torch torchvision torchaudio
        ;;
    *)
        echo "Invalid choice. Installing CPU version..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
        ;;
esac

echo "✓ PyTorch installed"

# Install requirements
echo ""
echo "Installing dependencies from requirements.txt..."
pip install -r requirements.txt

echo "✓ Dependencies installed"

# Create directories
echo ""
echo "Creating output directories..."
mkdir -p models
mkdir -p plots

echo "✓ Directories created"

# Verify installation
echo ""
echo "Verifying installation..."
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'GPU Available: {torch.cuda.is_available()}')"
python3 -c "import mujoco; print(f'MuJoCo: OK')"
python3 -c "import numpy; print(f'NumPy: OK')"

echo ""
echo "================================"
echo "✓ Setup complete!"
echo "================================"
echo ""
echo "To activate the environment later, run:"
echo "  source h1_env/bin/activate"
echo ""
echo "To start training, run:"
echo "  cd src"
echo "  python train.py"
echo ""
echo "For more information, see README.md"
