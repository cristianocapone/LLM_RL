.PHONY: help setup install train eval clean test

help:
	@echo "H1 Locomotion Training - Available Commands"
	@echo ""
	@echo "Setup:"
	@echo "  make setup        Install dependencies and create directories"
	@echo "  make install      Install required packages"
	@echo ""
	@echo "Training:"
	@echo "  make train        Start training the H1 robot"
	@echo "  make train-debug  Train with verbose output"
	@echo ""
	@echo "Evaluation:"
	@echo "  make eval         Evaluate latest trained model"
	@echo "  make eval-pretrained  Evaluate pre-trained model"
	@echo ""
	@echo "Maintenance:"
	@echo "  make clean        Remove generated files (keeps models)"
	@echo "  make clean-all    Remove all generated files including models"
	@echo "  make test         Test if environment is properly configured"
	@echo ""

setup:
	@echo "Setting up H1 training environment..."
	mkdir -p models plots
	$(MAKE) install
	@echo "Setup complete! Run 'make train' to start training."

install:
	@echo "Installing dependencies..."
	pip install -r requirements.txt

train:
	@echo "Starting H1 locomotion training..."
	cd src && python train.py

train-debug:
	@echo "Starting training with debug output..."
	cd src && python train.py -v

eval:
	@echo "Evaluating latest model..."
	@models=$$(ls -t models/sac_agent_*_h1.pth 2>/dev/null | head -1); \
	if [ -z "$$models" ]; then \
		echo "No models found. Run 'make train' first."; \
	else \
		python src/evaluate.py --model "$$models" --episodes 10; \
	fi

eval-pretrained:
	@echo "Evaluating pre-trained model..."
	python src/evaluate.py --model models/sac_agent_23999_h1.pth --episodes 10 --deterministic

clean:
	@echo "Cleaning generated files..."
	rm -f plots/*.png
	rm -f *.npy
	rm -f training_config.json
	@echo "Clean complete!"

clean-all:
	@echo "Removing all generated files..."
	rm -rf plots/*.png
	rm -rf models/*.pth
	rm -f *.npy
	rm -f training_config.json
	@echo "Clean complete!"

test:
	@echo "Testing H1 training environment..."
	@python3 -c "import torch; print('✓ PyTorch:', torch.__version__); print('✓ GPU:', torch.cuda.is_available())"
	@python3 -c "import mujoco; print('✓ MuJoCo: installed')"
	@python3 -c "import numpy; print('✓ NumPy:', numpy.__version__)"
	@echo "✓ All dependencies OK!"
	@echo ""
	@test -f robot_models/unitree_h1/scene.xml && echo "✓ Robot model: found" || echo "✗ Robot model: NOT found"
	@test -d models && echo "✓ Models directory: exists" || echo "✗ Models directory: NOT found"
	@echo ""
	@echo "Environment is ready! Run 'make train' to start."
