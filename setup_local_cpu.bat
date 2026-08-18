@echo off
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-local.txt
echo.
echo Installation complete. Start with: jupyter lab
