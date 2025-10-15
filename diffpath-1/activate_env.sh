#!/bin/bash
# diffpath-1 가상환경 활성화 스크립트

echo "🚀 Activating diffpath-1 virtual environment..."
source /workspace/SITOOD/diffpath-1/venv_diffpath/bin/activate

echo "✅ Environment activated!"
echo ""
echo "📦 Installed packages:"
echo "   - PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "   - NumPy: $(python -c 'import numpy; print(numpy.__version__)')"
echo "   - CUDA: $(python -c 'import torch; print("Available" if torch.cuda.is_available() else "Not available")')"
echo ""
echo "💡 Usage:"
echo "   source activate_env.sh"
echo ""

