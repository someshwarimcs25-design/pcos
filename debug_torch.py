import sys
import os

print(f"Python version: {sys.version}")
print(f"Python executable: {sys.executable}")
print(f"CWD: {os.getcwd()}")

try:
    import numpy
    print(f"Numpy version: {numpy.__version__}")
except ImportError:
    print("Numpy not found")

try:
    import torch
    print(f"Torch version: {torch.__version__}")
    print(f"Torch path: {torch.__file__}")
    print("Successfully imported torch!")
except Exception as e:
    print(f"Failed to import torch: {e}")
    import traceback
    traceback.print_exc()
