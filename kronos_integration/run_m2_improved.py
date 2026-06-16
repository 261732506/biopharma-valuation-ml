import os
import sys

# Change to the correct directory
os.chdir(r'D:\vscodeprojects\zhedalunwen0107\kronos_integration')

# Add Kronos to path
sys.path.insert(0, 'Kronos')

# Import and run
from M2_improved import generate_all_embeddings_v2

if __name__ == '__main__':
    generate_all_embeddings_v2()
