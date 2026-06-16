import os
import sys

# Change to the correct directory
os.chdir(r'D:\vscodeprojects\zhedalunwen0107\kronos_integration')

# Add Kronos to path
sys.path.insert(0, 'Kronos')

# Import and run
from Q2_generate_quarterly_embeddings import generate_quarterly_embeddings

if __name__ == '__main__':
    generate_quarterly_embeddings()
