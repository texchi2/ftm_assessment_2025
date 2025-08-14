"""Memory optimization for M2 8GB"""
import os
import gc

def optimize_for_m2_8gb():
    """Configure memory settings for 8GB M2"""
    os.environ['OMP_NUM_THREADS'] = '4'
    os.environ['OPENBLAS_NUM_THREADS'] = '4'
    gc.set_threshold(700, 10, 10)
    print("✓ Memory optimizations applied for M2 8GB")

if __name__ != "__main__":
    optimize_for_m2_8gb()
