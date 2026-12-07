import os

# Tests run on CPU tensors. Triton reads this flag when the kernels are decorated (at
# import), so it must be set before c2.algorithms.kernels is imported.
os.environ.setdefault("TRITON_INTERPRET", "1")
