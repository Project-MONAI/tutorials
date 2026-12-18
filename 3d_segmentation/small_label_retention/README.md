# Check small-label retention after random 3D crops

Open [the notebook](check_small_label_retention.ipynb) in a CPU-capable Jupyter environment and run the cells in order. The first code cell installs missing dependencies. The notebook generates its own MRI-like volume and labels, so no dataset or model weights are required.

It reports how often a small foreground class disappears across 100 draws per crop size, then loads the checked MedAugmentX policy into a MONAI dictionary pipeline. MedAugmentX is an optional dependency for this tutorial only.
