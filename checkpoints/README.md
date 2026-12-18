# Paper 1 checkpoints

XCDN and the Shared control each have one trained model per outer fold (0 to 3).
The reference run is XCDN_fold0.pth. Both variants retain the RPM adversary.
The loader checks each file against final_models.csv before CPU inference.
See the repository README for installation and reproduction instructions.
