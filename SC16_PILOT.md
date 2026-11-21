# SC16_v5 preflight

24 unit tests and synthetic optimizer/EMA/U8 checks passed. Both fresh dataset
smokes and cold reloads passed (100 coarse Adam updates,12 compressed fine updates).
Evidence: `/home/robot/colongraph/experiments/sc16_v5_preflight`.

The mean and median gate variants both yield gamma=0 for both scenes at coarse100.
Full pilot results are separate from smoke checks. See the run directory for status.
