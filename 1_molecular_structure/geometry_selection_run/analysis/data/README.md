# analysis/data

Small derived `.xvg` data read by `../visualization.ipynb`. Safe to commit.
Populate by running the scripts in `../scripts/` (they write straight into these folders).

| Folder | File | Produced by |
|---|---|---|
| `rmsd_of_ensemble/` | `rmsd_rep_1.xvg` | basic-analysis job (`gmx rms`) |
| `energy/` | `energy_rep_1.xvg` | basic-analysis job (`gmx energy`) |
| `temperature/` | `temperature_rep_1.xvg` | basic-analysis job (`gmx energy`) |
| `pressure/` | `pressure_rep_1.xvg` | basic-analysis job (`gmx energy`) |
| `nh_distance/` | `nh_dist.xvg` | `../scripts/nh_distance.sh` (`gmx distance`) |

`nh_distance/` also receives `min_NH_distance.{gro,pdb}` from
`../scripts/get_minimum_nh_distance_geometry.sh`.
