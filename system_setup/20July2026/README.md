Given optimized R and P structures build Hamiltonians.

Please setup a conda env (tested with python==3.13) then run:

```
python3 -m pip install -r requirements.txt
```


1. Perform global calculation and output MO basis
2. Compare solutions and make MOs as between structures as close as possible for active space (otherwise can be issues when comparing energies)
3. Obtain active space integrals for WF-in-DFT calc.
