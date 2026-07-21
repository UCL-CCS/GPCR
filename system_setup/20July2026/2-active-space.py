# get C matrix for both P and R structures
# select C matrix from reference structure (either P or R)
# get overlap with the basis for the OTHER system
# perform SVD and make orbitals of the other system match that of the reference system

### NOTE: could be interesting to try both ways around and see if spaces are the same (i.e. what orbs are interesting)
### OTHERWISE: could be good idea to take average of the two (in choice of orbitals)

# DOUBLE build:
# build active space (should be the SAME for both systems!)
# build wf-in-dft integrals too 
