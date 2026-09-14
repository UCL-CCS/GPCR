"""Dice (SHCI) selected-CI solver backend.

Implements :class:`solver.SCISolver` on top of Sandeep Sharma's Dice
(semistochastic heat-bath CI). Dice is used here purely as an exact
diagonaliser over a *fixed, externally supplied* set of determinants: the
heat-bath variational selection is switched OFF (a single sweep with a huge
``epsilon1`` selects nothing) and the perturbative correction is disabled
(``nPTiter 0``), so a call performs exactly one Davidson diagonalisation of the
Hamiltonian projected onto the supplied configuration subspace and returns its
ground-state energy and CI vector. This is exactly what the guided-QSCI driver
needs: the quantum sampling proposes the determinants, Dice solves the subspace.

Dice is an OPTIONAL, external dependency (GPLv3, built separately -- see
``scripts/install_dice.sh``). Nothing here is imported at package load; the
backend only touches Dice/PySCF when actually constructed or run, and raises an
informative error if Dice cannot be found.

Determinant convention
----------------------
Determinants are boolean occupation vectors of length ``2 * norb`` in Dice's
interleaved spin-orbital ordering: bit ``2p`` is the alpha spin-orbital of
spatial orbital ``p`` and bit ``2p + 1`` is its beta spin-orbital. The same
convention is used by :meth:`DiceSolver.hartree_fock_configuration` and must be
used by the Pauli Hamiltonian driving the sampling.
"""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import tempfile
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

# Dice prints the variational roots after "Variational calculation result" and the
# total (E_var + E_PT) energy as "PTEnergy: ...". When PT is enabled, Dice also
# overwrites shci.e with that total, so the variational energy must come from the log.
_VAR_ENERGY_RE = re.compile(
    r"Variational calculation result\s+Root\s+Energy\s+Time\(s\)\s+"
    r"0\s+([+-]?\d+\.\d+)",
    re.MULTILINE,
)
_PT_ENERGY_RE = re.compile(r"PTEnergy:\s+([+-]?\d+\.\d+)")

from qscilib.circuit import row_keys, unique_boolean_rows
from qscilib.solver import SCISolver, Wavefunction

__all__ = ["DiceSolver", "DiceNotFoundError", "find_dice_executable", "dice_available"]

_INSTALL_HINT = (
    "Dice could not be located. Build it (optional dependency) with:\n"
    "    ./scripts/install_dice.sh\n"
    "or point at an existing build via the DICE_EXE environment variable (or the "
    "shci_SHCIEXE setting in ~/.pyscf_conf.py). See README for details."
)

# epsilon1 large enough that the heat-bath criterion |H_ij * c_j| > epsilon1 is
# never met => Dice adds no determinants and only diagonalises the supplied set.
_NO_SELECTION_EPSILON = 1e9


class DiceNotFoundError(RuntimeError):
    """Raised when the Dice executable cannot be located."""


def find_dice_executable(required: bool = True) -> str | None:
    """Locate the Dice executable.

    Resolution order: ``$DICE_EXE`` -> ``shci_SHCIEXE`` in PySCF's config
    (``~/.pyscf_conf.py``, written by ``install_dice.sh``) -> ``Dice`` on ``$PATH``.
    Returns the path, or ``None`` if not found and ``required`` is ``False``;
    raises :class:`DiceNotFoundError` if not found and ``required`` is ``True``.
    """
    candidates: list[str] = []
    env_exe = os.environ.get("DICE_EXE")
    if env_exe:
        candidates.append(env_exe)
    try:
        from pyscf import __config__

        conf_exe = getattr(__config__, "shci_SHCIEXE", None)
        if conf_exe:
            candidates.append(conf_exe)
    except Exception:
        pass
    path_exe = shutil.which("Dice")
    if path_exe:
        candidates.append(path_exe)

    for exe in candidates:
        if exe and os.path.isfile(exe) and os.access(exe, os.X_OK):
            return exe
    if required:
        raise DiceNotFoundError(_INSTALL_HINT)
    return None


def dice_available() -> bool:
    """Return ``True`` if a usable Dice executable can be located."""
    return find_dice_executable(required=False) is not None


class DiceSolver(SCISolver):
    """Fixed-subspace selected-CI solver backed by Dice (single Davidson).

    Parameters
    ----------
    fcidump:
        Path to an FCIDUMP file with the (active-space) integrals. Use
        :meth:`from_integrals` / :meth:`from_pyscf` to generate one.
    norb, nelec:
        Number of spatial orbitals and ``(n_alpha, n_beta)`` electrons.
    dice_exe:
        Path to the Dice binary (default: auto-located, see
        :func:`find_dice_executable`).
    mpi_prefix:
        Optional launcher, e.g. ``"mpirun -np 4"``. Defaults to
        ``shci_MPIPREFIX`` from PySCF config if set, else runs Dice directly
        (OpenMPI singleton mode).
    workdir:
        Scratch directory for Dice I/O (default: a fresh temp dir, removed on
        :meth:`close`).
    davidson_tol, dE, maxiter:
        Davidson / macro-iteration convergence controls passed to Dice.
    """

    def __init__(
        self,
        fcidump: str,
        norb: int,
        nelec: tuple[int, int],
        *,
        dice_exe: str | None = None,
        mpi_prefix: str | None = None,
        workdir: str | None = None,
        davidson_tol: float = 1e-8,
        dE: float = 1e-10,
        maxiter: int = 20,
    ):
        self.fcidump = os.path.abspath(fcidump)
        if not os.path.isfile(self.fcidump):
            raise FileNotFoundError(f"FCIDUMP not found: {self.fcidump}")
        self.norb = int(norb)
        self.nelec = (int(nelec[0]), int(nelec[1]))
        self.n_spinorb = 2 * self.norb

        self.dice_exe = dice_exe or find_dice_executable(required=True)
        if mpi_prefix is None:
            try:
                from pyscf import __config__

                mpi_prefix = getattr(__config__, "shci_MPIPREFIX", None)
            except Exception:
                mpi_prefix = None
        self.mpi_prefix = mpi_prefix

        self._own_workdir = workdir is None
        self.workdir = os.path.abspath(
            workdir or tempfile.mkdtemp(prefix="qscilib_dice_")
        )
        os.makedirs(self.workdir, exist_ok=True)

        self.davidson_tol = float(davidson_tol)
        self.dE = float(dE)
        self.maxiter = int(maxiter)

        self._state_matrix: NDArray[np.bool_] | None = None
        self._coeff_vec: NDArray | None = None
        self._energy: float = float("nan")
        self._pt_energy: float = float("nan")

    # ------------------------------------------------------------------ #
    # constructors
    # ------------------------------------------------------------------ #
    @classmethod
    def from_integrals(
        cls,
        h1: NDArray,
        eri: NDArray,
        norb: int,
        nelec: tuple[int, int],
        ecore: float = 0.0,
        *,
        orbsym: Sequence[int] | None = None,
        workdir: str | None = None,
        **kwargs,
    ) -> DiceSolver:
        """Build from active-space integrals by writing an FCIDUMP.

        ``h1`` is the ``(norb, norb)`` one-electron matrix and ``eri`` the
        two-electron integrals ``(pq|rs)`` in PySCF chemist ordering (full,
        4-fold or 8-fold packed). ``ecore`` is the constant (nuclear + frozen-core)
        energy.
        """
        from pyscf import ao2mo, tools

        workdir = os.path.abspath(workdir or tempfile.mkdtemp(prefix="qscilib_dice_"))
        os.makedirs(workdir, exist_ok=True)
        fcidump = os.path.join(workdir, "FCIDUMP")
        h2 = ao2mo.restore(8, np.asarray(eri), norb)
        ms = int(nelec[0]) - int(nelec[1])
        tools.fcidump.from_integrals(
            fcidump,
            np.asarray(h1),
            h2,
            int(norb),
            (int(nelec[0]), int(nelec[1])),
            nuc=float(ecore),
            ms=ms,
            orbsym=orbsym,
        )
        return cls(fcidump, norb, nelec, workdir=workdir, **kwargs)

    @classmethod
    def from_pyscf(cls, mf, ncas: int, nelecas, **kwargs) -> DiceSolver:
        """Build from a converged PySCF mean-field object and an active space.

        Uses ``mcscf.CASCI`` to extract the active-space integrals (no CASCI
        solve is run). ``nelecas`` may be an int or ``(n_alpha, n_beta)``.
        """
        from pyscf import mcscf

        mc = mcscf.CASCI(mf, ncas, nelecas)
        h1, ecore = mc.get_h1eff()
        eri = mc.get_h2eff()
        if np.isscalar(nelecas):
            na = (int(nelecas) + mf.mol.spin) // 2
            nb = int(nelecas) - na
        else:
            na, nb = int(nelecas[0]), int(nelecas[1])
        return cls.from_integrals(h1, eri, ncas, (na, nb), ecore, **kwargs)

    # ------------------------------------------------------------------ #
    # SCISolver interface
    # ------------------------------------------------------------------ #
    def reset(self, configurations: NDArray[np.bool_]) -> None:
        configs = self._sanitise(configurations)
        if configs.shape[0] == 0:
            raise ValueError(
                "no valid configurations (correct electron count) supplied"
            )
        self._run(configs)

    def expand(self, configurations: NDArray[np.bool_]) -> None:
        new = self._sanitise(configurations)
        if self._state_matrix is None:
            merged = new
        else:
            merged = (
                np.vstack([self._state_matrix, new])
                if new.shape[0]
                else self._state_matrix
            )
        keep, _ = unique_boolean_rows(merged)
        self._run(merged[keep])

    def truncate(self, threshold: float) -> None:
        keep = abs(self._coeff_vec) > threshold
        if not np.any(keep):
            raise ValueError(
                "no determinants with coefficient magnitudes greater than `threshold`"
            )
        self._state_matrix = self._state_matrix[keep]
        self._coeff_vec = self._coeff_vec[keep]
        self._run(self._state_matrix)

    def propose(
        self,
        configurations: NDArray[np.bool_],
        *,
        epsilon1: float,
        maxiter: int = 1,
        max_write: int = 1_000_000,
        return_new_only: bool = True,
    ) -> NDArray[np.bool_]:
        """Run heat-bath selection from ``configurations`` and return the proposed determinants.

        Unlike :meth:`reset`/:meth:`expand` (which suppress selection and only
        diagonalise a fixed space), this enables Dice's native heat-bath: starting
        from ``configurations``, it diagonalises, then appends every connected
        determinant satisfying ``|H_kl * c_k| > epsilon1``, for ``maxiter`` macro
        iterations. This is intended for a solver built on *population-reweighted*
        integrals (see :func:`expansion.propose_configurations`), so the energy and
        CI vector produced here are meaningless and are deliberately discarded --
        **only the proposed determinant set is returned**. Diagonalise it with an
        unmodified solver.

        Parameters
        ----------
        epsilon1:
            Heat-bath selection tolerance for this run (on the *modified* integrals).
        maxiter:
            Number of heat-bath macro iterations (1 == a single expansion round).
        return_new_only:
            If ``True`` (default) return only determinants not already in
            ``configurations``; otherwise return the full proposed space.
        """
        seed = self._sanitise(configurations)
        if seed.shape[0] == 0:
            raise ValueError(
                "no valid reference configurations (correct electron count) supplied"
            )
        self._run(
            seed,
            epsilon1=float(epsilon1),
            maxiter=int(maxiter),
            max_write=int(max_write),
        )
        # Invalidate the (meaningless) diagonalisation from a selecting/modified run.
        self._energy = float("nan")
        self._pt_energy = float("nan")
        proposed = self._state_matrix
        if proposed is None:
            return np.empty((0, self.n_spinorb), dtype=bool)
        if not return_new_only:
            return proposed
        seed_keys = set(row_keys(seed, self.n_spinorb).tolist())
        prop_keys = row_keys(proposed, self.n_spinorb)
        mask = np.fromiter(
            (int(k) not in seed_keys for k in prop_keys),
            dtype=bool,
            count=prop_keys.shape[0],
        )
        return proposed[mask]

    def heatbath(
        self,
        epsilon1: float,
        *,
        initial: NDArray[np.bool_] | None = None,
        maxiter: int | None = None,
        epsilon2: float | None = None,
        deterministic: bool = True,
        nPTiter: int = 200,
        sampleN: int = 200,
        targetError: float = 1e-4,
        epsilon2Large: float | None = None,
        max_write: int = 10_000_000,
    ) -> None:
        """Run a standard Dice heat-bath (HCI) calculation to convergence.

        Unlike :meth:`reset`/:meth:`expand` (fixed space) and :meth:`propose`
        (throwaway selection, energy discarded), this performs a *bona fide* HCI run
        on this solver's own (true) integrals: starting from ``initial`` (default the
        Hartree-Fock determinant), Dice iteratively selects every connected
        determinant with ``|H_kl * c_k| > epsilon1`` and re-diagonalises until the
        variational space converges, then updates :attr:`energy` / the wavefunction /
        :attr:`n_configs` to the HCI result.

        Pass ``epsilon2`` to also run the Epstein–Nesbet PT2 correction on the
        converged variational space. :attr:`energy` remains the variational energy;
        :attr:`pt_energy` is ``E_var + E_PT`` and :attr:`pt_correction` is ``E_PT``.
        Deterministic PT (``deterministic=True``, the default) is exact for a given
        ``epsilon2``; set ``deterministic=False`` for semistochastic PT (SHCI).
        """
        if initial is None:
            seed = self.hartree_fock_configuration()[None, :]
        else:
            seed = np.atleast_2d(np.asarray(initial, dtype=bool))
        seed = self._sanitise(seed)
        if seed.shape[0] == 0:
            raise ValueError(
                "no valid initial configuration (correct electron count) supplied"
            )
        self._run(
            seed,
            epsilon1=float(epsilon1),
            maxiter=self.maxiter if maxiter is None else int(maxiter),
            max_write=max_write,
            epsilon2=None if epsilon2 is None else float(epsilon2),
            deterministic=bool(deterministic),
            nPTiter=int(nPTiter),
            sampleN=int(sampleN),
            targetError=float(targetError),
            epsilon2Large=None if epsilon2Large is None else float(epsilon2Large),
        )

    def heatbath_pt_scan(
        self,
        epsilon1s: Sequence[float],
        *,
        epsilon2: float = 1e-7,
        initial: NDArray[np.bool_] | None = None,
        reuse_space: bool = True,
        **heatbath_kwargs,
    ) -> dict[str, list]:
        """HCI + PT2 at each ``epsilon1``, returning arrays for PT2 extrapolation.

        Sweeps from largest to smallest ``epsilon1`` (loosest to tightest variational
        threshold). When ``reuse_space`` is True each run is seeded with the previous
        variational space so tighter thresholds expand rather than restart from HF.

        Returns a dict of lists: ``epsilon1``, ``n_configs``, ``energy`` (variational),
        ``pt_energy`` (``E_var + E_PT``), ``pt_correction`` (``E_PT``).
        """
        eps_sorted = sorted((float(x) for x in epsilon1s), reverse=True)
        seed = initial
        out: dict[str, list] = {
            "epsilon1": [],
            "n_configs": [],
            "energy": [],
            "pt_energy": [],
            "pt_correction": [],
        }
        for eps1 in eps_sorted:
            self.heatbath(
                eps1, initial=seed, epsilon2=float(epsilon2), **heatbath_kwargs
            )
            out["epsilon1"].append(eps1)
            out["n_configs"].append(self.n_configs)
            out["energy"].append(float(self.energy))
            out["pt_energy"].append(float(self.pt_energy))
            out["pt_correction"].append(float(self.pt_correction))
            if reuse_space:
                seed = self._state_matrix
        return out

    def heatbath_trajectory(
        self,
        epsilon1: float,
        *,
        initial: NDArray[np.bool_] | None = None,
        max_rounds: int = 100,
    ) -> tuple[list[int], list[float]]:
        """HCI at fixed ``epsilon1``, recording ``(n_configs, energy)`` each round.

        Fair compactness comparison against a population-biased QSCI expansion that
        uses the *same* ``epsilon1``: rather than sweeping tolerances, both methods
        expand iteratively under one screening threshold. Each round runs a single
        Dice heat-bath sweep (``maxiter=1``), then re-diagonalises the enlarged
        space as a fixed subspace so the recorded energy is variational on the true
        integrals. Stops when a round adds no new determinants.

        Returns
        -------
        (sizes, energies):
            Lists including the initial (Hartree-Fock) point.
        """
        if initial is None:
            seed = self.hartree_fock_configuration()[None, :]
        else:
            seed = np.atleast_2d(np.asarray(initial, dtype=bool))
        self.reset(seed)
        sizes: list[int] = [self.n_configs]
        energies: list[float] = [float(self.energy)]

        for _ in range(int(max_rounds)):
            current = np.asarray(self._state_matrix, dtype=bool)
            new = self.propose(
                current, epsilon1=float(epsilon1), maxiter=1, return_new_only=True
            )
            if new.shape[0] == 0:
                break
            # propose left `_state_matrix` as the full selected space; re-diagonalise
            # fixed-space so the energy is variational on the true integrals.
            self._run(self._state_matrix)
            sizes.append(self.n_configs)
            energies.append(float(self.energy))
        return sizes, energies

    def wavefunction(self) -> Wavefunction:
        if self._state_matrix is None:
            raise RuntimeError("no wavefunction yet; call reset()/expand() first")
        return Wavefunction(self._state_matrix, self._coeff_vec)

    @property
    def n_configs(self) -> int:
        return 0 if self._state_matrix is None else int(self._state_matrix.shape[0])

    @property
    def energy(self) -> float:
        """Variational (subspace) ground-state energy."""
        return self._energy

    @property
    def pt_energy(self) -> float:
        """Total energy ``E_var + E_PT``, or NaN if PT was not requested."""
        return self._pt_energy

    @property
    def pt_correction(self) -> float:
        """Epstein–Nesbet PT2 correction ``E_PT = E_{var+PT} - E_var``, or NaN."""
        if np.isnan(self._pt_energy) or np.isnan(self._energy):
            return float("nan")
        return float(self._pt_energy - self._energy)

    def hartree_fock_configuration(self) -> NDArray[np.bool_]:
        hf = np.zeros(self.n_spinorb, dtype=bool)
        hf[[2 * p for p in range(self.nelec[0])]] = True  # alpha
        hf[[2 * p + 1 for p in range(self.nelec[1])]] = True  # beta
        return hf

    def filter_configurations(
        self, configurations: NDArray[np.bool_]
    ) -> NDArray[np.bool_]:
        """Keep only determinants in the target ``(n_alpha, n_beta)`` sector."""
        bits = np.atleast_2d(np.asarray(configurations, dtype=bool))
        if bits.shape[1] != self.n_spinorb:
            raise ValueError(
                f"configurations have {bits.shape[1]} spin-orbitals, expected {self.n_spinorb}"
            )
        na = bits[:, 0::2].sum(axis=1)
        nb = bits[:, 1::2].sum(axis=1)
        return bits[(na == self.nelec[0]) & (nb == self.nelec[1])]

    def close(self) -> None:
        """Remove the scratch directory (only if this solver created it)."""
        if self._own_workdir and os.path.isdir(self.workdir):
            shutil.rmtree(self.workdir, ignore_errors=True)

    def __del__(self):  # best-effort cleanup
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    def _sanitise(self, configurations: NDArray[np.bool_]) -> NDArray[np.bool_]:
        bits = self.filter_configurations(configurations)
        if bits.shape[0] == 0:
            return bits
        keep, _ = unique_boolean_rows(bits)
        return bits[keep]

    def _config_to_occ(self, row: NDArray[np.bool_]) -> list[int]:
        """Boolean occupation vector -> sorted list of occupied spin-orbital indices."""
        return sorted(int(i) for i in np.nonzero(row)[0])

    def _write_input(
        self,
        state_matrix: NDArray[np.bool_],
        *,
        epsilon1: float = _NO_SELECTION_EPSILON,
        maxiter: int | None = None,
        max_write: int | None = None,
        epsilon2: float | None = None,
        deterministic: bool = True,
        nPTiter: int = 0,
        sampleN: int = 200,
        targetError: float = 1e-4,
        epsilon2Large: float | None = None,
    ) -> str:
        """Write a Dice input file.

        With the default ``epsilon1`` (huge) the heat-bath criterion is never met,
        so the variational space stays exactly ``state_matrix`` (one Davidson) --
        the fixed-space diagonalisation used by :meth:`reset`/:meth:`expand`. A
        *finite* ``epsilon1`` instead enables heat-bath selection, i.e. Dice
        proposes connected determinants (see :meth:`propose`).

        ``epsilon2 is None`` keeps PT off (``nPTiter 0`` and a huge ``epsilon2``).
        A finite ``epsilon2`` enables Epstein–Nesbet PT2 after the variational
        step: deterministic if ``deterministic`` else semistochastic.
        """
        nocc = self.nelec[0] + self.nelec[1]
        maxiter = self.maxiter if maxiter is None else int(maxiter)
        # dets.bin is capped at `writebestdeterminants`; for a fixed-space run the
        # count is exact, for a selecting run we ask for far more than expected.
        max_write = (state_matrix.shape[0] + 1) if max_write is None else int(max_write)
        input_path = os.path.join(self.workdir, "input.dat")
        with open(input_path, "w") as f:
            f.write("#system\n")
            f.write(f"nocc {nocc}\n")
            for row in state_matrix:
                f.write(" ".join(str(i) for i in self._config_to_occ(row)) + "\n")
            f.write("end\n")
            f.write(f"orbitals {self.fcidump}\n")
            f.write("nroots 1\n")
            f.write("\n#variational\n")
            f.write(f"schedule\n0 {float(epsilon1):g}\nend\n")
            f.write(f"davidsonTol {self.davidson_tol:g}\n")
            f.write(f"dE {self.dE:g}\n")
            f.write(f"maxiter {maxiter}\n")
            f.write("\n#pt\n")
            if epsilon2 is None:
                # Perturbative correction disabled.
                f.write("nPTiter 0\ndeterministic\n")
                f.write(f"epsilon2 {_NO_SELECTION_EPSILON:g}\n")
            elif deterministic:
                f.write("deterministic\n")
                f.write(f"epsilon2 {float(epsilon2):g}\n")
            else:
                f.write(f"nPTiter {int(nPTiter)}\n")
                f.write(f"epsilon2 {float(epsilon2):g}\n")
                f.write(f"sampleN {int(sampleN)}\n")
                f.write(f"targetError {float(targetError):g}\n")
                if epsilon2Large is not None:
                    f.write(f"epsilon2Large {float(epsilon2Large):g}\n")
            # Misc: write every determinant + CI coefficient to dets.bin.
            f.write("\n#misc\nio\n")
            f.write(f"prefix {self.workdir}\n")
            f.write(f"writebestdeterminants {max_write}\n")
            f.write("\n")
        return input_path

    def _run(self, state_matrix: NDArray[np.bool_], **input_kwargs) -> None:
        do_pt = input_kwargs.get("epsilon2") is not None
        input_path = self._write_input(state_matrix, **input_kwargs)
        for stale in ("shci.e", "dets.bin"):
            p = os.path.join(self.workdir, stale)
            if os.path.exists(p):
                os.remove(p)

        cmd = (self.mpi_prefix.split() if self.mpi_prefix else []) + [
            self.dice_exe,
            input_path,
        ]
        out_path = os.path.join(self.workdir, "output.dat")
        with open(out_path, "w") as out:
            proc = subprocess.run(
                cmd, cwd=self.workdir, stdout=out, stderr=subprocess.STDOUT
            )
        if proc.returncode != 0:
            tail = ""
            try:
                with open(out_path) as fh:
                    tail = "".join(fh.readlines()[-25:])
            except OSError:
                pass
            raise RuntimeError(
                f"Dice exited with code {proc.returncode}. Last output:\n{tail}"
            )

        e_var_log, e_pt_log = self._parse_output_energies(out_path)
        if do_pt:
            # Dice overwrites shci.e with E_var + E_PT; keep energy variational.
            if e_var_log is None:
                raise RuntimeError(
                    "could not parse variational energy from Dice output "
                    f"({out_path})"
                )
            self._energy = e_var_log
            if e_pt_log is None:
                raise RuntimeError(
                    "PT was requested but no PTEnergy line was found in Dice output "
                    f"({out_path})"
                )
            self._pt_energy = e_pt_log
        else:
            self._energy = self._read_energy()
            self._pt_energy = float("nan")
        self._state_matrix, self._coeff_vec = self._read_dets_bin()

    def _parse_output_energies(self, path: str) -> tuple[float | None, float | None]:
        """Return ``(E_var, E_var+PT)`` parsed from Dice stdout, or None if missing."""
        with open(path) as fh:
            text = fh.read()
        var_m = _VAR_ENERGY_RE.search(text)
        e_var = float(var_m.group(1)) if var_m else None
        pt_matches = _PT_ENERGY_RE.findall(text)
        e_pt = float(pt_matches[-1]) if pt_matches else None
        return e_var, e_pt

    def _read_energy(self) -> float:
        path = os.path.join(self.workdir, "shci.e")
        with open(path, "rb") as fh:
            return struct.unpack("d", fh.read(8))[0]

    def _read_dets_bin(self) -> tuple[NDArray[np.bool_], NDArray[np.floating]]:
        """Parse Dice's dets.bin: [int num, int nspatorb, {double coeff, char[nspatorb]}]."""
        path = os.path.join(self.workdir, "dets.bin")
        with open(path, "rb") as fh:
            num = struct.unpack("i", fh.read(4))[0]
            nspat = struct.unpack("i", fh.read(4))[0]
            coeffs = np.zeros(num)
            states = np.zeros((num, 2 * nspat), dtype=bool)
            for i in range(num):
                coeffs[i] = struct.unpack("d", fh.read(8))[0]
                occ = fh.read(nspat).decode()
                for p, ch in enumerate(occ):
                    if ch in ("a", "2"):
                        states[i, 2 * p] = True
                    if ch in ("b", "2"):
                        states[i, 2 * p + 1] = True
        return states, coeffs
