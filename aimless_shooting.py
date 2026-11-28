#!/usr/bin/env python3
"""
aimless_shooting.py

Three-point aimless shooting (Peters & Trout, J. Chem. Phys. 125,
054108, 2006) for transition-path sampling of wetting-dewetting
transitions in nanopore water systems, driving LAMMPS as the MD engine.

Algorithm:
  1. From the current reactive path, pick a reference frame and its
     +/- DELTA_T neighbours; select one of the three at random as the
     shooting point.
  2. Assign fresh Maxwell-Boltzmann velocities and launch forward and
     backward (momentum-reversed) trajectories of T_HALF steps each.
  3. A trial path is accepted if the two branches terminate in
     different basins (A = hydrated, B = dewetted, defined by
     thresholds on the normalized pore water density); accepted paths
     seed subsequent moves.
  4. Collective variables at each shooting point and branch endpoints
     are recorded for likelihood-maximization reaction-coordinate
     analysis.

Basin definitions (match the manuscript): rho_pore >= N_A -> state A
(hydrated/open); rho_pore <= N_B -> state B (dewetted/closed), where
rho_pore is the pore water density normalized by the bulk density.

Required input files:
  - seed reactive trajectory (LAMMPS dump with id type x y z [vx vy vz])
  - system.data      LAMMPS data file (topology)
  - settings.in      force field, fixes, thermo; must NOT contain
                     `run` or `velocity` commands
  - order_param.in   region/compute definitions for the order parameter

Usage:
  python aimless_shooting.py --dump seed.dump --n-shoot 100 \
      --mpi-cmd mpirun --mpi-nproc 31 --lmp lmp_mpi

Supports checkpoint/restart via --resume.
"""

import argparse
import os
import pickle
import random
import subprocess
import sys
import time
from datetime import datetime

import numpy as np


# ----------------------------------------------------------------------
# Configuration (defaults; most can be overridden on the command line)
# ----------------------------------------------------------------------

class Config:
    # Files
    SEED_DUMP = "seed.dump"          # seed reactive path
    SYSTEM_DATA = "system.data"      # topology (atoms, bonds, angles)
    SETTINGS_IN = "settings.in"      # force field + fixes; no run/velocity
    ORDER_PARAM_IN = "order_param.in"
    CHECKPOINT_FILE = "shooting_checkpoint.pkl"
    LOG_FILE = "shooting.log"
    HISTORY_FILE = "shooting_history.npz"
    ATOM_STYLE = "full"
    UNITS = "real"
    BOUNDARY = "p p p"

    # Parallel execution
    MPI_CMD = "mpirun"               # or e.g. "srun --mpi=pmix_v3"
    MPI_NPROC = 31
    LMP_EXE = "lmp_mpi"

    # Basin thresholds on normalized pore density
    N_A = 0.65                       # rho >= N_A -> hydrated (A)
    N_B = 0.25                       # rho <= N_B -> dewetted (B)

    # Dynamics
    TIMESTEP = 1.0                   # fs
    TEMPERATURE = 300.0              # K
    T_HALF = 200000                  # half-trajectory length (steps)
    DELTA_T = 10000                  # three-point frame offset (steps)
    PATH_DT = 100                    # dump interval within a path (steps)

    # Algorithm
    N_SHOOTING = 100
    SAVE_EVERY = 10

    # Pore region (must match order_param.in)
    PORE_ZLO = -4.0                  # z lower bound (A)
    PORE_ZHI = 4.0                   # z upper bound (A)
    PORE_RADIUS_EFF = 3.7            # effective radius for volume (A)
    WATER_TYPE = 3                   # atom type of water oxygen

    # Bulk water density (SPC/E, 300 K, 1 bar)
    BULK_DENSITY_MOL_L = 53.67
    MOL_L_TO_ATOM_ANG3 = 6.02214076e-4  # 1 mol/L in atoms/A^3


cfg = Config()


# ----------------------------------------------------------------------
# LAMMPS dump parsing / writing
# ----------------------------------------------------------------------

def parse_dump_frame(lines, start_idx):
    """Parse one frame starting at start_idx; return (frame, next_idx)."""
    i = start_idx
    if i >= len(lines) or not lines[i].strip().startswith("ITEM: TIMESTEP"):
        return None, i
    frame = {"timestep": int(lines[i + 1].strip())}
    i += 2
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("ITEM: TIMESTEP"):
            break
        elif line.startswith("ITEM: NUMBER OF ATOMS"):
            frame["natoms"] = int(lines[i + 1].strip())
            i += 2
        elif line.startswith("ITEM: BOX BOUNDS"):
            parts = [lines[i + j].strip().split() for j in range(1, 4)]
            frame["box"] = [[float(p[0]), float(p[1])] for p in parts]
            i += 4
        elif line.startswith("ITEM: ATOMS"):
            cols = line.replace("ITEM: ATOMS ", "").split()
            natoms = frame["natoms"]
            data = [[] for _ in cols]
            for _ in range(natoms):
                i += 1
                vals = lines[i].strip().split()
                for j, v in enumerate(vals):
                    data[j].append(float(v) if "." in v or "e" in v else int(v))
            i += 1
            cmap = {c: idx for idx, c in enumerate(cols)}
            frame["id"] = [int(x) for x in data[cmap["id"]]]
            frame["type"] = [int(x) for x in data[cmap["type"]]]
            frame["x"] = [data[cmap["x"]], data[cmap["y"]], data[cmap["z"]]]
            if "vx" in cmap:
                frame["v"] = [data[cmap["vx"]], data[cmap["vy"]],
                              data[cmap["vz"]]]
            return frame, i
        else:
            i += 1
    return None, i


def read_all_frames(dumpfile):
    with open(dumpfile) as f:
        lines = f.readlines()
    frames, i = [], 0
    while i < len(lines):
        fr, i = parse_dump_frame(lines, i)
        if fr:
            frames.append(fr)
    return frames


def write_dump_frame(frame, filename, timestep=0):
    natoms = frame["natoms"]
    has_v = "v" in frame
    with open(filename, "w") as f:
        f.write(f"ITEM: TIMESTEP\n{timestep}\n")
        f.write(f"ITEM: NUMBER OF ATOMS\n{natoms}\n")
        f.write("ITEM: BOX BOUNDS pp pp pp\n")
        for b in frame.get("box", [[0, 1], [0, 1], [0, 1]]):
            f.write(f"{b[0]:.6f} {b[1]:.6f}\n")
        header = "ITEM: ATOMS id type x y z"
        if has_v:
            header += " vx vy vz"
        f.write(header + "\n")
        for i in range(natoms):
            line = (f"{frame['id'][i]} {frame['type'][i]} "
                    f"{frame['x'][0][i]:.6f} {frame['x'][1][i]:.6f} "
                    f"{frame['x'][2][i]:.6f}")
            if has_v:
                line += (f" {frame['v'][0][i]:.6f} {frame['v'][1][i]:.6f} "
                         f"{frame['v'][2][i]:.6f}")
            f.write(line + "\n")


def copy_frame(frame):
    new = {"timestep": frame["timestep"], "natoms": frame["natoms"],
           "box": [list(b) for b in frame["box"]],
           "id": list(frame["id"]), "type": list(frame["type"]),
           "x": [list(frame["x"][0]), list(frame["x"][1]),
                 list(frame["x"][2])]}
    if frame.get("v") is not None:
        new["v"] = [list(frame["v"][0]), list(frame["v"][1]),
                    list(frame["v"][2])]
    return new


# ----------------------------------------------------------------------
# Collective variables
# ----------------------------------------------------------------------

def count_water_in_pore(x, types):
    """Count atoms of type WATER_TYPE inside the pore z-slab."""
    zc = np.asarray(x[2])
    tp = np.asarray(types)
    mask = (zc >= cfg.PORE_ZLO) & (zc <= cfg.PORE_ZHI) & (tp == cfg.WATER_TYPE)
    return int(np.sum(mask))


def compute_collective_vars(frame):
    """Return candidate collective variables for one configuration.

    rho_pore is the pore number density normalized by the bulk density
    and matches the LAMMPS-side order parameter used for fix halt.
    """
    n_wat = count_water_in_pore(frame["x"], frame["type"])
    v_eff = np.pi * cfg.PORE_RADIUS_EFF ** 2 * (cfg.PORE_ZHI - cfg.PORE_ZLO)
    rho_bulk = cfg.BULK_DENSITY_MOL_L * cfg.MOL_L_TO_ATOM_ANG3
    rho_ratio = (n_wat / v_eff) / rho_bulk if v_eff > 0 else 0.0
    return {"n_water": n_wat,
            "rho_pore": rho_ratio,
            "n_water_sq": n_wat ** 2,
            "rho_pore_sq": rho_ratio ** 2}


# ----------------------------------------------------------------------
# LAMMPS interface
# ----------------------------------------------------------------------

def run_lammps_shoot(frame, forward=True, work_dir=".", tag="shoot",
                     max_steps=None, temperature=None):
    """Propagate one branch from `frame` with fresh MB velocities.

    For the backward branch the freshly drawn velocities are reversed,
    so forward/backward branches share the same speed distribution but
    opposite momenta.

    Returns (status, final_frame, log_text, traj_frames) where status is
    'A', 'B' or 'I' (intermediate/no basin reached).
    """
    if max_steps is None:
        max_steps = cfg.T_HALF
    if temperature is None:
        temperature = cfg.TEMPERATURE

    tmp_dump = os.path.join(work_dir, f"tmp_init_{tag}.dump")
    tmp_input = os.path.join(work_dir, f"tmp_{tag}.in")
    tmp_final = os.path.join(work_dir, f"tmp_final_{tag}.dump")
    tmp_traj = os.path.join(work_dir, f"tmp_traj_{tag}.lammpstrj")

    write_dump_frame(frame, tmp_dump, timestep=0)

    with open(tmp_input, "w") as f:
        f.write(f"units {cfg.UNITS}\n")
        f.write(f"boundary {cfg.BOUNDARY}\n")
        f.write(f"timestep {cfg.TIMESTEP}\n")
        f.write(f"atom_style {cfg.ATOM_STYLE}\n")
        f.write(f"read_data {cfg.SYSTEM_DATA}\n")
        # positions from the shooting point; velocities re-drawn below
        f.write(f"read_dump {tmp_dump} 0 x y z box yes replace yes\n")
        f.write(f"include {cfg.SETTINGS_IN}\n")
        seed = random.randint(1, 999999)
        f.write(f"velocity water create {temperature} {seed} dist gaussian\n")
        f.write("run 0\n")
        f.write(f"velocity water scale {temperature}\n")
        if not forward:  # reverse momenta for the backward branch
            f.write("variable negvx atom -vx\n")
            f.write("variable negvy atom -vy\n")
            f.write("variable negvz atom -vz\n")
            f.write("velocity water set v_negvx v_negvy v_negvz\n")
        f.write(f"include {cfg.ORDER_PARAM_IN}\n")
        f.write(f"dump traj all custom {cfg.PATH_DT} {tmp_traj} "
                f"id type x y z vx vy vz\n")
        f.write(f"run {max_steps}\n")
        f.write(f"write_dump all custom {tmp_final} id type x y z vx vy vz\n")

    if "srun" in cfg.MPI_CMD:
        cmd = cfg.MPI_CMD.split() + ["-n", str(cfg.MPI_NPROC),
                                     cfg.LMP_EXE, "-i", tmp_input]
    else:
        cmd = cfg.MPI_CMD.split() + ["-np", str(cfg.MPI_NPROC),
                                     cfg.LMP_EXE, "-i", tmp_input]
    log_text = ""
    try:
        res = subprocess.run(cmd, cwd=work_dir, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=7200,
                             universal_newlines=True)
        log_text = res.stdout
    except subprocess.TimeoutExpired as e:
        print(f"  WARNING: LAMMPS timed out ({tag}): {e}")
    except OSError as e:
        print(f"  WARNING: failed to launch LAMMPS ({tag}): {e}")

    final_frame = None
    if os.path.exists(tmp_final) and os.path.getsize(tmp_final) > 0:
        frames = read_all_frames(tmp_final)
        if frames:
            final_frame = frames[-1]

    traj_frames = read_all_frames(tmp_traj) if os.path.exists(tmp_traj) else []

    status = "I"
    if final_frame is not None:
        rho = compute_collective_vars(final_frame)["rho_pore"]
        if rho >= cfg.N_A:
            status = "A"
        elif rho <= cfg.N_B:
            status = "B"
    else:
        print(f"  WARNING: no final frame for {tag}")

    if log_text:
        with open(os.path.join(work_dir, f"lammps_{tag}.log"), "w") as lf:
            lf.write(log_text)

    for path in (tmp_dump, tmp_input, tmp_final):
        if os.path.exists(path):
            os.remove(path)

    return status, final_frame, log_text, traj_frames


# ----------------------------------------------------------------------
# Three-point aimless shooting
# ----------------------------------------------------------------------

class AimlessShooting:

    def __init__(self, seed_path):
        # seed_path: list of (frame, time) tuples
        self.path = [(copy_frame(f), t) for f, t in seed_path]
        self.accepted = 0
        self.rejected = 0
        self.total = 0
        self.history_vars = []       # CVs at each shooting point
        self.history_endpoints = []  # branch endpoint flags per shot

    def find_frame_at_time(self, target_time):
        """Return the (frame, time) pair closest in time to target_time."""
        best = self.path[0]
        best_diff = abs(best[1] - target_time)
        for item in self.path[1:]:
            diff = abs(item[1] - target_time)
            if diff < best_diff:
                best_diff, best = diff, item
        return best

    def three_point_shoot(self, work_dir="."):
        """One shooting move: pick among {t0-dt, t0, t0+dt} frames,
        redraw velocities, propagate both branches."""
        t_min, t_max = self.path[0][1], self.path[-1][1]
        if t_max - t_min < 2 * cfg.DELTA_T:
            # path too short for three points; single random frame
            shooting_frame, _ = self.path[random.randint(0, len(self.path) - 1)]
            candidates = [shooting_frame]
        else:
            ref_time = random.uniform(t_min + cfg.DELTA_T,
                                      t_max - cfg.DELTA_T)
            ref_frame, _ = self.find_frame_at_time(ref_time)
            frame_neg, _ = self.find_frame_at_time(ref_time - cfg.DELTA_T)
            frame_pos, _ = self.find_frame_at_time(ref_time + cfg.DELTA_T)
            candidates = [frame_neg, ref_frame, frame_pos]

        shooting_frame = candidates[random.randint(0, len(candidates) - 1)]

        state_b, final_b, _, traj_b = run_lammps_shoot(
            shooting_frame, forward=False, work_dir=work_dir,
            tag=f"bw_{self.total}", max_steps=cfg.T_HALF)
        state_f, final_f, _, traj_f = run_lammps_shoot(
            shooting_frame, forward=True, work_dir=work_dir,
            tag=f"fw_{self.total}", max_steps=cfg.T_HALF)

        # splice: reversed backward branch + forward branch
        traj_b_rev = list(reversed(traj_b))
        if (traj_b_rev and traj_f
                and traj_b_rev[-1]["timestep"] == traj_f[0]["timestep"]):
            traj_f = traj_f[1:]
        full_traj = traj_b_rev + traj_f

        backward_path = [shooting_frame]
        if final_b:
            backward_path.insert(0, final_b)
        forward_path = [shooting_frame]
        if final_f:
            forward_path.append(final_f)

        return backward_path, forward_path, state_b, state_f, full_traj

    def run(self, n_shootings, work_dir=".", resume_from=0):
        with open(cfg.LOG_FILE, "a") as log_fh:
            log_fh.write(f"\n{'=' * 60}\n"
                         f"Aimless shooting started {datetime.now()}\n"
                         f"Initial path length: {len(self.path)} frames\n"
                         f"{'=' * 60}\n\n")

            for it in range(resume_from, n_shootings):
                self.total = it + 1
                t0 = time.time()
                bw, fw, sb, sf, full_traj = self.three_point_shoot(work_dir)
                elapsed = time.time() - t0

                shooting_frame = bw[-1] if bw else fw[0]
                self.history_vars.append(
                    compute_collective_vars(shooting_frame))
                self.history_endpoints.append({
                    "A": (sb == "A") or (sf == "A"),
                    "B": (sb == "B") or (sf == "B"),
                    "accepted": False})

                # accept if the two branches reach different basins
                cross = (sb == "A" and sf == "B") or (sb == "B" and sf == "A")
                if cross and full_traj:
                    self.path = [(copy_frame(f), f["timestep"])
                                 for f in full_traj]
                    self.accepted += 1
                    self.history_endpoints[-1]["accepted"] = True
                    status = "ACCEPT"
                else:
                    self.rejected += 1
                    status = "REJECT"

                acc_rate = self.accepted / self.total
                msg = (f"[{self.total:5d}] {status:6s} | "
                       f"backward={sb} forward={sf} | "
                       f"time={elapsed:.1f}s | path_len={len(self.path)} | "
                       f"acc_rate={acc_rate:.3f}")
                print(msg)
                log_fh.write(msg + "\n")
                log_fh.flush()

                if self.total % cfg.SAVE_EVERY == 0:
                    self.save_checkpoint(it + 1)

        self.save_checkpoint(n_shootings)
        self.save_history(work_dir)
        print(f"\nDone. Accepted: {self.accepted}/{self.total}")

    def save_checkpoint(self, iteration):
        data = {"iteration": iteration, "path": self.path,
                "accepted": self.accepted, "rejected": self.rejected,
                "total": self.total, "timestamp": str(datetime.now())}
        with open(cfg.CHECKPOINT_FILE, "wb") as f:
            pickle.dump(data, f)

    @staticmethod
    def load_checkpoint():
        if os.path.exists(cfg.CHECKPOINT_FILE):
            with open(cfg.CHECKPOINT_FILE, "rb") as f:
                return pickle.load(f)
        return None

    def save_history(self, work_dir):
        """Save shooting-point CVs and endpoint flags for subsequent
        likelihood-maximization reaction-coordinate analysis."""
        if not self.history_vars:
            print("No shooting history to save.")
            return
        keys = sorted(self.history_vars[0].keys())
        var_array = np.array([[d[k] for k in keys]
                              for d in self.history_vars])
        np.savez(os.path.join(work_dir, cfg.HISTORY_FILE),
                 var_names=keys,
                 variables=var_array,
                 endpoint_A=np.array([e["A"] for e in self.history_endpoints]),
                 endpoint_B=np.array([e["B"] for e in self.history_endpoints]),
                 accepted=np.array([e["accepted"]
                                    for e in self.history_endpoints]))
        print(f"Shooting history saved ({len(self.history_vars)} shots).")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Three-point aimless shooting TPS driver for LAMMPS")
    ap.add_argument("--dump", default=cfg.SEED_DUMP,
                    help="seed reactive trajectory (LAMMPS dump)")
    ap.add_argument("--data", default=cfg.SYSTEM_DATA)
    ap.add_argument("--settings", default=cfg.SETTINGS_IN)
    ap.add_argument("--order", default=cfg.ORDER_PARAM_IN)
    ap.add_argument("--n-shoot", type=int, default=cfg.N_SHOOTING)
    ap.add_argument("--mpi-cmd", default=cfg.MPI_CMD)
    ap.add_argument("--mpi-nproc", type=int, default=cfg.MPI_NPROC)
    ap.add_argument("--lmp", default=cfg.LMP_EXE)
    ap.add_argument("--work-dir", default=".")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--delta-t", type=int, default=cfg.DELTA_T)
    ap.add_argument("--path-dt", type=int, default=cfg.PATH_DT)
    ap.add_argument("--t-half", type=int, default=cfg.T_HALF)
    ap.add_argument("--seed", type=int, default=None,
                    help="RNG seed for reproducible shooting sequences")
    args = ap.parse_args()

    cfg.SEED_DUMP = args.dump
    cfg.SYSTEM_DATA = args.data
    cfg.SETTINGS_IN = args.settings
    cfg.ORDER_PARAM_IN = args.order
    cfg.N_SHOOTING = args.n_shoot
    cfg.MPI_CMD = args.mpi_cmd
    cfg.MPI_NPROC = args.mpi_nproc
    cfg.LMP_EXE = args.lmp
    cfg.DELTA_T = args.delta_t
    cfg.PATH_DT = args.path_dt
    cfg.T_HALF = args.t_half

    if args.seed is not None:
        random.seed(args.seed)

    os.makedirs(args.work_dir, exist_ok=True)

    ckpt = AimlessShooting.load_checkpoint() if args.resume else None
    if args.resume and ckpt is None:
        print("No checkpoint found, starting fresh.")

    if ckpt is not None:
        shooter = AimlessShooting(ckpt["path"])
        shooter.accepted = ckpt["accepted"]
        shooter.rejected = ckpt["rejected"]
        shooter.total = ckpt["total"]
        print(f"Resuming from iteration {ckpt['iteration']}")
        shooter.run(args.n_shoot, args.work_dir,
                    resume_from=ckpt["iteration"])
    else:
        frames = read_all_frames(cfg.SEED_DUMP)
        if not frames:
            sys.exit("No frames found in seed dump.")
        shooter = AimlessShooting([(f, f["timestep"]) for f in frames])
        shooter.run(args.n_shoot, args.work_dir)


if __name__ == "__main__":
    main()