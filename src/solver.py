"""Fixed-step forward-jump trajectory optimization."""

import argparse
import tempfile
from pathlib import Path

import casadi as ca
import numpy as np

from go2_description.go2 import Go2
from go2_description.go2_morphology import LEGS, LINKS, JOINTS



go2 = Go2(mujoco=True, pinocchio=True)
mjModel = go2.getMujocoModel()
mjData = go2.getMujocoData()
pinModel = go2.getPinocchioModel()
pinData = go2.getPinocchioData()



rad = np.array([mjModel.geom(s).size[0] for s in LEGS])
print(rad)

def stand(dyn, fk, mjModel):
    # robot default standing position
    q = np.r_[np.zeros(6), np.tile([0, 0.806, -1.802], 4)] 

    # gets the collision geometry radius for each leg's foot. Since the feet are spheres, .size[0] gives the radius. All four should be 0.022m.
    rad = np.array([mjModel.geom(s).size[0] for s in LEGS]) # geom(s) looks up that foot’s collision geometry, Since the feet are spheres, .size[0] gives the radius. All four should be 0.022m.
    
    foot_positions = fk(q)[0]                # First output of the FK function
    foot_positions = foot_positions.full()   # CasADi matrix → NumPy array
    foot_center_z = foot_positions[2, :]     # z-coordinate of all four centers
    gaps = foot_center_z - rad               # Height of each sphere's bottom above the ground (z=0). If the foot is below the ground, this will be negative.

    #
    if np.ptp(gaps) > 1e-7:
        raise ValueError("Asymmetric initial stance.")
    q[2] -= gaps.mean()
    zero = np.zeros(18)

    def required(f):
        return dyn(q, zero, zero, f).full().ravel()

    g = required(np.zeros(12))
    jz = np.column_stack([g - required(f) for f in np.eye(12)[2::3]])
    fz = np.linalg.lstsq(jz[:6], g[:6], rcond=None)[0]
    f = np.zeros(12)
    f[2::3] = fz
    if min(fz) <= 0 or np.max(abs(required(f)[:6])) > 1e-7:
        raise ValueError("Invalid static equilibrium.")
    return q, required(f)[6:], f, rad



# class Solver:
#     def __init__(self, go2: Go2):
#         self.go2 = go2
#         self.mjModel = go2.getMujocoModel()
#         self.mjData = go2.getMujocoData()
#         self.pinModel = go2.getPinocchioModel()
#         self.pinData = go2.getPinocchioData()

#     def solve(self):
#         raise NotImplementedError("This method should be implemented by subclasses.")





# print(LEGS)
# print(LINKS)
# print(JOINTS)
# def main():
#     go2 = Go2()
#     solver = Solver(go2)
#     solver.solve()

# if __name__ == "__main__":
#     main()
    