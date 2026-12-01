from go2_description.go2 import Go2

go2 = Go2(mujoco=True, pinocchio=True)
mjModel = go2.getMujocoModel()
mjData = go2.getMujocoData()
pinModel = go2.getPinocchioModel()
pinData = go2.getPinocchioData()


print(pinData)