## Install

#### Install IsaacGym
download IsaacGym_Preview_4_Package.tar.gz from https://developer.nvidia.com/isaac-gym/download

```
conda create -n ExDex python=3.8
conda activate ExDex
cd isaacgym/python
pip install -e .
```

test
```
cd examples
python joint_monkey.py
```

for ubuntu>20.04 will meet the error: 
```
ImportError: libpython3.8.so.1.0: cannot open shared object file: No such file or directory
```
https://blog.csdn.net/sinat_27236401/article/details/148376823


#### Install IsaacGymEnvs
```
cd isaacgymenvs
pip install -e .
```


## Training and testing
3 tasks, named Ur5eInspirePush, Ur5eInspireWall, and Ur5eInspireEdge

train Ur5eInspireWall:
```
cd ExDex/isaacgymenvs
python train.py task=Ur5eInspireWall num_envs=2048
```
model will be saved in isaacgymenvs/runs/<task_name>/

eval a model:
```
cd ExDex/isaacgymenvs
python train.py task=Ur5eInspireWall num_envs=1 test=True checkpoint=runs/final_model/Wall.pth
```