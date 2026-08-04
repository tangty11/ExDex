# Wall
## policy1 (空中抛，物体斜着45°左右插入手指)
mass小更好训练（改为0.1，更好四指往下插）
```python
# rw1 
lift_reward = torch.exp( - 10 * th_lift_dist - 1 * rot_dist - penalty - 20 * lift_pos_dist)
# rw2
lift_reward = torch.exp( - penalty - 20 * lift_pos_dist - 30 * th_m_target_dist)
```
lift_reward1训出来挑后reward改成lift_reward2在原来的模型上继续训夹

mass=0.1有点轻飘飘的，=0.5时实践证明只用大拇指挑起来很吃力，训练出来的需要用中指辅助，此后先用0.1训出动作再用0.3finetune


final1: [copy5](./isaacgymenvs/tasks/Wall_copy5.py)，mass0.1，rw1

final2: [copy5](./isaacgymenvs/tasks/Wall_copy5.py)，mass0.1，rw2

final3: [copy6_改弹性模量后](./isaacgymenvs/tasks/Wall_copy6_改弹性模量后.py)，mass0.25，rw2

弹性模量 object_shape_prop.restitution 0.0 -> 1.0: [copy6_改弹性模量后](./isaacgymenvs/tasks/Wall_copy6_改弹性模量后.py)
后来发现弹性模量越大越弹，还是0.0看起来正常一点

改了target_pos(之前尝试时用了中指接近物体下面的偏外的一个点(grasp_targets_pos为中点往外0.04，往下0.025)，但后面用thm(而非th2m等)奖励函数时不应该再用原来的grasp_target_pos，故将grasp_target_pos改为物体中点
[copy7_final](./isaacgymenvs/tasks/Wall_copy7_final.py)
在final1上微调，得到：

mass0.1，rw2 -> change_targetpos_mass100_rw2_after_final1_B

mass0.25，rw2 -> change_targetpos_mass250_rw2_after_m100_A


可以用中指和大拇指捏住物体了

<!-- 若要所有指头都捏住：        ->  之后发现不必要，因为可以写死抓取的关节角度

改rw（几种思路，尝试了1、2，发现1可行）：

method1：grasp_pos_dist: (rw3)
```python
grasp_flag = torch.where(th_m_target_dist < 0.03, 1.0, 0.0)
lift_reward = torch.exp( - 20 * lift_pos_dist - 30 * th_m_target_dist - grasp_flag * grasp_pos_dist)
```
-> change_targetpos_mass250_rw3_after_m250_A

method2：finger_dist: #没啥用，可能因为10太小t2 (rw4)
```python
lift_reward = torch.exp( - 20 * lift_pos_dist - 30 * th_m_target_dist - 10 * finger_dist)
```
method3：th_r (rw5)
```python
lift_reward = torch.exp( - 20 * lift_pos_dist - 30 * th_m_target_dist - 30 * th_r_target_dist)
``` -->


## policy2 (空中抛，物体斜着45°左右插入手指)
原来的reward_func中，lift_reward1训出来挑后reward改成lift_reward2训夹 -> 好几个200000 epoches还不一定训得出来

修改（最终reward）：
```python
lift_reward = torch.exp( - th_lift_dist - rot_dist)
both_reward = torch.exp( - 10 * lift_pos_dist)
grasp_reward = 2 * torch.exp( - 10 * th_m_target_dist)
lift_flag = torch.where(lift_pos_dist < 0.01, 1.0, 0.0)
rewards = both_reward * ((1 - lift_flag) * lift_reward + lift_flag * grasp_reward)
```
ps: 
1. both_reward = torch.exp( - penalty - 10 * lift_pos_dist)（加入penalty）效果会变差，训了大概10000还夹不到
2. 写了一个grasp_plate，计算五个指头距物体中心点所在平面的距离，通过正负判断，强制四指在物体下面大拇指在上，如果不torch.clamp限制在一定范围内，会训着训着报错，此时距离值可能达到好几百（mm），不知道为什么（报错可能是该值过大导致梯度爆炸）；若用torch.clamp限制在一定范围，感觉有点硬调写死，而且效果居然没有不加好
3. 删掉linvel/angvel/linvel和angvel，都训不出来（会挑不会夹，夹的时候总会有手指头卡进手心。不理解）
4. 删掉linvel和angvel，lift_reward/grasp_reward加上-penalty试图不让手指卡进手心 -> 加入both_reward则不会挑（可能挑 用到的大拇指弯曲程度会获得penalty），加入grasp_reward则不会夹（不理解）
如果非要删掉linvel和angvel，或许可以改penalty，只惩罚index/ring/pinky的弯曲程度（没试过）

[newcopy1_final](./isaacgymenvs/tasks/Wall_newcopy_final.py)

obj_start_pos = (0.08, 0.29)

先训mass=0.1的模型 -> [Wall_m100_staticobj](./isaacgymenvs/runs/Wall_m100_staticobj)

再训mass=0.4的模型 -> [Wall_m400_staticobj_after_m100_A](./isaacgymenvs/runs/Wall_m400_staticobj_after_m100_A)

前后0.05 (0.04 +- 0.05)
-> [Wall_m400_move0_5cm_after_m400_staticobj_A](./isaacgymenvs/runs/Wall_m400_move0_5cm_after_m400_staticobj_A)

前后0.1 左右0.02 (0.02 +- 0.1， 0.27 +- 0.02)
-> [Wall_m400_move01_10cm2cm_after_move0_5cm_A](./isaacgymenvs/runs/Wall_m400_move01_10cm2cm_after_move0_5cm_A)

前后0.05 左右0.01 multi_obj   [newcopy2_multi_obj](./isaacgymenvs/tasks/Wall_newcopy2_multi_obj.py)

-> Wall_multi_obj9：拿不到paperplate，在tunafishcan(圆形)、vcr(太重)上表现不好

-> Wall_multi_obj8 (去掉paperplate)：在tunafishcan(圆形)、vcr(太重)上表现不好


## policy3 (先立起来在从上方插入手指)

以上，replay不成功，

先把物体抛起来再把四个指头插下去的policy虽然看起来效果非常好，finetune到多物体也很成功，

但因为臂和手的控制频率和速度不能和仿真中完全一致，且运动速度加快会导致每个动作都运动不到轨迹中的位置就开始下一步运动，
手无法接到抛起来的物体（sim2real挑战：dynamic(物体被抛起到空中时为动态)问题）

遂换policy:  [newcopy3_canreplay](./isaacgymenvs/tasks/Wall_newcopy3_canreplay.py)
1. 改变lift高度，使物体先被完全立起来再拿住；
    ```python
    lift_pos_dist = torch.abs(states["lift_targets_pos"][:, 2] - 1.22)
    lift_pos_dist = torch.clamp(lift_pos_dist - 0.01, 0, None)

    lift_reward = torch.exp( - th_lift_dist - rot_dist)
    both_reward = torch.exp( - 10 * lift_pos_dist - penalty)
    grasp_reward = 2 * torch.exp( - 10 * th_m_target_dist)
    lift_flag = torch.where(lift_pos_dist < 0.01, 1.0, 0.0)
    rewards = both_reward * ((1 - lift_flag) * lift_reward + lift_flag * grasp_reward)
    ```
2. 改慢臂的运动速度，velocity = [4, 4, 4, 4, 4, 4] -> [0.2, 0.2, 0.2, 0.2, 0.2, 0.2]，改变手的控制方式：u_gripper = u_gripper * self.dt * 20，让仿真里的臂和手无法把物体抛起来再接住

-> [new_m100_staticobj](./isaacgymenvs/runs/Wall_m100_staticobj)

mass=300:
-> [new_m300_staticobj_after_new_m100_A](./issacgymenvs/runs/Wall_new_m300_staticobj_after_new_m100_A)

前后0.05 (0.08 +- 0.05)
-> [new_m300_move0_after_m300_A](./isaacgymenvs/runs/Wall_new_m300_move0_after_m300_A)

前后0.05 左右0.02 (0.08 +- 0.05， 0.27 +- 0.02)
-> [new_m300_move01_after_move0_A](./isaacgymenvs/runs/Wall_new_m300_move01_after_move0_A)

在这里改了penalty：之前的penalty中大拇指的penalty都是所有环境大拇指penalty之和（粗心）
应为
th_q = torch.clamp(states["q"][:, 7] - 0.5, 0, None)
imrp_q = torch.clamp(states["q"][:, [10, 12, 14, 16]] - 1, 0, None)
penalty = torch.sum(imrp_q, dim=-1) + 2 * th_q
（时间允许的话重新训）




本reward可轻松训出贴墙（table_friction/obj_friction/obj_mass : 0.7/0.5/0.1）
```python
# Compute distance from cube to target lift position
lift_pos_dist = torch.abs(states["lift_targets_pos"][:, 2] - 1.215)
lift_pos_dist = torch.clamp(lift_pos_dist - 0.01, 0, None)

# Compute distance from cube to target grasp position
grasp_pos_dist = torch.abs(states["cubeA_pos"][:, 2] - 1.3)

# Fingerpos
thumb_fingertip_pos = states["fingertip_pos"][:, 12:]
index_fingertip_pos = states["fingertip_pos"][:, :3]
middle_fingertip_pos = states["fingertip_pos"][:, 3:6]
ring_fingertip_pos = states["fingertip_pos"][:, 6:9]
pinky_fingertip_pos = states["fingertip_pos"][:, 9:12]

# 中指和大拇指的中点靠近cubeA_pos
th_m_middle_point = (thumb_fingertip_pos + middle_fingertip_pos) / 2
th_r_middle_point = (thumb_fingertip_pos + ring_fingertip_pos) / 2
th_m_target_dist = torch.norm(states["cubeA_pos"] - th_m_middle_point, p=2, dim=-1)
th_r_target_dist = torch.norm(states["cubeA_pos"] - th_r_middle_point, p=2, dim=-1)

# 食指/大拇指贴着物体目标点
# i_lift_dist = torch.norm(states["lift_targets_pos"] - index_fingertip_pos, p=2, dim=-1)
m_lift_dist = torch.norm(states["lift_targets_pos"] - middle_fingertip_pos, p=2, dim=-1)
th_lift_dist = torch.norm(states["lift_targets_pos"] - thumb_fingertip_pos, p=2, dim=-1)
th_grasp_dist = torch.norm(states["cubeA_pos"] - thumb_fingertip_pos, p=2, dim=-1)

# 手指距离手心太近惩罚
th_q = torch.clamp(states["q"][:, 7] - 0.5, 0, None)
imrp_q = torch.clamp(states["q"][:, [10, 12, 14, 16]] - 1, 0, None)
penalty = torch.sum(imrp_q, dim=-1) + 2 * th_q


# Orientation alignment for the cube in hand and goal cube
quat_diff = quat_mul(states["hand_base_rot"], quat_conjugate(states["cubeA_rot"]))
rot_dist = 2.0 * torch.asin(torch.clamp(torch.norm(quat_diff[:, 0:3], p=2, dim=-1), max=1.0))


# lift_reward = torch.exp( - th_lift_dist - rot_dist)
# both_reward = torch.exp( - 10 * lift_pos_dist - penalty)
# grasp_reward = 2 * torch.exp( - 10 * th_m_target_dist)

# lift_flag = torch.where(lift_pos_dist < 0.01, 1.0, 0.0)
# rewards = both_reward * ((1 - lift_flag) * lift_reward + lift_flag * grasp_reward)

lift_reward = torch.exp( - th_lift_dist - rot_dist)
both_reward = torch.exp( - 10 * lift_pos_dist)# - 0.5*penalty)
grasp_reward = 2 * torch.exp( - 10 * th_m_target_dist)

lift_flag = torch.where(lift_pos_dist < 0.01, 1.0, 0.0)
rewards = both_reward * ((1 - lift_flag) * lift_reward + lift_flag * grasp_reward)
```




# Edge
## front edge
push的初始位置为y=0.27
grasp的初始位置为桌子边y=-0.08

先对齐后抓取
对齐：
rw1 : 
```python
pregrasp_reward = torch.exp( - rot_dist - 2 * grasp_plate) - fall_penalty
```
1：2为试出来的权重，1：1or5都会导致训练效果急剧下降
本想接着对齐的模型从正确的手型+合适的高度 训练过去抓物体，但由于容易碰掉物体获得一个-1的大penalty，导致训不出来
后去掉fall_penalty，只保留掉落就reset，用rw2：
```python
pregrasp_reward = torch.exp( - rot_dist - 2 * grasp_plate)
lift_flag = torch.where(middle_fingertip_pos[:, 0] < states["grasp_targets_pos"][:, 0], 1, 0)
lift_reward = torch.exp( - 5 * th_m_target_dist)
rewards = pregrasp_reward + lift_flag * lift_reward
``` 
[Edge_copy1-rot_plate_thm_125.py](./isaacgymenvs/tasks/Edge_copy1-rot_plate_thm_125.py)

-> [rot_plate_thm_125_with_flag_rw2_staticobj](./isaacgymenvs/runs/Edge_rot_plate_thm_125_with_flag_rw2_staticobj)

再小范围随机化物体(左右0.02)
-> [move0_after_rw2_staticobj_A](./isaacgymenvs/runs/Edge_move0_after_rw2_staticobj_A)

再左右0.05，前后0.02(-0.27+-0.02以防直接掉落)
-> [move01_after_move0_A](./isaacgymenvs/runs/Edge_move01_after_move0_A)

再左右0.1，前后0.02(-0.27+-0.02以防直接掉落)
-> [move01_v2_after_move01_72000](./isaacgymenvs/runs/Edge_move01_v2_after_move01_72000)

再左右0.15，前后0.02(-0.27+-0.02以防直接掉落)[copy2_final](./isaacgymenvs/tasks/Edge_copy2_final.py)
-> [move01_v3_after_v2](./isaacgymenvs/runs/Edge_move01_v3_after_v2)


### multi_objs
<!-- 用v2训003 左右0.05，前后0.02   (no，不能对单个物体训，要分训练集测试集，训练集多个物体一起训)
003：
```python
self._init_cubeA_state[env_ids, 0] = rand_floats[:, 0] * 0.02 - 0.28
self._init_cubeA_state[env_ids, 1] = rand_floats[:, 1] * 0.05 - 0.2
self._init_cubeA_state[env_ids, 2] = 1.064
self._init_cubeA_state[env_ids, 3] = 0.5
self._init_cubeA_state[env_ids, 4] = -0.5
self._init_cubeA_state[env_ids, 5] = 0.5
self._init_cubeA_state[env_ids, 6] = 0.5
self.grasp_targets_rot = quat_mul(self._cubeA_state[:, 3:7], to_torch([-0.00495031, 0.01165072, -0.06835424, 0.9976119], device=self.device).repeat(self.num_envs, 1))
self.grasp_targets_rot = quat_mul(self.grasp_targets_rot, to_torch([-0.5, 0.5, 0.5, 0.5], device=self.device).repeat(self.num_envs, 1))
self.grasp_targets_pos = self._cubeA_state[:, :3]
```
urdf：
```<origin xyz="-0.03 0.01 -0.12"/>```
    
reward_func加上push_penalty = torch.where(states["grasp_targets_pos"][:, 0] > -0.26, 1, 0)
pregrasp_reward变为 = torch.exp( - rot_dist - 2 * grasp_plate - push_penalty)
-> [changerw_after_v3](./isaacgymenvs/runs/Edge_changerw_after_v3) -->


左右0.15，前后0.015(有些物体有点小，前0.2会掉)
```python
pregrasp_reward = torch.exp( - 0.1 * rot_dist - 2 * grasp_plate)# - push_penalty)
lift_flag = torch.where(middle_fingertip_pos[:, 0] < states["grasp_targets_pos"][:, 0], 1, 0)
lift_reward = torch.exp( - 20 * th_m_target_dist)
```
multi_objs_turn_train:
左右0.15，前后0.015；keyboard+ipad+laptop
-> [multi_objs_turn_train__keyboard+ipad+laptop](./isaacgymenvs/runs/Edge_multi_objs_turn_train__keyboard+ipad+laptop)
overfitting到了三个薄物体上，厚一点会撞掉
-> 
multi_objs_turn_train2:
keyboard+ipad+laptop+book+box(scale_000+010+020+030)    （大而薄的电脑平板配几个小而厚的box）
效果不好，训出的模型要么过拟合电脑（edge完成的待抓取动作离box(桌子)很远），要么过拟合box（离桌子近，把电脑撞掉）
只能放弃电脑等大物体

桌子抬高3cm(single_obj) -> [highertable_after_v3](./isaacgymenvs/runs/Edge_highertable_after_v3)


### + bounding box
[Edge_copy11_bbx.py](./isaacgymenvs/tasks/Edge_copy11_bbx.py)

用obj2bbx.py生成mesh的bounding box（.txt）

-> [bbx_oriobj_static](./isaacgymenvs/runs/Edge_bbx_oriobj_static)看似效果不错，还没测会不会比之前的policy在多物体泛化上效果更好

做了一套大+薄+size差异更大的物体meshes_turn_new(bigbox)，期望加了bbx作为obs更容易学出policy（之前在类似物体上训不出来front edge的policy）

-> [bbx_bigobj_static](./isaacgymenvs/runs/Edge_bbx_bigobj_static)(目前没训出来)



## left edge: 
桌子左边缘-0.25   [LeftEdge_copy1.py]
-> [rot_plate_thm_125_with_flag_rw2_staticobj](./isaacgymenvs/runs/Edge_rot_plate_thm_125_with_flag_rw2_staticobj)

x: - 0.18 +- 0.05
-> [move0_after_static_A](./isaacgymenvs/runs/LeftEdge_move0_after_static_A)

x: - 0.18 +- 0.07
y: - 0.27 +- 0.02
-> [move01_after_move0_A](./isaacgymenvs/runs/LeftEdge_move01_after_move0_A)


## 真机
考虑到真机要做三个方向，桌子摆放在同一位置，故经过测量front_edge的policy需要在 y = 0.2 ~ -0.25 的范围
用Edge_move01_v3_after_v2_A/nn/A_97000_rew_524.90894.pth微调：
1. rand_floats[:, 1] * 0.15 - 0.1  -> Edge4real_-0.25_0.05_after_v3_A
pregrasp_reward = torch.exp( - 0.3*rot_dist - 2 * grasp_plate)
lift_flag = torch.where(middle_fingertip_pos[:, 0] < states["grasp_targets_pos"][:, 0], 1, 0)
lift_reward = torch.exp( - 30 * th_m_target_dist)

2. rand_floats[:, 1] * 0.2 - 0.05 -> Edge4real_-0.25_0.15_after_-0.25_0.05_A
发现在y大处手能运动过去但容易把物体推回桌子里，故加push_penalty:      [Edge4real_copy9_movemobj.py](./isaacgymenvs/Edge4real_copy9_movemobj.py)
push_penalty = torch.where(states["grasp_targets_pos"][:, 0] > -0.25, 1, 0)
(mobj x改为rand_floats[:, 0] * 0.018 - 0.272)
pregrasp_reward = torch.exp( - 0.3*rot_dist - 2 * grasp_plate - push_penalty)




# push
## front push
由于摩擦力不可控且可能损坏手指，原本只用push_pos_distc训练出来的手指覆盖在物体上面通过摩擦力将物体擦过去的策略不可用
故加入push_finger_dis，强制中指推物体侧面，可以达到很好效果，暂不用强制物体rot也和桌子对齐（可将欧氏距离换成以cubeA_rot为基准的曼哈顿距离），可能是模型发现rot和桌子偏离大容易掉
本还尝试通过flag判断中指是否碰到目标位置，后来发现调整权重即可达到效果，10510是合适权重
```python
push_reward = torch.exp( - 10 * push_pos_dist - 5 * push_finger_dis  - 10 * penalty)
其中
target_pos为与物体同左右[1]同高[2]，不同前后[0]（为桌子边缘：-0.28）
push_pos_dist = torch.norm(states["cubeA_pos"][:, 0:2] - states["target_pos"][:, 0:2], p=2, dim=-1)
push_pos_dist = torch.clamp(push_pos_dist - 0.01, 0, None)

self.push_pos = self._cubeA_state[:, :3] + quat_apply(self._cubeA_state[:, 3:7], to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * -0.09)
push_finger_dis = torch.norm(middle_fingertip_pos - states["push_pos"], p=2, dim=-1)

th_q = torch.clamp(states["q"][:, 7] - 0.5, 0, None)
imrp_q = torch.clamp(states["q"][:, [10, 12, 14, 16]] - 1, 0, None)
penalty = torch.sum(imrp_q, dim=-1) + 2 * torch.sum(th_q, dim=-1)
```
-> [pos_mpdis_penalty_10510_staticobj](./isaacgymenvs/runs/Push_pos_mpdis_penalty_10510_staticobj)


只前后移动0.05
-> [move0_after_static_A](./isaacgymenvs/runs/Push_move0_after_static_A)

前后左右移动0.05
-> [move01_after_move0_A](./isaacgymenvs/runs/Push_move01_after_move0_A)

前后左右移动0.1
-> [move01_v2_after_move01_A](./isaacgymenvs/runs/Push_move01_v2_after_move01_A)


final转multi_objs在task代码上的改动：
见录屏：视频/change from final to multi_objs_1、2、3.wmbp

multi_objs:
左右0.1，前后0.1
push_reward = torch.exp( - 10 * push_pos_dist - 5 * push_finger_dis  - 10 * penalty)

桌子抬高3cm(single_obj) -> [highertable_after_v2](./isaacgymenvs/runs/Push_highertable_after_v2)




以上均为推到front边（self.target_pos固定（-0.28，obj[1]）


### + bounding box

[Push_copy9_bbx.py](./isaacgymenvs/tasks/Push_copy9_bbx.py)

用obj2bbx.py生成mesh的bounding box（.txt）

（
-> 在ori上训出的policy小拇指卡在物体上面，for真机不太好

-> 在big上的policy反而效果好一点
）ly电脑


## right push
单独做了一个推到墙边的
[Push_copy5_wall](./isaacgymenvs/tasks/Push_copy5_wall.py)

x = 0.08, y = 0.0  -> [Push_wall_staticobj](./isaacgymenvs/runs/Push_wall_staticobj)

x = +- 0.05 + 0.04, y = 0.12)  -> [Push_wall_move0_after_static_A](./isaacgymenvs/runs/Push_wall_move0_after_static_A)

x = +- 0.05 + 0.04, y = +-0.05 + 0.12   -> [Push_wall_move01_after_move0_A](./isaacgymenvs/runs/Push_wall_move01_after_move0_A)


仿真不需要，真机需要：桌子边缘改变（参照collect_point_cloud），桌子front边 = self.target_pos - 0.02（之后再做）
then 接着move01_v2_after_move01_A/A训练推到墙边（right），旋转物体为-0.707...，self.target_pos固定（obj[0], 0.29）


## left push
推到左边桌边[Push_copy10_left.py](./isaacgymenvs/tasks/Push_copy10_left.py)

x = - 0.18, y = -0.15 -> [Push_left_staticobj](./isaacgymenvs/runs/Push_left_staticobj)

x = +- 0.05 - 0.18, y = +-0.05 - 0.15 -> [Push_left_move01_after_static_A](./isaacgymenvs/runs/Push_left_move01_after_static_A)

5 obj微调 -> [Push_left_multiobj_key_tuna_pizza_pud_bag](./isaacgymenvs/runs/Push_left_multiobj_key_tuna_pizza_pud_bag)


可能是由于臂的初始构型问题，推是能推过去，但是是用手背推的，导致policy对输入tp产生误差时有些敏感，接小模块后成功率极低(~35/690)，而用ground truth tp成功率(~520/690)

故只针对left edge的push（其他两个暂时不做，因为成功率还可以），在[Push_left_move01_after_static_A](./isaacgymenvs/runs/Push_left_move01_after_static_A)上，改变tp为（obj_x +- 0.02, -0.28 +- 0.01）[Push_copy11_left_movetp.py](./isaacgymenvs/tasks/Push_copy11_left_movetp.py) -> [Push_left_movetp](./isaacgymenvs/runs/Push_left_movetp_after_move01_A)

5 obj微调 -> [Push_left_multiobj5_after_movetpv2_A](./isaacgymenvs/runs/Push_left_multiobj5_after_movetpv2_A)
但即使在testset上成功率都远没有不微调[Push_left_move01_after_static_A]高


## front+right push
由于要random target_pos（由推到桌子边finetune推到墙边），以obj为圆心小幅度旋转target_pos到能适应90度旋转

需要random桌子（如果target_pos不在桌子边，训出来的模型物体虽可以被推到与target_pos距离很近，但此时物体旋转角度（相对桌子）不确定，如果在桌子边则可能导致物体掉落）

故target_pos需要在桌子边，这样训练时如果推过去的物体旋转角度过大会掉，一定程度上限制了旋转角

然而，桌子和物体用同种方法random时碰撞失效，物体会穿过桌子直接掉落，就算set_actor_root_state_tensor_indexed时把table_id放在cube_id前面 or 初始化物体高度比较高 也不行

故考虑将target_pos改为原target_pos与物体的相对坐标，这样只需要random物体就可以使输入cubeA_pos和target_pos都random，理论上解决了原来target_pos[0]固定在桌子边-0.28不能动的问题

开始一个新的纪元：
target_pos为target_pos_w与物体的相对坐标(object centric)
如果相对坐标为在物体坐标系下target_pos的坐标
则物体朝前（-0.5, -0.5, 0.5, 0.5）要推到正对着的桌子边，与物体朝右（-0.707, 0.007, -0.007, 0.707）要推到正对着的墙边的target_pos一样，obj pos一样，只是obj的旋转和push_pos不一样，怕训不出来
故暂时先使用物体pos和target_pos_w直接相减，即相对坐标不随物体旋转而改变

### 1. static target_pos, obj without rot
#### static_obj：
obj: (-0.1，-0.2, 1.052)

target_pos: (-0.28, self._init_cubeA_state[env_ids, 1], self._init_cubeA_state[env_ids, 2])

-> [Push_new_staticobj_static_targetpos](./isaacgymenvs/runs/Push_new_staticobj_static_targetpos)

#### 物体前后0.05，target_pos不变 （对输入来说，cubeA_pos和target_pos都由static变move）
obj: (rand_floats[:, 0] * 0.05 - 0.1，-0.2, 1.052)

-> [Push_new_move0_after_static_A](./isaacgymenvs/runs/Push_new_move0_after_static_A)

#### 物体前后0.05，左右0.05，target_pos不变 （对输入来说，cubeA_pos由static变move，target_pos不变）
obj: (rand_floats[:, 0] * 0.05 - 0.1，rand_floats[:, 1] * 0.05 - 0.2, 1.052)

[Push_new_copy1_unrotobj](./isaacgymenvs/tasks/Push_new_copy1_unrotobj.py)

-> [Push_new_move01_after_move0_A](./isaacgymenvs/runs/Push_new_move01_after_move0_A)

#### 物体在(-0.1, -0.1)前后0.05，左右0.1，target_pos不变 （对输入来说，cubeA_pos由static变move，target_pos不变）
obj: (rand_floats[:, 0] * 0.05 - 0.1，rand_floats[:, 1] * 0.1 - 0.1, 1.052)

-> [Push_new_move01_v2_after_move01_A](./isaacgymenvs/runs/Push_new_move01_v2_after_move01_A)

#### 物体在(-0.1, 0.0)前后0.05，左右0.2，target_pos不变 （对输入来说，cubeA_pos由static变move，target_pos不变）
obj: (rand_floats[:, 0] * 0.05 - 0.1，rand_floats[:, 1] * 0.2 - 0.0, 1.052)

-> [Push_new_move01_v3_after_v2_A](./isaacgymenvs/runs/Push_new_move01_v3_after_v2_A)


### 2. 改变target_pos

随机物体初始的rot (yaw)，根据初始化的物体朝向(yaw)决定target_pos在front edge / wall方向

yaw：1.571为正对front，0.0为正对墙，可认为<0.785为对墙，>0.785为对front

#### (1) rot1

物体在(-0.1, 0.0)前后0.05，左右0.2，yaw左右0.7( \\/ )（1.571 +- 0.7），

target_pos变为push_pos和物体pos连线与y=-0.28的交点 （对输入来说，cubeA_pos和target_pos都由static变move）

obj:
```python
quat = quat_from_euler_xyz(torch.ones_like(rand_floats[:, 3]) * -1.571, rand_floats[:, 4] * 0, torch.ones_like(rand_floats[:, 5]) * 1.571 + rand_floats[:, 5] * 0.7)
```

target_pos for front edge: 
    
    P0 < O0: t0 = O0 + |O0-P0||-0.28-O1|/|O1-P1|
    P0 > O0: t0 = O0 - |O0-P0||-0.28-O1|/|O1-P1|
    P0 = O0: t0 = O0
    即为t0 = O0 + (O0-P0)|-0.28-O1|/|O1-P1|

```python
# env_ids_small = env_ids[self.push_pos[env_ids, 1] < self._init_cubeA_state[env_ids, 1]]
# env_ids_large = env_ids[self.push_pos[env_ids, 1] > self._init_cubeA_state[env_ids, 1]]
# self.target_pos_w[env_ids, 1] = self._init_cubeA_state[env_ids, 1]
# self.target_pos_w[env_ids_small, 1] = self._init_cubeA_state[env_ids_small, 1] + torch.abs((self._init_cubeA_state[env_ids_small, 1] - self.push_pos[env_ids_small, 1]) * (self.target_pos_w[env_ids_small, 0] - self._init_cubeA_state[env_ids_small, 0]) / (self._init_cubeA_state[env_ids_small, 0] - self.push_pos[env_ids_small, 0]))# O0 + |O0 - P0||-0.28-O1|/|O1-P1|
# self.target_pos_w[env_ids_large, 1] = self._init_cubeA_state[env_ids_large, 1] - torch.abs((self._init_cubeA_state[env_ids_large, 1] - self.push_pos[env_ids_large, 1]) * (self.target_pos_w[env_ids_large, 0] - self._init_cubeA_state[env_ids_large, 0]) / (self._init_cubeA_state[env_ids_large, 0] - self.push_pos[env_ids_large, 0]))        # O0 - |O0 - P0||-0.28-O1|/|O1-P1|
self.target_pos_w[env_ids, 0] = - 0.28
self.target_pos_w[env_ids, 1] = self._init_cubeA_state[env_ids, 1] + (self._init_cubeA_state[env_ids, 1] - self.push_pos[env_ids, 1]) * torch.abs((self.target_pos_w[env_ids, 0] - self._init_cubeA_state[env_ids, 0]) / (self._init_cubeA_state[env_ids, 0] - self.push_pos[env_ids, 0]))
        
```
-> [Push_new_move01_rot07_after_v3_A](./isaacgymenvs/runs/Push_new_move01_rot07_after_v3_A)



#### (2) rot2

yaw为(1.0 ~ 2.0)∪(-0.4 ~ 0.4)

需判断是否对墙

target_pos for wall: 

    P1 < O1: t1 = O1 + |O1-P1||0.29-O0|/|O0-P0|
    P1 > O1: t1 = O1 - |O1-P1||0.29-O0|/|O0-P0|
    P1 = O1: t1 = O1
    即为t1 = O1 + (O1-P1)|0.29-O0|/|O0-P0|

```python
rand_int = torch.rand(1)
rand_front = rand_int > 0.3
if rand_front:      # 1.0 ~ 2.0
    yaw = torch.ones_like(rand_floats[:, 5]) * 1.5 + rand_floats[:, 5] * 0.5
else:               # -0.4 ~ 0.4
    yaw = rand_floats[:, 5] * 0.4
quat = quat_from_euler_xyz(torch.ones_like(rand_floats[:, 3]) * -1.571, rand_floats[:, 4] * 0, yaw)
# env_ids_small = env_ids[self.push_pos[env_ids, 1] < self._init_cubeA_state[env_ids, 1]]
# env_ids_large = env_ids[self.push_pos[env_ids, 1] > self._init_cubeA_state[env_ids, 1]]
if rand_front:
    self.target_pos_w[env_ids, 0] = - 0.28
    # self.target_pos_w[env_ids, 1] = self._init_cubeA_state[env_ids, 1]
    # self.target_pos_w[env_ids_small, 1] = self._init_cubeA_state[env_ids_small, 1] + torch.abs((self._init_cubeA_state[env_ids_small, 1] - self.push_pos[env_ids_small, 1]) * (self.target_pos_w[env_ids_small, 0] - self._init_cubeA_state[env_ids_small, 0]) / (self._init_cubeA_state[env_ids_small, 0] - self.push_pos[env_ids_small, 0]))
    # self.target_pos_w[env_ids_large, 1] = self._init_cubeA_state[env_ids_large, 1] - torch.abs((self._init_cubeA_state[env_ids_large, 1] - self.push_pos[env_ids_large, 1]) * (self.target_pos_w[env_ids_large, 0] - self._init_cubeA_state[env_ids_large, 0]) / (self._init_cubeA_state[env_ids_large, 0] - self.push_pos[env_ids_large, 0]))
    self.target_pos_w[env_ids, 1] = self._init_cubeA_state[env_ids, 1] + (self._init_cubeA_state[env_ids, 1] - self.push_pos[env_ids, 1]) * torch.abs((self.target_pos_w[env_ids, 0] - self._init_cubeA_state[env_ids, 0]) / (self._init_cubeA_state[env_ids, 0] - self.push_pos[env_ids, 0]))
        
else:
    self.target_pos_w[env_ids, 1] = 0.29
    # self.target_pos_w[env_ids, 0] = self._init_cubeA_state[env_ids, 0]
    # self.target_pos_w[env_ids_small, 0] = self._init_cubeA_state[env_ids_small, 0] - torch.abs((self._init_cubeA_state[env_ids_small, 0] - self.push_pos[env_ids_small, 0]) * (self.target_pos_w[env_ids_small, 1] - self._init_cubeA_state[env_ids_small, 1]) / (self._init_cubeA_state[env_ids_small, 1] - self.push_pos[env_ids_small, 1]))
    # self.target_pos_w[env_ids_large, 0] = self._init_cubeA_state[env_ids_large, 0] + torch.abs((self._init_cubeA_state[env_ids_large, 0] - self.push_pos[env_ids_large, 0]) * (self.target_pos_w[env_ids_large, 1] - self._init_cubeA_state[env_ids_large, 1]) / (self._init_cubeA_state[env_ids_large, 1] - self.push_pos[env_ids_large, 1]))
    self.target_pos_w[env_ids, 0] = self._init_cubeA_state[env_ids, 0] + (self._init_cubeA_state[env_ids, 0] - self.push_pos[env_ids, 0]) * torch.abs((self.target_pos_w[env_ids, 1] - self._init_cubeA_state[env_ids, 1]) / (self._init_cubeA_state[env_ids, 1] - self.push_pos[env_ids, 1]))
```

先(1.0 ~ 2.0)∪(0.0 ~ 0.4)
训不出来，改rand_front为mobj[1] > 0.1时往墙边推，其他往桌子边推
->
```python
self._init_cubeA_state[env_ids, 0] = rand_floats[:, 0] * 0.05 - 0.1
self._init_cubeA_state[env_ids, 1] = rand_floats[:, 1] * 0.2 - 0.0
if self.is_single_object:
    self._init_cubeA_state[env_ids, 2] = 1.052
else:
    self._init_cubeA_state[env_ids, 2] = self.obj_start_height_list[env_ids]

wall_idx = self._init_cubeA_state[env_ids, 1] > 0.1
env_ids_wall = env_ids[wall_idx]
# front: 1.0 ~ 2.0
yaw = torch.ones_like(rand_floats[:, 5]) * 1.5 + rand_floats[:, 5] * 0.5
# wall: 0.0 ~ 0.4
yaw[wall_idx] = torch.ones_like(rand_floats[wall_idx, 5]) * 0.2 + rand_floats[wall_idx, 5] * 0.2 
quat = quat_from_euler_xyz(torch.ones_like(rand_floats[:, 3]) * -1.571, rand_floats[:, 4] * 0, yaw)
self._init_cubeA_state[env_ids, 3] = quat[:, 0]
self._init_cubeA_state[env_ids, 4] = quat[:, 1]
self._init_cubeA_state[env_ids, 5] = quat[:, 2]
self._init_cubeA_state[env_ids, 6] = quat[:, 3]
self._init_cubeA_state[env_ids, 7:10] = 0
self._init_cubeA_state[env_ids, 10:13] = 0

self._cubeA_state[env_ids] = self._init_cubeA_state[env_ids].clone()

# Update target pos
#mtarget
self.push_pos[env_ids, :] = self._cubeA_state[env_ids, :3] + quat_apply(self._cubeA_state[env_ids, 3:7], to_torch([0, 0, 1], device=self.device).repeat(len(env_ids), 1) * -0.09)

# env_ids_small = env_ids[self.push_pos[env_ids, 1] < self._init_cubeA_state[env_ids, 1]]
# env_ids_large = env_ids[self.push_pos[env_ids, 1] > self._init_cubeA_state[env_ids, 1]]
# # front
# # P0 < O0: t0 = O0 + |O0-P0||-0.28-O1|/|O1-P1|
# # P0 > O0: t0 = O0 - |O0-P0||-0.28-O1|/|O1-P1|
# # P0 = O0: t0 = O0
# self.target_pos_w[env_ids, 0] = - 0.28
# self.target_pos_w[env_ids, 1] = self._init_cubeA_state[env_ids, 1]
# self.target_pos_w[env_ids_small, 1] = self._init_cubeA_state[env_ids_small, 1] + torch.abs((self._init_cubeA_state[env_ids_small, 1] - self.push_pos[env_ids_small, 1]) * (self.target_pos_w[env_ids_small, 0] - self._init_cubeA_state[env_ids_small, 0]) / (self._init_cubeA_state[env_ids_small, 0] - self.push_pos[env_ids_small, 0]))
# self.target_pos_w[env_ids_large, 1] = self._init_cubeA_state[env_ids_large, 1] - torch.abs((self._init_cubeA_state[env_ids_large, 1] - self.push_pos[env_ids_large, 1]) * (self.target_pos_w[env_ids_large, 0] - self._init_cubeA_state[env_ids_large, 0]) / (self._init_cubeA_state[env_ids_large, 0] - self.push_pos[env_ids_large, 0]))
# # wall
# # P1 < O1: t1 = O1 + |O1-P1||0.29-O0|/|O0-P0|
# # P1 > O1: t1 = O1 - |O1-P1||0.29-O0|/|O0-P0|
# # P1 = O1: t1 = O1
# env_ids_small_wall = env_ids[(self.push_pos[env_ids, 0] < self._init_cubeA_state[env_ids, 0]) & (self._init_cubeA_state[env_ids, 1] > 0.1)]
# env_ids_large_wall = env_ids[(self.push_pos[env_ids, 0] > self._init_cubeA_state[env_ids, 0]) & (self._init_cubeA_state[env_ids, 1] > 0.1)]
# self.target_pos_w[env_ids_wall, 1] = 0.29
# self.target_pos_w[env_ids_wall, 0] = self._init_cubeA_state[env_ids_wall, 0]
# self.target_pos_w[env_ids_small_wall, 0] = self._init_cubeA_state[env_ids_small_wall, 0] + torch.abs((self._init_cubeA_state[env_ids_small_wall, 0] - self.push_pos[env_ids_small_wall, 0]) * (self.target_pos_w[env_ids_small_wall, 1] - self._init_cubeA_state[env_ids_small_wall, 1]) / (self._init_cubeA_state[env_ids_small_wall, 1] - self.push_pos[env_ids_small_wall, 1]))
# self.target_pos_w[env_ids_large_wall, 0] = self._init_cubeA_state[env_ids_large_wall, 0] - torch.abs((self._init_cubeA_state[env_ids_large_wall, 0] - self.push_pos[env_ids_large_wall, 0]) * (self.target_pos_w[env_ids_large_wall, 1] - self._init_cubeA_state[env_ids_large_wall, 1]) / (self._init_cubeA_state[env_ids_large_wall, 1] - self.push_pos[env_ids_large_wall, 1]))

# front
# 都是 t0 = O0 + (O0-P0)|-0.28-O1|/|O1-P1|
self.target_pos_w[env_ids, 0] = - 0.28
self.target_pos_w[env_ids, 1] = self._init_cubeA_state[env_ids, 1] + (self._init_cubeA_state[env_ids, 1] - self.push_pos[env_ids, 1]) * torch.abs((self.target_pos_w[env_ids, 0] - self._init_cubeA_state[env_ids, 0]) / (self._init_cubeA_state[env_ids, 0] - self.push_pos[env_ids, 0]))
# wall
# 都是t1 = O1 + (O1-P1)|0.29-O0|/|O0-P0|
self.target_pos_w[env_ids_wall, 1] = 0.29
self.target_pos_w[env_ids_wall, 0] = self._init_cubeA_state[env_ids_wall, 0] + (self._init_cubeA_state[env_ids_wall, 0] - self.push_pos[env_ids_wall, 0]) * torch.abs((self.target_pos_w[env_ids_wall, 1] - self._init_cubeA_state[env_ids_wall, 1]) / (self._init_cubeA_state[env_ids_wall, 1] - self.push_pos[env_ids_wall, 1]))

self.target_pos_w[env_ids, 2] = self._init_cubeA_state[env_ids, 2]
```
[Push_new_copy2_rotv1.py](./isaacgymenvs/tasks/Push_new_copy2_rotv1.py)
-> [Push_new_move01_rotv1_after_rot07_A](./isaacgymenvs/runs/Push_new_move01_rotv1_after_rot07_A)


#### (3) rot3

细化front和wall的范围，进一步提高准确度

front：xy:(-0.15~-0.05, -0.2~0.0), rot_yaw:1.0~2.0 ；wall：xy:(-0.01~0.09, 0.13~0.17), rot_yaw:0.0

实践证明，要从yaw=1.57逐渐d过渡到yaw=0.0，否则整个机械臂会在遇到新的target_pos时不知所措

->1.57的部分对泛化到墙边没什么大作用；front: 1.0 ~ 2.0比1.2~1.8效果好，wall: 0.0比0.0~0.4效果好

->
```python
rand_int = torch.rand(1)
if rand_int <= 0.5:  # front
    self._init_cubeA_state[env_ids, 0] = rand_floats[:, 0] * 0.05 - 0.1
    self._init_cubeA_state[env_ids, 1] = rand_floats[:, 1] * 0.1 - 0.1
else:           # wall
    self._init_cubeA_state[env_ids, 0] = rand_floats[:, 0] * 0.05 + 0.04
    self._init_cubeA_state[env_ids, 1] = rand_floats[:, 1] * 0.02 + 0.15
if self.is_single_object:
    self._init_cubeA_state[env_ids, 2] = 1.052
else:
    self._init_cubeA_state[env_ids, 2] = self.obj_start_height_list[env_ids]

wall_idx = self._init_cubeA_state[env_ids, 1] > 0.1
env_ids_wall = env_ids[wall_idx]
# front: 1.0 ~ 2.0
yaw = torch.ones_like(rand_floats[:, 5]) * 1.5 + rand_floats[:, 5] * 0.5
# wall: 0.0 ~ 0.4
yaw[wall_idx] = torch.ones_like(rand_floats[wall_idx, 5]) * 0.0
quat = quat_from_euler_xyz(torch.ones_like(rand_floats[:, 3]) * -1.571, rand_floats[:, 4] * 0, yaw)
self._init_cubeA_state[env_ids, 3] = quat[:, 0]
self._init_cubeA_state[env_ids, 4] = quat[:, 1]
self._init_cubeA_state[env_ids, 5] = quat[:, 2]
self._init_cubeA_state[env_ids, 6] = quat[:, 3]
self._init_cubeA_state[env_ids, 7:10] = 0
self._init_cubeA_state[env_ids, 10:13] = 0

self._cubeA_state[env_ids] = self._init_cubeA_state[env_ids].clone()

# Update target pos
#mtarget
self.push_pos[env_ids, :] = self._cubeA_state[env_ids, :3] + quat_apply(self._cubeA_state[env_ids, 3:7], to_torch([0, 0, 1], device=self.device).repeat(len(env_ids), 1) * -0.09)

env_ids_small = env_ids[self.push_pos[env_ids, 1] < self._init_cubeA_state[env_ids, 1]]
env_ids_large = env_ids[self.push_pos[env_ids, 1] > self._init_cubeA_state[env_ids, 1]]
# front
# P0 < O0: t0 = O0 + |O0-P0||-0.28-O1|/|O1-P1|
# P0 > O0: t0 = O0 - |O0-P0||-0.28-O1|/|O1-P1|
# P0 = O0: t0 = O0
self.target_pos_w[env_ids, 0] = - 0.28
self.target_pos_w[env_ids, 1] = self._init_cubeA_state[env_ids, 1]
self.target_pos_w[env_ids_small, 1] = self._init_cubeA_state[env_ids_small, 1] + torch.abs((self._init_cubeA_state[env_ids_small, 1] - self.push_pos[env_ids_small, 1]) * (self.target_pos_w[env_ids_small, 0] - self._init_cubeA_state[env_ids_small, 0]) / (self._init_cubeA_state[env_ids_small, 0] - self.push_pos[env_ids_small, 0]))
self.target_pos_w[env_ids_large, 1] = self._init_cubeA_state[env_ids_large, 1] - torch.abs((self._init_cubeA_state[env_ids_large, 1] - self.push_pos[env_ids_large, 1]) * (self.target_pos_w[env_ids_large, 0] - self._init_cubeA_state[env_ids_large, 0]) / (self._init_cubeA_state[env_ids_large, 0] - self.push_pos[env_ids_large, 0]))
# wall
# P1 < O1: t1 = O1 + |O1-P1||0.29-O0|/|O0-P0|
# P1 > O1: t1 = O1 - |O1-P1||0.29-O0|/|O0-P0|
# P1 = O1: t1 = O1
env_ids_small_wall = env_ids[(self.push_pos[env_ids, 0] < self._init_cubeA_state[env_ids, 0]) & (self._init_cubeA_state[env_ids, 1] > 0.1)]
env_ids_large_wall = env_ids[(self.push_pos[env_ids, 0] > self._init_cubeA_state[env_ids, 0]) & (self._init_cubeA_state[env_ids, 1] > 0.1)]
self.target_pos_w[env_ids_wall, 1] = 0.29
self.target_pos_w[env_ids_wall, 0] = self._init_cubeA_state[env_ids_wall, 0]
self.target_pos_w[env_ids_small_wall, 0] = self._init_cubeA_state[env_ids_small_wall, 0] + torch.abs((self._init_cubeA_state[env_ids_small_wall, 0] - self.push_pos[env_ids_small_wall, 0]) * (self.target_pos_w[env_ids_small_wall, 1] - self._init_cubeA_state[env_ids_small_wall, 1]) / (self._init_cubeA_state[env_ids_small_wall, 1] - self.push_pos[env_ids_small_wall, 1]))
self.target_pos_w[env_ids_large_wall, 0] = self._init_cubeA_state[env_ids_large_wall, 0] - torch.abs((self._init_cubeA_state[env_ids_large_wall, 0] - self.push_pos[env_ids_large_wall, 0]) * (self.target_pos_w[env_ids_large_wall, 1] - self._init_cubeA_state[env_ids_large_wall, 1]) / (self._init_cubeA_state[env_ids_large_wall, 1] - self.push_pos[env_ids_large_wall, 1]))

self.target_pos_w[env_ids, 2] = self._init_cubeA_state[env_ids, 2]
```
-> [Push_new_move01_rotv2_after_rotv1_A](./isaacgymenvs/runs/Push_new_move01_rotv2_after_rotv1_A)

save as [Push_new_copy3_rotv2](./isaacgymenvs/tasks/Push_new_copy3_rotv2.py)

#### (4) rot4

front和wall都调为正常值 [Push_new_copy4_front+wall_final](./isaacgymenvs/tasks/Push_new_copy4_front+wall_final.py)

front：xy:(-0.15~-0.05, -0.2~0.0), rot_yaw:1.471~1.671 ；wall：xy:(-0.01~0.09, 0.07~0.17), rot_yaw:-0.1~0.1

-> [Push_new_move01_rotv3_after_rotv2_A](./isaacgymenvs/runs/Push_new_move01_rotv3_after_rotv2_A)


## front+right+left push

### 原思路：
#### (1) follow 前面front+right的(2) rot2
在原来只有大角度front和小角度wall的模型加入小角度left，在[Push_new_move01_rotv1_after_rot07_A](./isaacgymenvs/runs/Push_new_move01_rotv1_after_rot07_A)上微调(见mobj)  [Push_new_copy5_3direction.py](./isaacgymenvs/tasks/Push_new_copy5_3direction_rotv1_after_copy2.py)

-> [Push_new_move01_rotv2_3dirction_after_rotv1_A](./isaacgymenvs/runs/Push_new_move01_rotv2_3dirction_after_rotv1_A)

#### (2) follow (3) rot3
再[Push_new_copy6_3direction_rot2_after_copy5.py](./isaacgymenvs/tasks/Push_new_copy6_3direction_rot2_after_copy5.py)

接着[Push_new_move01_rotv2_3dirction_after_rotv1_A](./isaacgymenvs/runs/Push_new_move01_rotv2_3dirction_after_rotv1_A/nn/A_123000_rew_158.7999.pth)细调（follow (3) rot3）

-> 能推left但是从上方摩擦过去的，效果不好，舍

### 思路2
直接从[Push_new_move01_rotv3_after_rotv2_A](./isaacgymenvs/runs/Push_new_move01_rotv3_after_rotv2_A)加入小角度left微调

-> 学出用手背推left，可以接受


######################################################################################################


2024 10 13
PPO.yaml文件中
horizon_length: 8
minibatch_size: 4096
num_envs需要*8 >= 4096，否则会报错
因为8步更新一次，更新时所有环境采的数据加起来需要>=4096条

奖励函数中计算reset_buf：每个环境对应1(reset)/0(不reset)的列表
reset_buf传给reset_idx，找出reset_buf是1的环境索引进行reset
所以不能直接在mobj处直接设高为self.obj_start_height.repeat(len(env_ids)//len(self.obj_start_height)+1)[:len(env_ids)]
改为self.obj_start_height_list.append(self.obj_start_height[obj_i])，每个环境i都对应自己的一个self.obj_start_height_list[i]，即本环境中物体的起始高度


至于每个物体高度不同，仅靠目前的训练无法抓起物体（可能因为物体高度为隐含信息(2*states["cubeA_pos][:, 2]，不好学）
或许可以新学一个手的模型加在Wall/Edge模型后面，通过物体高度和中心点训练手的关节角度以抓起物体

##############################################################################################################33


## joint training
用小模块微调push:   [Push_copy20~22](./isaacgymenvs/tasks/Push_copy20_frontedge_jointtraining_v2.py)

    三方向push分别载入小模块，在movetp上微调（由于每个环境都要开相机，故只能开512个环境，minibatch_size调到2048）
    微调结果见表，效果都不如不微调

用push微调wall/edge: [Push_copy23~25](./isaacgymenvs/tasks/Push_copy23_record_for_wall_jointtraining.py)
1. 记录push结束的q和cubeA_pos/quat：3000条数据

    python train.py task=Ur5eInspirePush num_envs=512 test=True checkpoint=runs/final_model/Push_frontedge_movetp_after_move01_A_119000_rew_207.15948.pth
2. wall/edge读取push结束的q和cubeA_pos/quat作为初始状态，在final_model上微调

    -> 
    frontedge: 先在64obj上微调 -> [frontedge](./isaacgymenvs/runs/Edge_jointtraining_64obj_after_finaledge)，再在12obj上微调 -> [frontedge_12obj](./isaacgymenvs/runs/Edge_jointtraining_12obj_after_64obj)

    [leftedge](./isaacgymenvs/runs/Leftedge_jointtraining_64obj_after_finalleftedge)
    [wall](./isaacgymenvs/runs/Wall_jointtraining_64obj_after_finalwall)



# Combine
在/home/admin01/anaconda3/envs/prefetch/lib/python3.8/site-packages/rl_games/algos_torch/running_mean_std.py
def forward(self, input, denorm=False, mask=None):
        self.training = False######################################
        if self.training:
            if mask is not None:
                mean, var = torch_ext.get_mean_std_with_masks(input, mask)
            else:
                mean = input.mean(self.axis) # along channel axis
                var = input.var(self.axis)
            self.running_mean, self.running_var, self.count = self._update_mean_var_count_from_moments(self.running_mean, self.running_var, self.count, 
                                                    mean, var, input.size()[0] )
中强制让self.training=False
不知道为什么自己load模型会变成True

两个模型连起来（写死） -> [Combine_copy2_pushedge_obj1by1]
所有环境的obj一起reset





# train target_predict_model 小模块: 
1. PointCloud_front_edge.py PointCloud_left_edge PointCloud_wall -> 三个data.txt文件
#n3改demo数量（几02）
python train.py task=Ur5eCollectPointCloud num_envs=512 test=True
2. 删掉id: 1的29项  (改进版PointCloud_copy4-9不用)
3. [txt2hdf5_little_unit.py](./txt2hdf5_little_unit.py) -> hdf5文件  (改进版加normalize，最新版final加mask)
4. 送进robomimic
~/src/robomimic-master/robomimic$ python scripts/train.py --config exps/templates/bc.json --dataset ../little_unit_dataset.hdf5 
得模型bc_trained_models/



2025.2.10
## 新版
1. PointCloud_copy4/5/6 -> 三个data.txt文件
    
    python train.py task=Ur5eCollectPointCloud num_envs=345 test=True
    345个环境（69obj*5），test_num=2  -> 690*14step条数据，一条403行（1center_point + 400pointcloud + 1action + 1\n）
2. [txt2hdf5_little_unit.py](./txt2hdf5_little_unit.py) -> hdf5文件
    三边各取取500*14条
3. 送进robomimic
~/src/robomimic-master/robomimic$ python scripts/train.py --config exps/templates/bc.json --dataset ../little_unit_dataset.hdf5 
得模型bc_trained_models/date

normalize比不normalize的效果好一点（成功率高1-2%，TTE小），后面都用normalize的模型


## joint training
### 第一版：5obj作为测试集
front edge: [push_front](./isaacgymenvs/runs/Push_movetp_after_move01_v2_A/nn/A_119000_rew_207.15948.pth) + [front_edge](./isaacgymenvs/runs/Edge_move01_v3_after_v2_A/nn/A_97000_rew_524.90894.pth)

left edge: [push_left](./isaacgymenvs/runs/Push_left_movetp_v2_after_movetp_A/nn/A_115000_rew_180.40771.pth) + [left_edge](./isaacgymenvs/runs/LeftEdge_move01_after_move0_A/nn/A_21000_rew_635.97485.pth)

wall: [push_wall](./isaacgymenvs/runs/Push_wall_movetp_after_move01_A/nn/A_96000_rew_210.43793.pth) + [wall](./isaacgymenvs/runs/Wall_m400_move01_10cm2cm_after_move0_5cm_A/nn/A_24000_rew_613.0908.pth)


1. [Combine_copy11_record4_little_unit_joint_training](./isaacgymenvs/tasks/Combine_copy11_record4_little_unit_joint_training.py) -> 三个data.txt文件
    
    (eg.墙边：) python train.py task=Ur5eCombine num_envs=640 test=True checkpoint=runs/Push_wall_movetp_after_move01_A/nn/A_96000_rew_210.43793.pth
    
    (eg2.left edge：) python train.py task=Ur5eCombine num_envs=640 test=True checkpoint=runs/Push_left_movetp_v2_after_movetp_A/nn/A_115000_rew_180.40771.pth

    640个环境（64obj*10），test_num=10  -> 640*10条数据，一条4行（1center_point + 1pointcloud + 1action + 1\n）
    
    记下print出的每次成功的环境数a_b_c_d_e_f_g_h_i_j，即为数据总条数，用该数字重命名.txt文件（.txt文件行数=该数字*4用于验证）
2. [txt2hdf5_little_unit_jointtraining.py](./txt2hdf5_little_unit_jointtraining.py) -> hdf5文件
3. 送进robomimic
~/src/robomimic-master/robomimic$ python scripts/train.py --config exps/templates/bc.json --dataset home/admin01/src/IsaacGymEnvs/little_unit_joint_training/little_unit_jointtraining_dataset_normalized.hdf5 
得模型bc_trained_models/date

### 第二版：训练集64+12obj，测试集15obj
所有model用[final_model](./isaacgymenvs/runs/final_model)

1. [Combine_copy14_test_success_final.py](./isaacgymenvs/tasks/Combine_copy14_test_success_final.py)把self.little_unit_joint_training打开 -> 三个data.txt文件
   
    python train.py task=Ur5eCombine num_envs=760 test=True checkpoint=runs/final_model/Push_frontedge_movetp_after_move01_A_119000_rew_207.15948.pth



# foundationpose安装踩坑
(foundationpose) admin01@admin01-System-Product-Name:~/src/FoundationPose-main$ CMAKE_PREFIX_PATH=$CONDA_PREFIX/lib/python3.9/site-packages/pybind11/share/cmake/pybind11
(foundationpose) admin01@admin01-System-Product-Name:~/src/FoundationPose-main$ bash build_all_conda.sh报错如下：
-- The C compiler identification is GNU 9.4.0
-- The CXX compiler identification is GNU 9.4.0
-- Detecting C compiler ABI info
-- Detecting C compiler ABI info - done
-- Check for working C compiler: /usr/bin/cc - skipped
-- Detecting C compile features
-- Detecting C compile features - done
-- Detecting CXX compiler ABI info
-- Detecting CXX compiler ABI info - done
-- Check for working CXX compiler: /usr/bin/c++ - skipped
-- Detecting CXX compile features
-- Detecting CXX compile features - done
-- Found Boost: /usr/lib/x86_64-linux-gnu/cmake/Boost-1.71.0/BoostConfig.cmake (found version "1.71.0") found components: system program_options 
-- Found OpenMP_C: -fopenmp (found version "4.5") 
-- Found OpenMP_CXX: -fopenmp (found version "4.5") 
-- Found OpenMP: TRUE (found version "4.5")  
CMake Error at CMakeLists.txt:13 (find_package):
  By not providing "Findpybind11.cmake" in CMAKE_MODULE_PATH this project has
  asked CMake to find a package configuration file provided by "pybind11",
  but CMake did not find one.

  Could not find a package configuration file provided by "pybind11" with any
  of the following names:

    pybind11Config.cmake
    pybind11-config.cmake

  Add the installation prefix of "pybind11" to CMAKE_PREFIX_PATH or set
  "pybind11_DIR" to a directory containing one of the above files.  If
  "pybind11" provides a separate development package or SDK, be sure it has
  been installed.


-- Configuring incomplete, errors occurred!

即找不到pybind11包
打开build_all_conda.sh，一步一步运行，发现是在编译mycpp报的错
进入mycpp文件夹打开CmakeLists.txt
电脑中找到pybind11的位置，在find_package前面加进去：
set(pybind11_DIR /home/admin01/anaconda3/envs/foundationpose/lib/python3.9/site-packages/pybind11/share/cmake/pybind11)


之后的编译信息：（Eigen好像有点问题，但也编译到100%了，可能是警告？）
(foundationpose) admin01@admin01-System-Product-Name:~/src/FoundationPose-main$ bash build_all_conda.sh
-- The C compiler identification is GNU 9.4.0
-- The CXX compiler identification is GNU 9.4.0
-- Detecting C compiler ABI info
-- Detecting C compiler ABI info - done
-- Check for working C compiler: /usr/bin/cc - skipped
-- Detecting C compile features
-- Detecting C compile features - done
-- Detecting CXX compiler ABI info
-- Detecting CXX compiler ABI info - done
-- Check for working CXX compiler: /usr/bin/c++ - skipped
-- Detecting CXX compile features
-- Detecting CXX compile features - done
-- Found Boost: /usr/lib/x86_64-linux-gnu/cmake/Boost-1.71.0/BoostConfig.cmake (found version "1.71.0") found components: system program_options 
-- Found OpenMP_C: -fopenmp (found version "4.5") 
-- Found OpenMP_CXX: -fopenmp (found version "4.5") 
-- Found OpenMP: TRUE (found version "4.5")  
-- Found PythonInterp: /home/admin01/anaconda3/envs/foundationpose/bin/python (found suitable version "3.9.19", minimum required is "3.6") 
-- Found PythonLibs: /home/admin01/anaconda3/envs/foundationpose/lib/libpython3.9.so
-- Performing Test HAS_FLTO
-- Performing Test HAS_FLTO - Success
-- Found pybind11: /home/admin01/anaconda3/envs/foundationpose/lib/python3.9/site-packages/pybind11/include (found version "2.12.0")
-- Configuring done
-- Generating done
-- Build files have been written to: /home/admin01/src/FoundationPose-main/mycpp/build
[ 33%] Building CXX object CMakeFiles/mycpp.dir/src/app/pybind_api.cpp.o
[ 66%] Building CXX object CMakeFiles/mycpp.dir/src/Utils.cpp.o
/home/admin01/src/FoundationPose-main/mycpp/src/app/pybind_api.cpp: In function ‘vectorMatrix4f cluster_poses(float, float, const vectorMatrix4f&, const vectorMatrix4f&)’:
/home/admin01/src/FoundationPose-main/mycpp/src/app/pybind_api.cpp:26:38: warning: format ‘%d’ expects argument of type ‘int’, but argument 2 has type ‘std::vector<Eigen::Matrix<float, 4, 4>, Eigen::aligned_allocator<Eigen::Matrix<float, 4, 4> > >::size_type’ {aka ‘long unsigned int’} [-Wformat=]
   26 |   printf("num original candidates = %d\n",poses_in.size());
      |                                     ~^    ~~~~~~~~~~~~~~~
      |                                      |                 |
      |                                      int               std::vector<Eigen::Matrix<float, 4, 4>, Eigen::aligned_allocator<Eigen::Matrix<float, 4, 4> > >::size_type {aka long unsigned int}
      |                                     %ld
/home/admin01/src/FoundationPose-main/mycpp/src/app/pybind_api.cpp:66:42: warning: format ‘%d’ expects argument of type ‘int’, but argument 2 has type ‘std::vector<Eigen::Matrix<float, 4, 4>, Eigen::aligned_allocator<Eigen::Matrix<float, 4, 4> > >::size_type’ {aka ‘long unsigned int’} [-Wformat=]
   66 |   printf("num of pose after clustering: %d\n",poses_out.size());
      |                                         ~^    ~~~~~~~~~~~~~~~~
      |                                          |                  |
      |                                          int                std::vector<Eigen::Matrix<float, 4, 4>, Eigen::aligned_allocator<Eigen::Matrix<float, 4, 4> > >::size_type {aka long unsigned int}
      |                                         %ld
[100%] Linking CXX shared module mycpp.cpython-39-x86_64-linux-gnu.so
[100%] Built target mycpp








# replay

edgepush:  [Combine_copy5_record_singleobj]
edge:
xy: (+- 0.02 - 0.27, +- 0.15 - 0.2)
push: 
xy: (+- 0.1 - 0.1, +- 0.1 - 0.2)
push checkpoint=runs/Push_highertable_after_v2/nn/last_Push_ep_107000_rew_123.427956.pth
录得的轨迹是trace/trace_new_trace_new1中的一条 :-<
录了真机视频


wallpush:
wall:
quat = quat_from_euler_xyz(torch.ones_like(rand_floats[:, 3]) * -1.571, rand_floats[:, 4] * 0, rand_floats[:, 5] * 0.2)
xy: (+- 0.1 + 0.05, +- 0.02 + 0.27)
push: 
xy: (+- 0.05 + 0.04, +- 0.05 + 0.12)
push checkpoint=runs/Push_wall_staticobj/nn/A_4000_rew_124.02155.pth
wall模型不用highertable就不会碰到桌子，反而highertable之后再在原来高度的桌子上跑会挑不到物体

wall可以replay的模型from isaacgymenvs/runs/Wall_new_m300_move0_after_m300_A/nn/A_32000_rew_311.12335.pth
-> wall_success.pkl




# 训IL
Edge: 
python train.py task=Ur5eInspireEdge seed=22 num_envs=256 test=True checkpoint=runs/Edge_move01_v3_after_v2_A/nn/A_97000_rew_524.90894.pth
然后看最后输出的remove_list里有几个不是0，将个数填入txt2hdf5_new.py的fall_env_num=？，即删掉这几个环境的信息

v1  originWB: 原始版数据记录
v2  armB: cubeA_pos转为arm坐标系的值后记录，其他不变
v3  change_hbr(originWB_changehbr_cur): hand_base_rot转为和真机中的轴方向一致的值后记录，发现foundationpose可以直接转仿真中的世界坐标系，故cubeA_pos恢复为世界坐标系下originWB，其他不变：
hand_base_rot = self.states["hand_base_rot"]
rotate_for_align = to_torch([-0.707, 0, 0, 0.707], device=self.device).repeat(self.num_envs, 1)
hand_base_rot = quat_mul(hand_base_rot, rotate_for_align)
v4  final_originWB_changehbr_act: action改为self.actions（v1v2v3都是self.cur_targets），为final
v5  final_originWB_changehbr_cur: 记录final_originWB_changehbr_act的状态
v6  final_originWB_changehbr_rew: 记录final_originWB_changehbr_cur的reward
真机中得到的getActualTCPPose()的rx,ry,rz为旋转向量 
用test_new.py中的rotation_vector_to_euler()转成欧拉角再过transform_A2W()即可得和仿真中一样的结果，注意传入transform_A2W()的arm_base_quatf和仿真中的hand_base_quat的xy方向相反

训模型：
~/src/robomimic-master/robomimic$ python scripts/train.py --config config/default_templates/bc_transformer.json --dataset ../edge_dataset.hdf5 
得模型bc_transformer_trained_models/
查看模型效果：
tensorboard --logdir=/home/admin01/src/robomimic-master/bc_transformer_trained_models/test/20241123180935/logs/tb
打开浏览器输入http://localhost:6006/ 或直接点链接
看train/loss曲线趋于平稳即可用


# distill

## v1
用combine [Combine_copy16_record_push_4real](./isaacgymenvs/tasks/Combine_copy16_record_push_4real.py)

（桌子抬高1cm）

python train.py task=Ur5eCombine num_envs=256 test=True checkpoint=runs/final_model/Push_frontedge_movetp_after_move01_A_119000_rew_207.15948.pth
256个环境录10遍，同时保存视频  -> [push_frontedge_2560.txt](./push_record_for_real_0223/frontedge/push_frontedge_2560.txt)

再用[txt2hdf5_push](./isaacgymenvs/txt2hdf5_push.py)转为hdf5（2000个demo）

leftedge、wall同理（wall录20遍->5120）

## v2
（桌子抬高2cm）

+2cm桌子导致：frontedge的push几乎没有能推到 x<-0.26 的；edge几乎每次都蹭到物体（虽然有较高成功率）
1. 用[Push_copy26_frontedge_highertable2cm](./isaacgymenvs/tasks/Push_copy26_frontedge_highertable2cm_change_reward_after_finalmodel.py)，桌子升高2cm在finalmodel上微调，改了点reward保证push完的物体rot几乎不变，来规避掉一些rot差很多但cubeA_pos确实和tp很接近/edge容易撞到物体的情况
    
    -> [Push_frontedge_table2cm_after_finalmodel](./isaacgymenvs/runs/Push_frontedge_table2cm_after_finalmodel)
    
    先试试distill，如果不行（edge会撞掉物体）再用+2cm桌子微调一下edge 



## wall

用臂对面的相机（之前相机在挑的时候臂的关节把相机挡死，框跟着臂动）
foundationpose开：[test_littleunit_camera.py](/home/admin01/src/FoundationPose-main/test_littleunit_camera.py)


#### 立顿lipton
1. [Wall4real_copy9_lipton.py](./isaacgymenvs/tasks/Wall4real_copy9_lipton.py)收数据
用模型：runs/Wall_new_m300_move01_after_move0_A/nn/A_35000_rew_248.87558.pth，得txt
2. 转hdf5：[txt2hdf5_distill_whole.py](./isaacgymenvs/txt2hdf5_distill_whole.py)，得[hdf5](./isaacgymenvs/push_record_for_real_0316/wall_fri0505_env0/wall_1000_from_3679.hdf5)
3. distill得[model](/home/admin01/src/ur10e_control_files/real_distill/wall_11_0317_1000_from_3679_rot)
4. run [real_distill_wall_lidun.py](/home/admin01/src/ur10e_control_files/real_distill_wall_lidun.py)
5. 扒拉到斜着，再搞起来[grasp](/home/admin01/src/ur10e_control_files/controller_arctic_grasp_wall_lidun.py)

#### 火鸡面huojimian
之前foundationpose中给的mesh不准，重新建了一个mesh
self.mesh = trimesh.load("/home/admin01/src/FoundationPose-main/object/huojimian1.obj")
[hdf5](./isaacgymenvs/push_record_for_real_0316/wall_fri0505_env0/wall_1000_from_3679.hdf5)
distill(不加rot)得[model](/home/admin01/src/ur10e_control_files/real_distill/wall_11_0317_1000_from_3679)
run [real_distill_wall_huojimian.py](/home/admin01/src/ur10e_control_files/real_distill_wall_huojimian.py)

#### paperbox
paperbox

#### bag
cube

#### 牛肉面
niuroumian




## frontedge

[policy](/home/admin01/src/ur10e_control_files/real_distill_frontedge_combine_{obj}.py)
[grasp](/home/admin01/src/ur10e_control_files/controller_arctic_grasp.py)

#### longkoufensi
longxumian

#### kekebei
cube_paperbox

#### pizzabox
pizzabox

#### bag
bag_new

#### plate
plate_new


## leftedge

#### niuroumian
niuroumian


# PS
urdf中
rpy: r红p绿y蓝，顺序rpy






# 成功率
## 原始box (64个，成功率为64个环境每个跑100次的平均)
### 小模块+原push+edge+原box: (64个box)
av: 0.7825

### 指定target_pos+原push+edge+原box: (64个box)
av: 0.9756

### 指定target_pos+re_push+edge+原box: (64个box)
av: 0.9108

### push
```
python train.py task=Ur5eSuccess num_envs=64 test=True checkpoint=runs/Push_move01_v2_after_move01_A/nn/A_105000_rew_200.10312.pth
```
```python
self._init_cubeA_state[env_ids, 0] = rand_floats[:, 0] * 0.07 - 0.13
self._init_cubeA_state[env_ids, 1] = rand_floats[:, 1] * 0.1 - 0.2
```
#### Push_move01_v2_after_move01_A/nn/A_105000_rew_200.10312.pth:
av: 0.9947

Push_move01_v2_after_move01_A/nn/B_125000_rew_213.10822.pth: 
~0.96（not so good as A）

### push+little_unit
av: 0.7767

因push是由做垂线的固定target_pos训出，加上小模块后小模块预测的不准就会导致push policy不知所措，故在push_v2上移动target_pos:

target_pos_y : +-0.08
-> [change1_targetpos_after_v2](./isaacgymenvs/runs/Push_change1_targetpos_after_v2)
指定垂直target_pos：
av: 0.9639

加小模块：
av: 0.7709    （比之前0.7767还低）

target_pos_x: +- 0.02      target_pos_y: +-0.1
-> [change2_targetpos_after_change1](./isaacgymenvs/runs/Push_change2_targetpos_after_change1)


### edge
```
python train.py task=Ur5eSuccess num_envs=64 test=True checkpoint=runs/Edge_move01_v3_after_v2_A/nn/A_97000_rew_524.90894.pth 
```
```python
self._init_cubeA_state[env_ids, 0] = rand_floats[:, 0] * 0.02 - 0.27
self._init_cubeA_state[env_ids, 1] = rand_floats[:, 1] * 0.1 - 0.2
```
#### Edge_move01_v3_after_v2_A/nn/A_97000_rew_524.90894.pth: 
av: 0.9886

#### Edge_move01_v2_after_move01_72000/nn/A_85000_rew_515.40356.pth:
av: 0.9934

## multi_objs



## 2025.1.5

challenge（contribution）
环境泛化（可只用小红块）
多个方向（小模块决定哪边更近），可训很多个方向的模型，用IL实现统一；
桌子、墙位置
物体泛化
划分训练、测试集

用push的最终状态作为wall的初始状态训wall，或许可以实现push完不用回到原位再wall

跑baseline：文轩


论文：
Ungraspable, Diff, preafford
Dexterous Functional Pre-Grasp Manipulation with Diffusion Policy

Contribution:
1. Novel pre dex-grasp framework, two stage
2. transition module for stage chaining, or external environment justification
3. Curriculum training reward
4. Generalization for objects with different categories, shapes, weights, and sizes, external environment change
5. Sim and real-world experiment
6. Domain randomization for sim2real(method)

Experiment:
1. Dexterous hand is better than gripper in this pre grasp task?()
2. Transition module validation (ablation study, rule-based transition)
3. Two stage policy vs end-to-end policy(end-to-end policy训练难点以及效果，two stage policy优势在于好训以及每个阶段的policy能够泛化到更多类型的物体上)
4. Curriculum training reward (ablation study, 效率低)
5. generalizability（表，图，仿真成功率，baseline）
6. baseline（ungraspable(end to end method)，preafford（cv method)）
7. Realworld experiment（墙边，更多物体的实验）





# 真机
测相机外参是否准确（相机是否被移动）
同时开：Edge_digital_twin.py
~/src/FoundationPose-main$ python realsense_image_module_test.py



# multi_objs
multi_objs_turn中：
```python
self.obj_start_height = to_torch([1.034, 1.042, 1.064, 1.049, 1.037, 1.039, 1.04, 1.067, 1.068, 1.042, 1.065, 1.06, 1.053, 1.057], device=self.device)
#                    bucket1.09, keyboard scissor fishcan book ipad laptop pizzabox cap puddingbox plate crackerbox policecap , 1.067cowboycap  , 1.069cleanser  bag  vcr  , 1.076beanie  , 1.043tablet
```






# 桌子
## real
```
    front edge:               -0.25 <-----> 0.15
    wall:                                       0.17 <-> 0.19
    left edge:      -0.29 <-> -0.25
                  -0.3                                        0.29
            -0.286  +———————————————————————————————————————————|———————————+
                    |                 -0.29                     |
        -0.25       |                    |  front edge          |
left edge  |        |                 -0.254                    |
 & wall    |        |                                           |
        -0.11       |                                           |
                    +                                           |
```
## sim
```
    front edge:-0.35 <---------------> -0.05
    wall:                                                0.25 <-> 0.29
    left edge:          -0.29 <-> -0.25
                      -0.3                                        0.29
                  -0.3  +———————————————————————————————————————————|———————————+
                        |                 -0.29                     |
        -0.25           |                    |  front edge          |
left       |            |                 -0.25                     |   -0.08
edge       |            |                                           |      |    wall
        -0.11           |                                           |      |
                        +                                           |    0.12

push: 
    front edge: (-0.1, -0.2) +- 0.1
```




# 目前foundationpose外参矩阵：
tx = 0.15778811928296516
ty = -0.00610679285232868
tz = 0.6439309561984555
qx = -0.28 #-0.256#-0.29760449636205316#
qy = -0.39#-0.659#-0.5856054372356527#
qz = -0.85 #-0.659#-0.6322685424517291#
qw = 0.21



1:Push_new_copy6_3direction_rot2_after_copy5.py接着checkpoint=runs/Push_new_move01_rotv2_3dirction_after_rotv1_A/nn/A_123000_rew_158.7999.pth
2:在checkpoint=runs/Push_new_move01_rotv3_after_rotv2_A/nn/A_120000_rew_177.73831.pth上直接微调left edge方向















easy_handeye手眼标定
https://blog.csdn.net/qq_45419343/article/details/140297313
launch文件：/home/admin01/catkin_ws/src/easy_handeye/easy_handeye/launch/rm_calibrate_eye_to_hand_realsense.launch











# baseline

fixed hand
直接跑combine臂会不知所措
在Wall_moverot_after_m400_move01_A/nn/A_63000_rew_621.6273.pth接着调调不出来

从头开训，训出的policy类似真机wall的姿势，可惜reward设计让它立不起来只能悬在半空
![alt text](isaacgymenvs/recorded_frames/2025-03-20_23-55-25/frame_11901.png)

->
（如果用真机policy的reward说不定可以: lift_height=1.15 -> 1.22）

调整手指角度，训一个1.15，一个1.22，晚上回去看哪个动作好，用哪个接着 -> m300 -> move0 -> move01 -> moverot







#











