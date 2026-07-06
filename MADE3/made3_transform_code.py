import numpy as np
import math

deg = 65
rad = math.radians(deg)

angle_input=[200,300,200,0] #输入，分别为底盘电机输入，和1，2，3关节电机的输入

theta_0=math.radians(angle_input[0]*0.24)
theta_1=math.radians(angle_input[1]*0.24)
theta_2=math.radians(angle_input[2]*0.24)
theta_3=math.radians(angle_input[3]*0.24)

L1=13
L2=10

R0=np.array([
    [1,0,0],
    [0,1,0],
    [0,0,1]
])

R1=np.array([
    [-math.sin(theta_0),math.cos(theta_0),0],
    [0,0,-1],
    [-math.cos(theta_0),-math.sin(theta_0),0],
])

R2=np.array([
    [math.cos(theta_1),-math.sin(theta_1),0],
    [math.sin(theta_1),math.cos(theta_1),0],
    [0,0,1]
])

R3=np.array([
    [math.cos(theta_2+rad),-math.sin(theta_2+rad),0],
    [math.sin(theta_2+rad),math.cos(theta_2+rad),0],
    [0,0,1]
])

R4=np.array([
    [math.cos(theta_3),-math.sin(theta_3),0],
    [math.sin(theta_3),math.cos(theta_3),0],
    [0,0,1]
])

p_x=L1*math.cos(theta_0+theta_1)+L2*math.cos(theta_0+theta_1+theta_2)
p_z=L1*math.sin(theta_0+theta_1)+L2*math.sin(theta_0+theta_1+theta_2)
p_y=0.0

P=np.array([
    [p_x,p_y,p_z],
])

R=R0@R1@R2@R3@R4
print(R)  #输出机械臂末端相对于底盘电机的角度变换
print(P)  #输出位移变换,单位：厘米