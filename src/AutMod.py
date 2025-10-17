import os,sys,copy
import time

# setting up the project environment
PROJECT_ROOT = os.environ['MNTR_BB_ROOT_DIR']

sys.path.append(PROJECT_ROOT)
# import framework components
from Parameters import *          # parameters (logging, uncertainty)
from lib.GenLog import *         # log generation with probability-based sampling
from lib.TrajValidity import *   # check if trajectories are valid w.r.t. logs
from lib.TrajSafety import *     # check if trajectories violate safety constraints
from lib.JFBF import *           # jeffries Bayes Factor for statistical testing
# import visualization and numerical libraries
import numpy as np
import matplotlib.pyplot as plt
import mpl_toolkits.mplot3d.art3d as art3d
import random

class AutMod:
# this module implements a new continuous dynamical system
# it demonstrates statistical safety monitoring
# by using sparse, noisy logs with probabilistic guarantees.

    def getNextState(state):
        # get the next state of the system
        dt = DT  # time step from Parameters.py
        ep = DELTA_STATE   # environmental uncertainty from Parameters.py
        
        x_cur = copy.copy(state[0]) # current x position
        y_cur = copy.copy(state[1]) # current y position
        
        x_cur += random.uniform(-ep, ep) # add environmental uncertainty(noise) to x position
        y_cur += random.uniform(-ep, ep) # add environmental uncertainty(noise) to y position
        # apply AutMod nonlinear dynamics
        x_next = x_cur + dt * (-x_cur + y_cur + 0.5 * x_cur * y_cur) 
        y_next = y_cur + dt * (-2 * y_cur + x_cur * x_cur)
        
        nextState = (x_next, y_next)
        #  basicly it takes the current state and add noise(environmental uncertainty) to it
        # and then applies the AutMod nonlinear dynamics to get the next state
        return nextState
    
    def getTraj(initState, T):
    # generate a complete trajectory from initial states
        traj = [] # to store the trajectories for each time step
        state = copy.copy(initState)
        for t in range(T):
            traj.append(state) # add the current state to the trajectory
            nextState = AutMod.getNextState(state) # get the next state
            state = copy.copy(nextState) # update the state for the next iteration
        # return the complete trajectory list
        return traj
    
    def getRandomTrajs(initSet, T, K):
        #  generates k number of trajectories from the initial set
        trajs = []
        for i in range(K):
            # generate a random initial state from the initial set
            x_init_rand = random.uniform(initSet[0][0], initSet[0][1])
            y_init_rand = random.uniform(initSet[1][0], initSet[1][1])
            # generate a trajectory from the initial state
            traj = AutMod.getTraj((x_init_rand, y_init_rand), T)
            trajs.append(traj)
        # return the list of trajectories
        return trajs
    
    # argument: list of trajectories, list of log uncertainty regions,boolean to save the plot,name of the plot to be saved
    def vizTrajs(trajs, logUn=None, save=False, name="Untitled"):
        # plot the trajectories in 3D with time on the z-axis
        ax = plt.axes(projection='3d')
        ax.set_xlabel('x', fontsize=20, fontweight='bold')
        ax.set_ylabel('y', fontsize=20, fontweight='bold')
        ax.set_zlabel('time', fontsize=8, fontweight='bold')
        
        if logUn != None:
            for lg in logUn:
                wd = abs(lg[0][0][1] - lg[0][0][0])
                ht = abs(lg[0][1][1] - lg[0][1][0])
                p = plt.Rectangle((lg[0][0][0], lg[0][1][0]), wd, ht, 
                                facecolor='none', edgecolor='black', linewidth=0.4, alpha=0.5)
                ax.add_patch(p)
                art3d.pathpatch_2d_to_3d(p, z=lg[1], zdir="z")
        
        for traj in trajs:
            x = [p[0] for p in traj] # extract the x coordinates
            y = [p[1] for p in traj] # extract the y coordinates 
            t = list(range(0, len(traj))) # extract the time steps
            ax.plot3D(x, y, t) # plot the trajectory in 3D
        
        if save:
            plt.savefig(name + ".png", format="png", bbox_inches="tight", dpi=300)
        else:
            plt.show()
        plt.clf()
    
    def showBehavior(initSet, T):
        print("Plotting Behavior")
        # show random trajectories from the initial set
        trajsL = AutMod.getRandomTrajs(initSet, T, 10) # generate 10 random trajectories from the initial set
        AutMod.vizTrajs(trajsL, save=True, name="AutModBehavior") # plot the trajectories
    
    def genLogAndMonitor(initSet, T, unsafe, state, op):
        # monitoring pipeline: generates log and performs safety monitoring

        print("Generating Log and Monitoring")
        # generate a random trajectory from the initial set
        trajsL = AutMod.getRandomTrajs(initSet, T, 1)
        
        logger = GenLog(trajsL[0]) # generate a log from the trajectory
        logUn = logger.genLog()[0] # get the log uncertainty regions
        # check if the trajectory is safe
        result = AutMod.checkSafety(initSet, T, unsafe, state, op) 
        # visualize resutlks (trajectories and log uncertainty regions)
        AutMod.vizTrajs(trajsL, logUn, save=True, name=f"AutModMonitoring_Constraint{state}_{op}_{unsafe}")
        
        return result
    
    def showLogGeneration(initSet, T):
        # show log generation process with uncertainty regions
        print("Generating Log with Uncertainty Regions")
        trajsL = AutMod.getRandomTrajs(initSet, T, 1)
        logger = GenLog(trajsL[0])
        logUn = logger.genLog()[0]
        AutMod.vizTrajs(trajsL, logUn, save=True, name="AutModLogGeneration")
        return logUn
    
    def checkSafety(initSet, T, unsafe, state, op):
        # perfrom statistical safety monitoring
        print("Checking Safety")
        
        # generate a random trajectory from the initial set
        trajsL = AutMod.getRandomTrajs(initSet, T, 1)
        logger = GenLog(trajsL[0])
        logUn = logger.genLog()[0]
        # number of samples needed for statistical safety monitoring
        K = 100
        print(f"Need to check {K} valid trajectories")
        
        valTrajObj = TrajValidity(logUn)
        safeTrajObj = TrajSafety([state, op, unsafe])
        # initialize monitoring objects
        valTrajs = [] # to store the valid trajectories
        safeTrajs = [] # to store the safe trajectories
        unsafeTrajs = [] # to store the unsafe trajectories
        
        totalTrajs = 0 # count of total trajectories generated
        startTime = time.time() # start time of the monitoring
        # generate valid trajectories unitll we have enough trajectories samples
        while len(valTrajs) <= K:
            trajs = AutMod.getRandomTrajs(logUn[0][0], T, 100)
        # check which trajectories are valid (pass through all logged regions)
            valTrajsIt, inValTrajsIt = valTrajObj.getValTrajs(trajs)
            valTrajs = valTrajs + valTrajsIt
            
            (safeTrajs, unsafeTrajs) = safeTrajObj.getSafeUnsafeTrajs(valTrajsIt)
            # (deal breaker): if we find unsafe trajectories, return counter example immediately
            if len(unsafeTrajs) > 0:
                print(f"Time Taken: {time.time() - startTime}")
                print(f"Safety: False")
                print(f"[Trajs] Safe, Unsafe: {len(safeTrajs)} {len(unsafeTrajs)}")
                return ("unsafe", unsafeTrajs[0])
            
            totalTrajs += 100
            if totalTrajs % 1000 == 0:
                print(f"{totalTrajs} {len(valTrajs)}")
            
            if len(valTrajs) >= K:
                break
        # all K trajectories were safe, return probabilistic-safe conclusion
        print(f"Time Taken: {time.time() - startTime}")
        print(f"Safety: True")
        print(f"[Trajs] Safe, Unsafe: {len(safeTrajs)} {len(unsafeTrajs)}")
        # to count the number of safe and unsafe regions in the log
        log_safe_count = 0
        log_unsafe_count = 0
        for lg in logUn:
            region = lg[0] # uncertainty region
            if state == 0: # x state
                if op == 'le':
                    if region[0][0] <= unsafe:
                        log_unsafe_count += 1
                    else:
                        log_safe_count += 1
            elif state == 1: # y state
                if op == 'ge':
                    if region[1][1] >= unsafe:
                        log_unsafe_count += 1
                    else:
                        log_safe_count += 1
        
        print(f"[Log] Safe, Unsafe: {log_safe_count} {log_unsafe_count}")
        print(f"Total Trajectories Generated: {totalTrajs} ; Valid Trajectories: {len(valTrajs)}")
        
        return "probabilistic-safe"

if __name__ == "__main__":
    # AutMod Model Experiments to test the safety of the system
    x_init = 0.3 # initial x position
    y_init = 0.7 # initial y position
    T = 2000 # trajectory length (number of time steps)
    initState = (x_init, y_init) # initial state
    initSet = ([0.2, 0.8], [0.2, 0.8]) # initial set: x belongs to [0.2,0.8], y belongs to [0.2,0.8]
    
    unsafe1 = -1.0 # safety constraint 1: x-coordinate safety
    state1 = 0 # x state
    op1 = 'le'# operator: x <= -1.0 is unsafe
    
    unsafe2 = 2.0 # Safety constraint 2: y-coordinate safety
    state2 = 1
    op2 = 'ge'
    
    print("=== AutMod Model Experiments ===")
    # show system behavior (3D trajectory plot)
    AutMod.showBehavior(initSet, T)
    
    # show log generation process
    print("\n=== Log Generation Process ===")
    logUn = AutMod.showLogGeneration(initSet, T)
    
    # safety monitoring with constraint 1
    print("\n=== Safety Constraint 1: x >= -1.0 ===")
    result1 = AutMod.genLogAndMonitor(initSet, T, unsafe1, state1, op1)
    # safety monitoring with constraint 2
    print("\n=== Safety Constraint 2: y <= 2.0 ===")
    result2 = AutMod.genLogAndMonitor(initSet, T, unsafe2, state2, op2)
    
    print(f"\nFinal Results:")
    print(f"Constraint 1 (x >= -1.0): {result1}")
    print(f"Constraint 2 (y <= 2.0): {result2}")
