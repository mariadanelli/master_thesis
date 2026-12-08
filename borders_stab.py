from scipy.optimize import brentq
from rob_joint_SDP import compute_robustness
from stab_2qubit import create_stab
import cvxpy as cp
import numpy as np
from sympy.physics.matrices import msigma
from qiskit.quantum_info import Pauli, SparsePauliOp, Clifford
import math
from scipy.linalg import null_space
from fractions import Fraction
from p_crit_SDP import find_p_crit_sdp

state0 = np.array([[1], [0]], dtype=complex)
state1 = np.array([[0], [1]],  dtype=complex)

state00 = np.kron(state0, state0)
state11 = np.kron(state1, state1)
state01= np.kron(state0,state1)
state10= np.kron(state1, state0)



sigma= create_stab() #list of the 60 stabilizers


def pi(theta):
    pi = (1 / np.sqrt(2)) * (state01 + np.exp(1j * theta) * state10)  #defining the family of resourceful states depending on theta, a overlap of 01 and 10
    return pi@pi.conj().T

a= np.array([36,39,45,46])
theta= np.linspace(0,2*np.pi,60,endpoint=False)

with open("borders_stab.txt", "w") as f:   #saving the results of p_crit for the stabilizers 36,39,45,46 that need a different direction to show they are on the border (the one defined by the state pi(theta above))
    for i in a:
        for j in range (60):
            
            p_crit = find_p_crit_sdp(pi(theta[j]), sigma[i], sigma)
            print('σ[',i,'], theta[',j,'] =', p_crit)  
            f.write(f"sgma {i}, theta['{j}'] =': p_crit = {p_crit}\n")

            f.flush()






