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

state0 = np.array([[1], [0]], dtype=complex)
state1 = np.array([[0], [1]],  dtype=complex)

state00 = np.kron(state0, state0)
state11 = np.kron(state1, state1)
pi = (1 / np.sqrt(2)) * (state00 + np.exp(1j * np.pi / 4) * state11) #the resourcefull state pi/4

sigma= create_stab()

tol=1e-8

def R(p,rho):
    rho= p* pi@pi.T.conj()+(1 - p)* rho#let's build a mixture, dipending on p, of a state with the state pi/4
    return compute_robustness(rho)-tol #we need to make the function, negative in order to make the algorithm work, then be aware that we are actually finding the point where R= tol we cannot go smaller then 1e-8 for numerics
    


for i in range (60):
    p_crit = brentq(R, 0.0, 1.0, xtol=1e-8,args=(sigma[i],))
    print('σ[',i,'] =', p_crit)   #finds the p for which R=0




