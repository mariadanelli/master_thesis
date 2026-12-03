from scipy.optimize import brentq, minimize_scalar
from rob_joint_SDP import compute_robustness
from stab_2qubit import create_stab
import cvxpy as cp
import numpy as np
from sympy.physics.matrices import msigma
from qiskit.quantum_info import Pauli, SparsePauliOp, Clifford
import math
from scipy.linalg import null_space
from fractions import Fraction
#let's define some states that are going to be useful
state0 = np.array([[1], [0]], dtype=complex)
state1 = np.array([[0], [1]],  dtype=complex)

state00 = np.kron(state0, state0)
state11 = np.kron(state1, state1)
state01 = np.kron(state0, state1)

pi = (1 / np.sqrt(2)) * (state00 + np.exp(1j * np.pi / 4) * state11) #the resourcefull state pi/4

beta = 0.5 * np.arccos(1 / np.sqrt(3))
stateT = np.cos(beta) * state0 + np.exp(1j * np.pi / 4) * np.sin(beta) * state1 #magic state T

stateh = (1 / np.sqrt(2)) * (state0 + np.exp(1j * np.pi / 4) * state1) #magic state H

stateTT= np.kron(stateT, stateT)
statehh= np.kron(stateh, stateh)
phimeno= 1/np.sqrt(2) * (state00-state11)
phipiu= 1/np.sqrt(2) * (state00+state11)

lambda_= 0.4

wern= lambda_* phimeno@phimeno.conj().T +(1-lambda_)/4*np.eye(4) #werner state

sigma= create_stab()

q=0.2
noise = q * (stateTT @ stateTT.conj().T) + (1 - q) * np.eye(4) / 4

tol=1e-8

def R(p,noise):
    rho= p* pi@pi.T.conj()+(1 - p)* noise
    #let's build a mixture, dipending on p, of a state with the state pi/4
    return compute_robustness(rho)-tol #we need to make the function, negative in order to make the algorithm work, then be aware that we are actually finding the point where R= tol we cannot go smaller then 1e-8 for numerics
    

p_crit = brentq(R, 0.0, 1.0, xtol=1e-8,args=(wern,))
print('p critical =', p_crit)   




