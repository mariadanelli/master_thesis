from scipy.stats import rv_continuous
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
theta=np.pi/4
pi = (1 / np.sqrt(2)) * (state00 + np.exp(1j *theta) * state11) #the resourcefull state pi/4

class sin_prob_dist(rv_continuous): #inherits the methods of the standard class "rv_continuous"
    def _pdf(self, theta):
        # The 0.5 is so that the distribution is normalized
        return 0.5 * np.sin(theta)

# Samples of theta from between 0 and pi
sin_sampler = sin_prob_dist(a=0, b=np.pi)

def U(phi, theta, omega): #function that returns a unitary matrix, given the three parameters phi, theta and omega
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    
    u00 = np.exp(-1j * (phi + omega) / 2) * c
    u01 = -np.exp(1j * (phi - omega) / 2) * s
    u10 = np.exp(-1j * (phi - omega) / 2) * s
    u11 = np.exp(1j * (phi + omega) / 2) * c
    
    return np.array([
        [u00, u01],
        [u10, u11]
    ], dtype=complex)


def haar_random_unitary():
    phi, omega = 2 * np.pi * np.random.uniform(size=2) # Sample phi and omega as normal
    theta = sin_sampler.rvs(size=1)[0]  # Sample theta from our new distribution
    k=U(phi,theta,omega)
    return k



l=10**5

sep= np.zeros((l, 4,4),dtype=complex) #here we will store the l separable states, each one is a 4x4 matrix

for i in range (l):
    psi= haar_random_unitary()@state0

    phi= haar_random_unitary()@state0

    xi= np.kron(psi,phi) #two qubit separable state is just the tensor product of the single qubits
    sep[i]= xi@xi.T.conj() 


tol=1e-7

sigma= create_stab()    #list of 60 stabilizers


with open("risultati_p_crit.txt", "w") as f: #calculate and save p_critical
    for i in range(l):
        res = find_p_crit_sdp(pi, sep[i], sigma)
        print('sep', i, "p_crit", res)
        f.write(f"sep {i} p_crit {res}\n")
    
            
