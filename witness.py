import numpy as np
import cvxpy as cp
from sympy.physics.matrices import msigma
from qiskit.quantum_info import Pauli, SparsePauliOp, Clifford
import math
from functools import reduce
from fractions import Fraction
from scipy.linalg import null_space
from stab_2qubit import create_stab
from scipy.stats import rv_continuous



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



l=10**2

sep= np.zeros((l, 4,4),dtype=complex) #here we will store the l separable states, each one is a 4x4 matrix

for i in range (l):
    psi= haar_random_unitary()@state0

    phi= haar_random_unitary()@state0

    xi= np.kron(psi,phi) #two qubit separable state is just the tensor product of the single qubits
    sep[i]= xi@xi.T.conj() 


Z = Pauli('Z').to_matrix()
X = Pauli('X').to_matrix()
Y = Pauli('Y').to_matrix()
I = np.eye(2, dtype=complex)

single_paulis = [I, X, Y, Z]
P_list = [np.kron(p1, p2) for p1 in single_paulis for p2 in single_paulis]
P = np.array(P_list) 

sigma= create_stab()
w = np.random.dirichlet(np.ones(60))

sigma_flat = np.reshape(sigma, (60, 16))
stab_combination = np.reshape(w @ sigma_flat, (4, 4), order='C')
p=0.7
sep = p* sep+ (1-p)*np.eye(4)/4
state00 = np.kron(state0, state0)
state11 = np.kron(state1, state1)
state01 = np.kron(state0, state1)
state10 = np.kron(state1, state0)
psi = (1 / np.sqrt(2)) * (state00 + np.exp(1j * np.pi / 4) * state11)



stateh= (1 / np.sqrt(2)) *(state0+ np.exp(1j* np.pi/4)* state1)
stateh=np.kron(stateh,stateh)
#psi=np.kron(stateh, stateh)


beta = 0.5 * np.arccos(1 / np.sqrt(3))
stateT = np.cos(beta) * state0 + np.exp(1j * np.pi / 4) * np.sin(beta) * state1


#psi = np.kron(stateT, stateT)  # stato magico ma non ent -> rob= 0
#psi = (1 / np.sqrt(2)) * (state00 + state11) #stato ent ma non magico -> rob= 0
#psi= state00

phipiu= (1 / np.sqrt(2)) * (state00 + state11)
phimeno= (1 / np.sqrt(2)) * (state00 - state11)
stateTT= np.kron(stateT, stateT)

def partial_transpose_b(mat):
    pt = np.zeros((4, 4),dtype= complex)
    for i in range(2):
        for j in range(2):
            pt[i*2:(i+1)*2, j*2:(j+1)*2] = mat[i*2:(i+1)*2, j*2:(j+1)*2].T
    return pt

def D(rho):
    
    D = (1/4) * sum(abs(np.trace(p @ rho)) for p in P)*math.copysign(1, np.linalg.det(partial_transpose_b(rho)))
    tol = 1e-12
    if D < -1 - tol:
        if (-D)-1< (1/np.sqrt(3)+1)/4:
            print("D>-1, it's a free state, D= ",D)
        else:
            print("boh", D)
    else:
        print("D>-1, it's a free state, D= ", D)
    return D


phipiu= (1 / np.sqrt(2)) * (state00 + state11)
phimeno= (1 / np.sqrt(2)) * (state00 - state11)
stateT= np.kron(stateT, stateT)

p=0.5
rho = (p* phipiu@phipiu.conj().T +(1-p)*stateT@ stateT.conj().T) 
theta= np.linspace(0,2*np.pi, 60)

D(rho)