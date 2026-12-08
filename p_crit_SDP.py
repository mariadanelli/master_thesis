import cvxpy as cp
import numpy as np
from stab_2qubit import create_stab

state0 = np.array([[1], [0]], dtype=complex)  #let's define some useful states
state1 = np.array([[0], [1]],  dtype=complex)   
state00 = np.kron(state0, state0)
state11 = np.kron(state1, state1)
phiplus = (1 / np.sqrt(2)) * (state00 + state11)
phimeno= 1/np.sqrt(2) * (state00-state11)




def find_p_crit_sdp(pi_state, rho_0, sigma_list):   #SDP that finds p_crit, point of the mixture after which it becomes resourceful

    n_stab = len(sigma_list) #list of the 60 stabilizers
    
    
    p = cp.Variable(nonneg=True) #variable to maximize
    w = cp.Variable(n_stab, nonneg=True)
    tau = cp.Variable((4, 4), hermitian=True)
    
    sigma_flat = np.reshape(sigma_list, (n_stab, 16)) #make it an array of 60 stabilizers
    stab_combination = cp.reshape(w @ sigma_flat, (4, 4), order='C') #create a generic, variable mixed stabilizer state 
    
   
    rho_p = p * pi_state + (1 - p) * rho_0  #convex mixture of the analized free state rho_0 and the resourceful pi_state
    
    constraints = [
        p <= 1,
        rho_p == stab_combination + tau, #the convex combination is free
        cp.sum(w) + cp.real(cp.trace(tau)) == 1, 
        tau >> 0,
        cp.partial_transpose(tau, dims=[2, 2], axis=1) >> 0
    ]
    
    prob = cp.Problem(cp.Maximize(p), constraints) #maximization of p subject to the constraint
    prob.solve(
        solver=cp.CLARABEL,
        tol_gap_abs=1e-11,
        tol_gap_rel=1e-11,
        tol_feas=1e-11
    )
    
    if prob.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
        raise RuntimeError(f"Solver non convergente: {prob.status}")
        
    return float(p.value)

sigma = create_stab()
noise= sigma[3]
theta = np.linspace(0, 2*np.pi, 60)
state01 = np.kron(state0, state1)
state10 = np.kron(state1, state0)

def si(theta):
    return 1/np.sqrt(2) * (state00 + np.exp(1j *theta) * state11) #the resourcefull state pi/4
def pi(theta):
    return si(theta)@si(theta).conj().T

stateH= 1/np.sqrt(2) * (state0+ np.exp(1j* np.pi/4)* state1) #states for the example of use
stateHH=np.kron(stateH,stateH)
stateT= np.cos(np.pi/8)*state0+ np.exp(1j* np.pi/4)* np.sin(np.pi/8)* state1
stateTT=np.kron(stateT,stateT)



noise= 0.5* stateTT@stateTT.conj().T + 0.5* stateHH@stateHH.conj().T



print( "p_crit:", find_p_crit_sdp(pi_state=pi(np.pi/4), rho_0= noise, sigma_list=sigma))

