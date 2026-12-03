import sympy as sp

#Let's define the symbolic parameters
p = sp.Symbol('p', real=True, nonnegative=True)
theta1, phi1 = sp.symbols('theta1 phi1', real=True)
theta2, phi2 = sp.symbols('theta2 phi2', real=True)

# Let's define the symboliccomputational basis states |0> and |1>
ket0 = sp.Matrix([1, 0])
ket1 = sp.Matrix([0, 1])

# and parametrize the states |\alpha> and |\beta> 
alpha = sp.cos(theta1 / 2) * ket0 + sp.exp(sp.I * phi1) * sp.sin(theta1 / 2) * ket1
beta  = sp.cos(theta2 / 2) * ket0 + sp.exp(sp.I * phi2) * sp.sin(theta2 / 2) * ket1

rho_a = alpha * alpha.H
rho_b = beta * beta.H


rho_sep = sp.kronecker_product(rho_a, rho_b)

# Let's deifne the states 00 and 11 and thenthe resourceful state |\psi> = 1/sqrt(2) (|00> + e^{i pi/4} |11>)
state00 = sp.Matrix([1, 0, 0, 0])
state11 = sp.Matrix([0, 0, 0, 1])

psi = (state00 + sp.exp(sp.I * sp.pi / 4) * state11) / sp.sqrt(2)
rhopi = psi * psi.H

# We can now build the convex mixture  of the resourceful state with the generic separable state
rhotot = p * rhopi + (1 - p) * rho_sep


def partial_transpose_b_sympy(mat):
    pt = sp.zeros(4, 4)
    for i in range(2):
        for j in range(2):
            pt[i*2:(i+1)*2, j*2:(j+1)*2] = mat[i*2:(i+1)*2, j*2:(j+1)*2].T
    return pt

rhotot_b = partial_transpose_b_sympy(rhotot)

# Now we can compute the determinant of the partial transpose of the mixture
det_pt = sp.simplify(rhotot_b.det())
print("Determinante di rho(p)^{T_B}:")
sp.pprint(det_pt)

det_clean = sp.trigsimp(sp.expand(det_pt).rewrite(sp.cos)) #and simplify the expression
print("Eccolo")
sp.pprint(det_clean) #here we obtain the expression of which we want to study the sign
