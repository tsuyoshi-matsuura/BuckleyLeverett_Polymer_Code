# Fractional flow solutions for the Buckley Leverett and polymer models

In this repository Python code is provided for the fractional flow solutions to the Buckley Leverett and polymer model equations.

## Description
The main code is in the Python files:
* buckley_leverett_util.py
* polymer_util.py

For a quick analysis of the Buckley Leverett and polymer models the following Jupyter notebooks can be used:
* buckley_leverett_deck.ipynb
* polymer_deck.ipynb  

This is an example of analysis plots that can be created: 
![](/images/Polymer_example.png)

The following notebooks were used for the development, documentation and testing of the fractional flow solutions:
* buckley_leverett_analysis.ipynb
* polymer_analysis.ipynb

## Equations

The equations below are solved in the code provided in this repository.

### Buckley Leverett equation

The Buckley Leverett equation including gravity effects is given by:
```math
\dfrac{A \phi}{q}\dfrac{\partial S_w}{\partial t} + \dfrac{\partial f_w}{\partial S_w}\dfrac{\partial S_w}{\partial x} =0
```
with the boundary an initial conditions:
```math
\begin{cases}
S_w(x,0) = S_{wi}\\
S_w(0,t) = S_{winj}
\end{cases}
```
with $t \geq 0$ and $0 \leq x \leq L$.

The fractional flow of water, $f_w$, is given by:
```math
f_w(S_w) = \dfrac{q_w}{q} = 
           \left. \dfrac{k_{rw}}{\mu_w} \middle/ \left( \dfrac{k_{rw}}{\mu_w} + 
                  \dfrac{k_{ro}}{\mu_o}\right) \right. 
           \left\{ 1- \dfrac{k k_{ro} A}{q \mu_o} \Delta \rho \sin\alpha \right\}
```
with $\Delta\rho = \rho_w - \rho_o$.

In the above equations $S_w$ is the water saturation, $q$ is the total volumetric fluid rate, $\phi$ the porosity and $A$ the area open to flow. 
Moreover, $k_{rw}$ and $k_{ro}$ are the water resp. oil relative permeabilities, $\mu_w$ and $\mu_{o}$ the water resp. oil viscosities and $\rho_w$ and $\rho_o$
are the water resp. oil densities.. It is assumed that the relative permeabilities are only dependent on $S_w$. 
The absolute permeability is denoted by $k$ and the dip angle by $\alpha$ (the angle is measured wrt the horizontal plane and the positive 
direction is anti-clockwise). Finally, $S_{winj}$ is the water saturation corresponding to pure water injection, i.e. $f_w = 1$ at $x=0$, 
$S_{wi}$ is the initial water saturation in the reservoir.

For solving the Buckley Leverett equation the following dimensionless variables are introduced:
```math
\begin{align}
x_D &= \frac{x}{L}\\
t_D &= \frac{u}{\phi L}t = \frac{Q_{inj}}{V_p} \\
\end{align}
```
With the above the Buckley Leverett equation becomes:
```math
\dfrac{\partial S_w}{\partial t_D} + \dfrac{\partial f_w}{\partial S_w}\dfrac{\partial S_w}{\partial x_D} =0
```

### The polymer model equation

The polymer model with adsorption is described by the following equations:
```math
\begin{cases}
 \phi \dfrac{\partial}{\partial t}\left( S_w \right) + u \dfrac{\partial}{\partial x}\left( f_w \right) = 0 \\
 \\
 \phi \dfrac{\partial}{\partial t}\left( S_w C_w + \dfrac{(1-\phi)}{\phi})\dfrac{\rho_s}{\rho_w} C_s \right) + u \dfrac{\partial}{\partial x}(f_w C_w) = 0

\end{cases}
```
with the boundary and initial conditions:
```math
\begin{cases}
S_w(0,t) &= S_{winj} = 1 - S_{orw} \\
C_w(0,t) &= C_{inj} \\
S_w(x,0) &= S_{wi} \\
C(_wx,0) &= 0 
\end{cases}
```
with $t \geq 0$ and $0 \leq x \leq L$.

In the above equations $S_w$, $C_w$ and $C_s$ are the water saturation, polymer mass fractions in the water resp. solid. Moreover, $u$ is the total fluid velocity,
$\phi$ the porosity and $\rho_w$ and $\rho_s$ are the water resp. rock densities. $f_w$ is the fractional flow of water, given by:
```math
f_w = \dfrac{u_w}{u} = \left. \dfrac{k_{rw}}{\mu_w} \middle/ \left( \dfrac{k_{rw}}{\mu_w} + 
\dfrac{k_{ro}}{\mu_o}\right) \right.
```
where $u_w$ is the water velocity, $k_{rw}$ and $k_{ro}$ are the aqueous resp. oil relative permeabilities and $\mu_w$ and $\mu_{o}$ the aqueous resp. oil viscosities.
It is assumed that the relative permeabilities are only dependent on $S_w$ and the aqeous viscosity only a function of $C_w$. 
Finally, $S_{winj}$ is the water saturation corresponding to pure aqueous injection, i.e. $f_w = 1$ at $x=0$, $S_{wi}$ is the initial water saturation in the reservoir
and $C_{inj}$ the mass fraction of polymer in the injection solution.

The following dimensionless variables are introduced:
```math
\begin{align}
x_D &= \frac{x}{L}\\
t_D &= \frac{u}{\phi L}t = \frac{Q_{inj}}{V_p} \\
C &= \frac{C_w}{C_{inj}}
\end{align}
```
Moreover, it is convenient to introduce:
```math
a = \frac{(1-\phi)}{\phi}\frac{\rho_s}{\rho_w} \frac{C_s}{C_{inj}}
```
With the above the polymer model equations become:
```math
\begin{cases}
 \dfrac{\partial}{\partial t_D} \left( S_w \right)+ \dfrac{\partial}{\partial x_D} \left( f_w \right)= 0 \\
 \\
 \dfrac{\partial}{\partial t_D}\left( S_w C + a \right) + \dfrac{\partial}{\partial x_D}(f_w C) = 0

\end{cases}
```

By differentiating out the above equations and using the first equation to simplify the second, we get
```math
\begin{cases}
       \dfrac{\partial S_w}{\partial t_D}  &+& 
       \dfrac{\partial f_w}{\partial S_w} \dfrac{\partial S_w}{\partial x_D} &+& 
       \dfrac{\partial f_w}{\partial C} \dfrac{\partial C }{\partial x_D} &=0 \\
       \\
       \dfrac{\partial C}{\partial t_D}  & & &+&
       \dfrac{f_w}{S_w + \frac{d a}{d C}} \dfrac{\partial C}{\partial x_D} &=0
\end{cases}
```

## Literature

The following literature has been used in setting up and analysing the solutions:
1) Buckley, S.E., and M.C. Leverett. “Mechanism of Fluid Displacement in Sands.” Transactions of the AIME 146, no. 01 (December 1, 1942): 107–16.
2) Welge, H. J. “A Simplified Method for Computing Oil Recovery by Gas or Water Drive.” Trans, 1952, 91–98.
3) Fayers, F. J., and R. L. Perrine. “Mathematical Description of Detergent Flooding in Oil Reservoirs.” In Fall Meeting of the Society of Petroleum Engineers of AIME, 1958.
4) Pope, Gary A. “The Application of Fractional Flow Theory to Enhanced Oil Recovery.” SPE-7660-PA, June 1, 1980. 
5) Johansen, Thormod, and Ragnar Winther. “The Solution of the Riemann Problem for a Hyperbolic System of Conservation Laws Modeling Polymer Flooding.” SIAM Journal on Mathematical Analysis 19, no. 3 (May 1988): 541–66. 
6) LeVeque, Randall J. Finite Volume Methods for Hyperbolic Problems. 1st ed. Cambridge University Press, 2002.
7) Lake, L.W. Enhanced Oil Recovery. Society of Petroleum Engineers, 2010.
8) Petrova, Yulia, Bradley J. Plohr, and Dan Marchesin. “Vanishing Adsorption Limit of Riemann Problem Solutions for the Polymer Model.” Journal of Hyperbolic Differential Equations 21, no. 02 (June 2024): 299–327.
