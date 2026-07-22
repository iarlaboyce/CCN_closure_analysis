"""
albedo_consequence.py -- which loading regime is most sensitive to the kappa bias?
Combines (a) the regime-dependent Nd bias with (b) cloud-albedo (Twomey) susceptibility.
Two-stream cloud albedo A = x/(2+x), x=(1-g)tau, tau ~ Nd^(1/3) at fixed LWP.
dA/dlnNd = A(1-A)/3, so albedo error from a fractional Nd bias = A(1-A)/3 * (dNd/Nd).
"""
import numpy as np
g=0.85; LWP=80.0   # marine Sc, g/m^2
# anchor: Nd=100 cm-3, LWP=80 -> tau~13
def tau(Nd): return 13.0*(Nd/100.0)**(1/3)
def alb(Nd):
    x=(1-g)*tau(Nd); return x/(2+x)
S_over_4 = 340.0   # W/m^2 insolation/4
print(f"{'regime':>10} {'Nd':>5} {'Nd-bias':>8} {'albedo A':>9} {'dA (albedo err)':>16} {'~local dF (W/m2)':>17}")
for name,Nd,bias in [("clean",70,0.20),("typical",150,0.10),("polluted",250,0.08)]:
    A=alb(Nd); dA=A*(1-A)/3*bias; dF=-S_over_4*dA
    print(f"{name:>10} {Nd:>5} {bias*100:>6.0f}% {A:>9.2f} {dA:>16.4f} {dF:>+17.1f}")
print("\n dA = A(1-A)/3 * fractional Nd bias ; local overcast dF ~ -(S/4)*dA")
print(" A(1-A) is roughly flat near A~0.5, so the albedo error tracks the bias magnitude -- clean air comes out worst.")
