"""Peng-Robinson equation of state for gas mixtures, with all binary interaction terms zero.

This is the team's gas model for the Petrobras data: the vendor curves (suction density) and
the UTGCA field data (density and enthalpy at suction and discharge). It is a port of the
functions in Mihir's build_datasets.py and build_field_data.py, so both pipelines give the
same numbers. DATED does not use it: load_dated.py uses CoolProp, as the DATED authors did.

Compositions are dictionaries {component: amount}. Amounts are mole fractions or mole
percent; they are normalised here.
"""
import math

import numpy as np

R = 8.314462618         # J/(mol K)

# component: (critical temperature K, critical pressure Pa, acentric factor, molar mass g/mol)
COMPONENTS = {
    "methane": (190.56, 4.599e6, 0.0114, 16.043),
    "ethane": (305.32, 4.872e6, 0.0995, 30.070),
    "propane": (369.83, 4.248e6, 0.1523, 44.097),
    "ibutane": (407.80, 3.640e6, 0.1844, 58.123),
    "butane": (425.12, 3.796e6, 0.2002, 58.123),
    "ipentane": (460.40, 3.380e6, 0.2275, 72.150),
    "pentane": (469.70, 3.370e6, 0.2515, 72.150),
    "hexane": (507.60, 3.025e6, 0.3013, 86.177),
    "n2": (126.20, 3.398e6, 0.0372, 28.014),
    "co2": (304.13, 7.377e6, 0.2239, 44.010),
    "o2": (154.58, 5.043e6, 0.0222, 31.999),
    "h2s": (373.53, 8.963e6, 0.0942, 34.080),
}

# component: (ideal-gas cp/R at 300 K, its slope per K), a straight line good for 250 to 400 K
CP_IDEAL = {
    "methane": (4.30, 0.0050), "ethane": (6.29, 0.0158), "propane": (8.88, 0.0244),
    "ibutane": (11.8, 0.031), "butane": (11.9, 0.031), "ipentane": (14.4, 0.038),
    "pentane": (14.5, 0.038), "hexane": (17.2, 0.045), "n2": (3.50, 0.0002),
    "co2": (4.48, 0.0050), "o2": (3.53, 0.0010), "h2s": (4.10, 0.0010),
}


class Mixture:
    def __init__(self, composition: dict):
        total = sum(composition.values())
        self.x = {name: amount / total for name, amount in composition.items() if amount > 0}
        self.molar_mass = sum(x * COMPONENTS[name][3] for name, x in self.x.items()) / 1000.0   # kg/mol

    def _a_b(self, t):
        a, da, b = {}, {}, 0.0
        for name, x in self.x.items():
            tc, pc, omega, _ = COMPONENTS[name]
            kappa = 0.37464 + 1.54226 * omega - 0.26992 * omega * omega
            root = 1 + kappa * (1 - math.sqrt(t / tc))
            ac = 0.45724 * R**2 * tc**2 / pc
            a[name] = ac * root * root
            da[name] = -ac * root * kappa / math.sqrt(t * tc)
            b += x * 0.07780 * R * tc / pc
        a_mix = da_mix = 0.0
        for i, xi in self.x.items():
            for j, xj in self.x.items():
                a_ij = math.sqrt(a[i] * a[j])
                a_mix += xi * xj * a_ij
                da_mix += xi * xj * 0.5 * (a[j] * da[i] + a[i] * da[j]) / a_ij
        return a_mix, da_mix, b

    def state(self, p, t) -> tuple[float, float, float]:
        """(density kg/m3, compressibility Z, enthalpy J/kg) of the gas at p (Pa) and t (K).
        Enthalpy is the ideal-gas part (zero at 300 K) plus the Peng-Robinson departure."""
        a, da, b = self._a_b(t)
        A, B = a * p / (R * t) ** 2, b * p / (R * t)
        roots = np.roots([1, -(1 - B), A - 3 * B * B - 2 * B, -(A * B - B * B - B**3)])
        z = float(max(root.real for root in roots if abs(root.imag) < 1e-9))    # the vapour root
        s2 = math.sqrt(2)
        departure = R * t * (z - 1) + (t * da - a) / (2 * s2 * b) * math.log(
            (z + (1 + s2) * B) / (z + (1 - s2) * B))
        ideal = sum(x * R * (c0 * (t - 300) + 0.5 * slope * (t - 300) ** 2)
                    for name, x in self.x.items() for c0, slope in [CP_IDEAL[name]])
        return p * self.molar_mass / (z * R * t), z, (ideal + departure) / self.molar_mass

    def k_ideal(self, t=300.0) -> float:
        """Ideal-gas ratio of specific heats, cp/cv, at t (K)."""
        cp_r = sum(x * (c0 + slope * (t - 300)) for name, x in self.x.items()
                   for c0, slope in [CP_IDEAL[name]])
        return cp_r / (cp_r - 1.0)


def polytropic(mixture: Mixture, p1, t1, p2, t2) -> tuple[float, float, float, float]:
    """(suction density kg/m3, polytropic head J/kg, polytropic efficiency, suction Z) between
    suction (p1 Pa, t1 K) and discharge (p2, t2), along a p v^n = constant path."""
    rho1, z1, h1 = mixture.state(p1, t1)
    rho2, _, h2 = mixture.state(p2, t2)
    n = math.log(p2 / p1) / math.log(rho2 / rho1)
    head = n / (n - 1) * (p2 / rho2 - p1 / rho1)
    return rho1, head, head / (h2 - h1), z1


if __name__ == "__main__":
    close = lambda a, b, tol=1e-4: abs(a - b) <= tol * abs(b)

    # the values Mihir's build_datasets.py gives for the vendor suction states
    natural_gas = Mixture(dict(n2=0.4, co2=0.22, methane=92.11, ethane=4.94, propane=1.71, ibutane=0.24,
                               butane=0.3, ipentane=0.04, pentane=0.03, hexane=0.01))
    rho, z, _ = natural_gas.state(3876e3, 284.15)
    assert close(rho, 32.6279) and close(z, 0.8849, tol=1e-3)
    rho, z, _ = Mixture(dict(n2=0.96, o2=0.04)).state(1599e3 + 101.3e3, 313.15)
    assert close(rho, 18.4858) and close(z, 0.9953, tol=1e-3)

    # an ideal gas limit: at very low pressure Z is 1 and density is p M / (R T)
    rho, z, _ = natural_gas.state(100.0, 300.0)
    assert close(z, 1.0) and close(rho, 100.0 * natural_gas.molar_mass / (R * 300.0))
    assert close(Mixture(dict(n2=1.0)).k_ideal(), 1.4)

    print(f"ok   natural gas at 38.76 bar, 11 degC: {natural_gas.state(3876e3, 284.15)[0]:.3f} kg/m3")
