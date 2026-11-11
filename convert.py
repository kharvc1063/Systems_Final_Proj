"""Unit conversions and ideal-gas formulas, in one place.

    uv run python convert.py        # runs the checks at the bottom

Every function takes plain numbers, NumPy arrays or Polars Series, and returns the same kind.
The contract's units are US: rpm, ACFM, ft.lbf/lbm.
"""
import numpy as np

# Exact by definition.
G0 = 9.80665                    # m/s^2, standard gravity
FT = 0.3048                     # m in one foot
J_KG_PER_FT_LBF_LBM = G0 * FT   # 2.98907 J/kg in one ft.lbf/lbm
CFM_PER_M3_S = 60.0 / FT**3     # 2118.88 ft^3/min in one m^3/s

# Air as an ideal gas, for the NASA rig tests.
GAMMA_AIR = 1.4
R_AIR = 287.05                  # J/(kg K)

# NASA reports flow and speed corrected to standard inlet conditions,
# so this is the inlet state for every NASA point.
T_STD = 288.15                  # K
P_STD = 101325.0                # Pa


def head_kj_kg_to_us(head_kj_kg):
    """Head in kJ/kg -> ft.lbf/lbm."""
    return head_kj_kg * 1000.0 / J_KG_PER_FT_LBF_LBM


def flow_m3_s_to_acfm(flow_m3_s):
    return flow_m3_s * CFM_PER_M3_S


def flow_m3_min_to_acfm(flow_m3_min):
    return flow_m3_min / 60.0 * CFM_PER_M3_S


def flow_m3_h_to_acfm(flow_m3_h):
    return flow_m3_h / 3600.0 * CFM_PER_M3_S


def mass_flow_to_acfm(mass_kg_s, p_in=P_STD, t_in=T_STD, r_gas=R_AIR):
    """Mass flow in kg/s -> inlet volume flow in ACFM, for an ideal gas at the inlet state."""
    density = p_in / (r_gas * t_in)          # kg/m^3
    return flow_m3_s_to_acfm(mass_kg_s / density)


def adiabatic_eff(pr, tr, gamma=GAMMA_AIR):
    """Adiabatic efficiency from pressure ratio and temperature ratio.
    The physics check on the NASA transcription: this must match the reported value."""
    return (pr ** ((gamma - 1.0) / gamma) - 1.0) / (tr - 1.0)


def poly_eff(pr, tr, gamma=GAMMA_AIR):
    """Polytropic efficiency from pressure ratio and temperature ratio, ideal gas."""
    return (gamma - 1.0) / gamma * np.log(pr) / np.log(tr)


def poly_head_us(pr, tr, t_in=T_STD, gamma=GAMMA_AIR, r_gas=R_AIR):
    """Polytropic head in ft.lbf/lbm, ideal gas: polytropic efficiency times the actual enthalpy rise."""
    cp = gamma * r_gas / (gamma - 1.0)       # J/(kg K)
    head_j_kg = poly_eff(pr, tr, gamma) * cp * t_in * (tr - 1.0)
    return head_j_kg / J_KG_PER_FT_LBF_LBM


if __name__ == "__main__":
    close = lambda a, b, tol=1e-4: abs(a - b) <= tol * abs(b)

    # unit conversions, against textbook values
    assert close(J_KG_PER_FT_LBF_LBM, 2.98907)
    assert close(CFM_PER_M3_S, 2118.88)
    assert close(head_kj_kg_to_us(2.98907), 1000.0)
    assert close(flow_m3_h_to_acfm(3600.0), 2118.88)
    assert close(flow_m3_min_to_acfm(60.0), 2118.88)

    # standard air is 1.225 kg/m^3, so 1.225 kg/s is 1 m^3/s
    assert close(mass_flow_to_acfm(1.225), 2118.88, tol=1e-3)

    assert close(adiabatic_eff(2.0, 1.25), 0.87604)
    assert close(poly_eff(2.0, 1.25), 0.88751)
    assert poly_eff(2.0, 1.25) > adiabatic_eff(2.0, 1.25)      # always true for a compressor
    
    m = np.log(1.25) / np.log(2.0)
    other = R_AIR * T_STD / m * (2.0**m - 1.0) / J_KG_PER_FT_LBF_LBM
    assert close(poly_head_us(2.0, 1.25), other, tol=1e-9)

    tr_ideal = 2.0 ** (0.4 / 1.4)
    assert close(adiabatic_eff(2.0, tr_ideal), 1.0) and close(poly_eff(2.0, tr_ideal), 1.0)

    # works on arrays as well as numbers
    assert np.allclose(poly_eff(np.array([2.0, 2.0]), np.array([1.25, 1.25])), 0.88751, rtol=1e-4)

    print(f"ok   PR 2, TR 1.25 -> poly eff {poly_eff(2.0, 1.25):.5f}, head {poly_head_us(2.0, 1.25):,.0f} ft.lbf/lbm")