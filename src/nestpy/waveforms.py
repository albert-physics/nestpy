"""
Per-channel (per-PMT) waveforms from NEST's Waveform S1/S2 modes.

For many events, run nestpy.helpers.run_nest (or nestpy.array.runNESTvec) with
s1_mode=nestpy.S1CalculationMode.Waveform and/or s2_mode=nestpy.S2CalculationMode.Waveform:
the result then has s1_pod_* and s2_pod_* fields, and event_pods turns one event into a table.
simulate_waveforms runs a single event and returns nestpy.ChannelWaveform objects instead;
pods_to_frame turns one of those into the same kind of table.
"""

import numpy as np
import pandas as pd

from ._nestpy import NESTcalc, RandomGen, S1CalculationMode, S2CalculationMode


def simulate_waveforms(detector, interaction, energy, position, seed=None, A=None, Z=54.,
                       nr_parameters=None, er_parameters=None, width_parameters=None,
                       er_skewness=-999., s2_mode=S2CalculationMode.Waveform):
    """Simulate one event and return its per-channel S1 and S2 waveforms.

    energy in keV, position (x, y, z) in mm. A, Z: recoiling particle for ions (default:
    the detector medium). Parameter vectors default to NEST's defaults.
    Returns a dict with the quanta, NEST's S1 and S2 output vectors, and the waveforms.
    """
    if seed is not None:
        RandomGen.rndm().set_seed(seed)
    if A is None:
        A = detector.get_molarMass()
    nr_parameters = NESTcalc.default_nr_parameters if nr_parameters is None else list(nr_parameters)
    er_parameters = NESTcalc.default_er_parameters if er_parameters is None else list(er_parameters)
    width_parameters = (NESTcalc.default_nr_er_width_parameters if width_parameters is None
                        else list(width_parameters))

    x, y, z = position
    calc = NESTcalc(detector)
    density = calc.SetDensity(detector.get_T_Kelvin(), detector.get_p_bar())
    field = detector.FitEF(x, y, z)
    yields = calc.GetYields(interaction, energy, density, field, A, Z, nr_parameters, er_parameters)
    quanta = calc.GetQuanta(yields, density, width_parameters, er_skewness)

    drift_speed = calc.SetDriftVelocity(detector.get_T_Kelvin(), density, field, detector.get_p_bar())
    drift_time = (detector.get_TopDrift() - z) / drift_speed
    g2_parameters = calc.CalculateG2(0)

    s1 = calc.GetS1(quanta, x, y, z, x, y, z, drift_speed, drift_speed, interaction, 0, field,
                    energy, S1CalculationMode.Waveform, -1, [], [])
    s1_waveform = calc.GetS1Waveform()
    s2 = calc.GetS2(quanta.electrons, x, y, z, x, y, z, drift_time, drift_speed, 0, field,
                    s2_mode, -1, [], [], g2_parameters)
    s2_waveform = calc.GetS2Waveform()

    return {
        "photons": quanta.photons,
        "electrons": quanta.electrons,
        "drift_time_us": drift_time,
        "s1": np.abs(np.array(s1)),
        "s2": np.abs(np.array(s2)),
        "s1_passed": not s1[0] < 0,
        "s2_passed": not s2[0] < 0,
        "s1_waveform": s1_waveform,
        "s2_waveform": s2_waveform,
    }


def event_pods(result, event, signal="s2"):
    """One event's pods from a run_nest/runNESTvec result: channel, time_ns, amplitude_phe."""
    return pd.DataFrame({
        "channel": np.asarray(result[f"{signal}_pod_channel"][event]),
        "time_ns": np.asarray(result[f"{signal}_pod_time"][event]),
        "amplitude_phe": np.asarray(result[f"{signal}_pod_amplitude"][event]),
    })


def pods_to_frame(waveform):
    """One row per kept sample: channel, sample, time_ns (sample centre) and amplitude_phe."""
    rows = []
    for pod in waveform.pods:
        samples = pod.firstSample + np.arange(len(pod.amplitude))
        rows.append(pd.DataFrame({
            "channel": pod.channel,
            "sample": samples,
            "time_ns": samples * waveform.sampleWidth_ns,
            "amplitude_phe": pod.amplitude,
        }))
    if not rows:
        return pd.DataFrame(columns=["channel", "sample", "time_ns", "amplitude_phe"])
    return pd.concat(rows, ignore_index=True)
