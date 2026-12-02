"""Python port of the BEZ2018a auditory-nerve model.

Bruce, Erfani & Zilany (2018), Hear. Res. 360:40-54, with the synapse
modifications of Bruce, Buller & Zilany (Acoustics 2023).
"""

__version__ = "0.1.0"

from .analysis import compute_siicc, find_cf_threshold, mssim, nsim, spl, tone
from .audiogram import fit_audiogram
from .ffgn import ffgn
from .ihc import model_ihc
from .neurogram import (NeurogramResult, default_cfs, generate_condition_neurograms, generate_count_neurograms,
                        generate_neurogram, generate_neurogram_repeats)
from .population import ANPopulation, generate_an_population, get_an_population, load_an_population
from .synapse import SynapseOutput, model_synapse

# MATLAB-style aliases
from .ihc import model_IHC_BEZ2018a
from .synapse import model_Synapse_BEZ2018a
from .neurogram import generate_neurogram_BEZ2018a
from .audiogram import fitaudiogram2
from .population import generateANpopulation
from .ffgn import ffGn_2018a
from .analysis import compute_SIICC, find_CF_Threshold_BEZ2018a, mssim_v2

__all__ = [
    "ANPopulation", "NeurogramResult", "SynapseOutput", "compute_siicc", "default_cfs", "ffgn",
    "find_cf_threshold", "fit_audiogram", "generate_an_population", "generate_neurogram",
    "generate_neurogram_repeats", "generate_condition_neurograms", "generate_count_neurograms",
    "get_an_population", "load_an_population", "model_ihc", "model_synapse", "mssim", "nsim",
    "spl", "tone",
]
