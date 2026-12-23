"""CATS denoiser on the maximal overlap discrete wavelet transform (`CATSDenoiserMODWT`) and its result:
the pipeline on an octave grid of one level per octave, the third transform behind the `TimeFrequencyOperator`
interface."""

from typing import Literal, Union

from cats.common.parameters import param
from cats.denoising import CATSDenoiser
from cats.denoising_cwt import CATSDenoisingCWTResult


class CATSDenoiserMODWT(CATSDenoiser):
    """
        CATS denoiser on the MODWT: `CATSDenoiser` with `transform='modwt'`. The rows are the detail levels,
        one octave each below the Nyquist frequency, and the smooth; the cluster sizes over frequency are in
        octaves (one level each), the noise is estimated per level. The pipeline trims the analytic coefficients
        (`MODWTOperator(analytic=True)`): their magnitude is the envelope of each level, so an event is one
        connected region as on the STFT and the CWT, and the levels are advanced onto the signal (`align`: the
        causal filters lag by half their length, 1.8 s at level 8 and 500 Hz). B-E-DATE
        ignores the coefficients that wrap around the record's ends (`time_edge`: about 893 samples for eight
        levels of 'sym4' once aligned).
    """
    transform: Literal["modwt"] = param("modwt", stage="data", level="secondary", unit="text",
                                        doc="the maximal overlap discrete wavelet transform")
    wavelet_type: str = param("sym4", stage="modwt", level="secondary", unit="text",
                              doc="orthogonal wavelet of the MODWT: 'haar', 'db2'..'db10', 'sym4'..'sym10'; the "
                                  "least-asymmetric 'sym' filters have a near-linear phase, so the aligned levels "
                                  "are centred on the signal within two samples ('db4' lags up to a quarter second "
                                  "at 500 Hz for high-frequency content)")
    modwt_levels: Union[int, None] = param(
        8, stage="modwt", level="minor", unit="levels", ge=1,
        doc="detail levels, one octave each below the Nyquist frequency; None takes as many as the record allows")
    minSNR: float = param(5.5, stage="bedate", level="major", unit="snr", gt=0.0, tunable=True, search=(4.0, 15.0),
                          doc="minimum signal-to-noise ratio of the B-E-DATE trimming: pixels below it are noise")
    stationary_frame_sec: Union[float, None] = param(
        30.0, stage="bedate", level="major", unit="sec", tunable=True,
        doc="length of the frame in which the noise is stationary. The MODWT keeps every sample, so the "
            "shortest frame of `MIN_BEDATE_BLOCK_SIZE` samples is half a second at 500 Hz, which an event fills "
            "and the noise estimate follows it; thirty seconds is the STFT's shortest frame at a 0.125 s hop")
    cluster_size_f_octaves: float = param(
        1.0, stage="clustering", level="major", unit="octaves", ge=0.0, tunable=True, search=(0.0, 5.0),
        doc="minimum extent of a cluster over the levels, in octaves (one level each)")
    clustering_multitrace: bool = param(False, stage="clustering", level="major", unit="bool", tunable=True,
                                        doc="mCATS: clusters extend over neighbouring traces")
    background_weight: float = param(0.0, stage="inverse", level="minor", unit="fraction", ge=0.0,
                                     doc="weight of the coefficients outside the clusters in the inverse transform")
    name: str = param("CATSDenoiserMODWT", stage="misc", level="secondary", unit="text", doc="name of the model")


class CATSDenoisingMODWTResult(CATSDenoisingCWTResult):
    """The MODWT denoiser's result: the denoising panels over frequency (the levels' centres) or scale."""


CATSDenoiserMODWT.result_class = CATSDenoisingMODWTResult
