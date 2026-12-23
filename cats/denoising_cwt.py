"""CATS denoiser on the continuous wavelet transform (`CATSDenoiserCWT`) and its result."""

from typing import Union, Literal, Tuple
import numpy as np
from cats.common.lazy_imports import hv
from cats.common.parameters import param
from cats.denoising import CATSDenoiser, CATSDenoisingResult


class CATSDenoiserCWT(CATSDenoiser):
    """
        CATS denoiser on the continuous wavelet transform: `CATSDenoiser` with `transform='cwt'`. The scales
        follow the record and the band (`freq_bandpass_Hz`, or `bandpass_scale_octaves` in scales); the cluster
        sizes over frequency are in octaves (`nvoices` rows per octave). The names `cluster_size_scale_octaves`,
        `cluster_distance_scale_octaves` and `bedate_scale_grouping_octaves` of the models saved by
        CATS 0.3 are accepted for `cluster_size_f_octaves`, `cluster_distance_f_octaves` and
        `bedate_freq_grouping_octaves`.
    """
    transform: Literal["cwt"] = param("cwt", stage="data", level="secondary", unit="text",
                                      doc="the continuous wavelet transform")
    stationary_frame_sec: Union[float, None] = param(
        30.0, stage="bedate", level="major", unit="sec", tunable=True,
        doc="length of the frame in which the noise is stationary. The CWT keeps every sample, so the shortest "
            "frame of `MIN_BEDATE_BLOCK_SIZE` samples is half a second at 500 Hz, which an event fills and the "
            "noise estimate follows it; thirty seconds is the STFT's shortest frame at a 0.125 s hop")
    minSNR: float = param(5.5, stage="bedate", level="major", unit="snr", gt=0.0, tunable=True, search=(4.0, 15.0),
                          doc="minimum signal-to-noise ratio of the B-E-DATE trimming: pixels below it are noise")
    bedate_freq_grouping_octaves: Union[float, None] = param(
        None, stage="bedate", level="minor", unit="octaves",
        aliases=("bedate_freq_grouping_octaves", "bedate_scale_grouping_octaves"),
        doc="width of the scale bands over which the noise is estimated; None gives one voice")
    cluster_size_f_octaves: float = param(
        2.0, stage="clustering", level="major", unit="octaves", ge=0.0, tunable=True, search=(0.0, 5.0),
        aliases=("cluster_size_f_octaves", "cluster_size_scale_octaves"),
        doc="minimum extent of a cluster over the scales, in octaves")
    cluster_distance_f_octaves: Union[float, None] = param(
        None, stage="clustering", level="major", unit="octaves", tunable=True,
        aliases=("cluster_distance_f_octaves", "cluster_distance_scale_octaves"),
        doc="scale gap in octaves under which two pixel groups belong to one cluster; None gives one voice")
    clustering_multitrace: bool = param(False, stage="clustering", level="major", unit="bool", tunable=True,
                                        doc="mCATS: clusters extend over neighbouring traces")
    background_weight: float = param(0.0, stage="inverse", level="minor", unit="fraction", ge=0.0,
                                     doc="weight of the pixels outside the clusters in the inverse transform")
    name: str = param("CATSDenoiserCWT", stage="misc", level="secondary", unit="text", doc="name of the model")


class CATSDenoisingCWTResult(CATSDenoisingResult):
    """The CWT denoiser's result: the denoising panels over frequency or scale."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.tf_dt_sec = self.tf_dt_sec or self.dt_sec
        self.tf_time_npts = self.tf_time_npts or self.time_npts

    def plot(self,
             ind: Tuple[int] = None,
             time_interval_sec: Tuple[float] = None,
             SNR_spectrograms: bool = False,
             show_cluster_ID: bool = False,
             show_aggregated: bool = False,
             detrend_type: str = 'constant',
             show_frequency: bool = True,
             weighted_coefficients: bool = False,
             intervals: bool = False,
             picks: bool = False,
             aggr_func: callable = np.max,
             **kwargs):
        """`CATSDenoisingResult.plot` over frequency (`show_frequency`) or over scale (the axis inverted), with its
        other arguments (`frequency_scale`, `freq_range_Hz`, `bins_per_octave`, `decimate`, `shared_colorbars`)."""
        fig = super().plot(ind=ind, time_interval_sec=time_interval_sec, SNR_spectrograms=SNR_spectrograms,
                           show_cluster_ID=show_cluster_ID, show_aggregated=show_aggregated, detrend_type=detrend_type,
                           weighted_coefficients=weighted_coefficients, intervals=intervals, picks=picks,
                           aggr_func=aggr_func,
                           frequencies=self.frequencies if show_frequency else self.scales, **kwargs)

        if not show_frequency:
            mpl_opts_spects = hv.opts.QuadMesh(invert_yaxis=True, backend='matplotlib')  # for scales
            fig = fig.opts(mpl_opts_spects).redim(Frequency=hv.Dimension("Scale"))

        if show_cluster_ID:
            ind = -2 - weighted_coefficients
            fig[ind].opts(hv.opts.QuadMesh(norm=None, backend='matplotlib'))
        return fig


CATSDenoiserCWT.result_class = CATSDenoisingCWTResult
