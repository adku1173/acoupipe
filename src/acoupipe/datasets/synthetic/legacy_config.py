"""Legacy synthetic dataset configuration classes.

This module contains the backwards-compatible ``DatasetSyntheticConfig`` class
that powered the original synthetic dataset API. New high-level configuration
classes live in :mod:`acoupipe.datasets.synthetic.config`.
"""

from copy import deepcopy
from functools import partial

import acoular as ac
import acoupipe.sampler as sp
from acoupipe.datasets.base.legacy_config import ConfigBase
from acoupipe.datasets.features import (
    AnalyticNoiseStrengthFeature,
    AnalyticSourceStrengthFeature,
    CSMFeature,
    CSMtriuFeature,
    EigmodeFeature,
    EstimatedNoiseStrengthFeature,
    EstimatedSourceStrengthFeature,
    LocFeature,
    SourcemapFeature,
    SpectrogramFeature,
    TargetmapFeature,
    TimeDataFeature,
    create_feature,
)
from acoupipe.datasets.features._sources import get_uncorrelated_noise_source_recursively
from acoupipe.datasets.features.spectra_analytic import PowerSpectraAnalytic
from acoupipe.datasets.synthetic.micgeom import tub_vogel64_ap1

import numpy as np
from scipy.stats import norm, poisson
from traits.api import Bool, Dict, Enum, Float, Instance, Int, List, observe


def _get_signals_recursively(source, signals):
    if hasattr(source, 'signal') and isinstance(source.signal, ac.SignalGenerator):
        signals.append(source.signal)
    elif hasattr(source, 'sources') or (hasattr(source, 'sources') and isinstance(source, ac.SamplesGenerator)):
        if hasattr(source, 'sources'):
            for s in source.sources:
                signals = _get_signals_recursively(s, signals)
        if hasattr(source, 'source'):
            signals = _get_signals_recursively(source.source, signals)
    return signals


def get_all_source_signals(source_list):
    """Get all signals from a list of `acoular.SamplesGenerator` derived objects.

    Parameters
    ----------
    source_list : list
        list of `acoular.SamplesGenerator` derived objects


    Returns
    -------
    list
        list of all `acoular.SignalGenerator` derived objects
    """
    signals = []
    for source in source_list:
        if not isinstance(source, ac.SamplesGenerator):
            msg = 'source must be of type `acoular.SamplesGenerator`'
            raise TypeError(msg)
        signals = _get_signals_recursively(source, signals)
    return signals


def sample_rms(nsources, rng):
    """Draw sources' squared rms pressures from Rayleigh distribution."""
    return np.sqrt(rng.rayleigh(5, nsources))


def sample_mic_noise_variance(rng):
    """Draw microphone noise variance, uniform distribution."""
    return rng.uniform(10e-6, 0.1)


def sample_signal_seed(rng):
    return int(rng.uniform(1, 1e9))


def sample_signal_length(rng):
    return rng.uniform(1, 10)


class DatasetSyntheticConfig(ConfigBase):
    """
    Default Configuration class.

    Attributes
    ----------
    fs : float
        Sampling frequency in Hz.
    signal_length : float
        Length of the source signals in seconds.
    max_nsources : int
        Maximum number of sources.
    min_nsources : int
        Minimum number of sources.
    mode : str
        Type of CSM calculation method. The features :code:`time_data`, :code:`spectrogram` and the
        :code:`*_estimated` features are only available with :code:`welch`.
    mic_pos_noise : bool
        Apply positional noise to microphone geometry.
    mic_sig_noise : bool
        Apply signal noise to microphone signals.
    snap_to_grid : bool
        Snap source locations to grid.
    random_signal_length : bool
        Randomize signal length (Default: uniformly sampled signal length [1s,10s]).
    fft_params : dict
        FFT parameters with default items :code:`block_size=128`,
        :code:`overlap="50%"`, :code:`window="Hanning"` and :code:`precision="complex64"`.
    env : ac.Environment
        Instance of acoular.Environment defining the environmental coditions,
        i.e. the speed of sound.
    mics : ac.MicGeom
        Instance of acoular.MicGeom defining the microphone array geometry.
    noisy_mics : ac.MicGeom
        a second instance of acoular.MicGeom defining the noisy microphone array geometry.
    obs : ac.MicGeom
        Instance of acoular.MicGeom defining the observation point which is used as the
        reference position when calculating the source strength.
    grid : ac.RectGrid
        Instance of acoular.RectGrid defining the grid on which the Beamformer calculates
        the source map and on which the targetmap feature is calculated.
    source_grid : ac.Grid
        Instance of acoular.Grid. Only relevant if :attr:`snap_to_grid` is :code:`True`.
        Then, the source locations are snapped to this grid. Default is a copy of :attr:`grid`.
    beamformer : ac.BeamformerBase
        Instance of acoular.BeamformerBase defining the beamformer used to calculate the sourcemap.
    steer : ac.SteeringVector
        Instance of acoular.SteeringVector defining the steering vector used to calculate
        the sourcemap.
    freq_data : ac.PowerSpectra
        Instance of acoular.PowerSpectra defining the frequency domain data. Only used if
        :attr:`mode` is :code:`welch`. Otherwise, an instance of
        :class:`~acoupipe.datasets.features.spectra_analytic.PowerSpectraAnalytic` is used.
    fft_spectra : ac.RFFT
        Instance of acoular.RFFT used to calculate the spectrogram data. Only used if
        :attr:`mode` is :code:`welch`.
    fft_obs_spectra : ac.PowerSpectra
        Instance of acoular.PowerSpectra used to calculate the source strength at the
        observation point given in :attr:`obs`.
    signals : list
        List of signals.
    sources : list
        List of sources.
    mic_noise_signal : ac.SignalGenerator
        Noise signal configuration object.
    mic_noise_source : ac.UncorrelatedNoiseSource
        Noise source configuration object.
    micgeom_sampler : sp.MicGeomSampler
        Sampler that applies positional noise to the microphone geometry.
    location_sampler : sp.LocationSampler
        Source location sampler that samples the locations of the sound sources.
    rms_sampler : sp.ContainerSampler
        Signal RMS sampler that samples the RMS values of the source signals.
    nsources_sampler : sp.NumericAttributeSampler
        Number of sources sampler.
    mic_noise_sampler : sp.ContainerSampler
        Microphone noise sampler that creates random uncorrelated noise at the microphones.
    signal_length_sampler : sp.ContainerSampler
        Signal length sampler that samples the length of the source signals. Only used if
        :attr:`random_signal_length` is :code:`True`.
    """

    # public traits
    fs = Float(13720, desc='sampling frequency')
    signal_length = Float(5, desc='length of the signal in seconds')
    max_nsources = Int(10, desc='maximum number of sources')
    min_nsources = Int(1, desc='minimum number of sources')
    mode = Enum(('welch', 'analytic', 'wishart'), default='welch', desc='type of PowerSpectra calculation method.')
    mic_pos_noise = Bool(True, desc='apply positional noise to microphone geometry')
    mic_sig_noise = Bool(True, desc='apply signal noise to microphone signals')
    snap_to_grid = Bool(False, desc='snap source locations to grid')
    random_signal_length = Bool(False, desc='randomize signal length')
    fft_params = Dict(
        {'block_size': 128, 'overlap': '50%', 'window': 'Hanning', 'precision': 'complex64'},
        desc='FFT parameters',
    )
    # acoular pipeline traits
    env = Instance(ac.Environment, desc='environment configuration')
    mics = Instance(ac.MicGeom, desc='microphone geometry configuration')
    noisy_mics = Instance(ac.MicGeom, desc='microphone geometry configuration')
    obs = Instance(ac.MicGeom, desc='observation point configuration')
    grid = Instance(ac.RectGrid, desc='grid configuration')
    source_grid = Instance(ac.Grid, desc='source grid configuration (only relevant if snap_to_grid=True)')
    beamformer = Instance(ac.BeamformerBase, desc='beamformer configuration')
    steer = Instance(ac.SteeringVector, desc='steering vector configuration')
    freq_data = Instance(ac.PowerSpectra, desc='frequency domain data configuration')
    fft_spectra = Instance(ac.RFFT, desc='FFT spectra configuration (only for spectrogram feature)')
    fft_obs_spectra = Instance(ac.PowerSpectra, desc="FFT spectra configuration only for 'estimated strength' label)")
    signals = List(desc='list of signals')
    sources = List(desc='list of sound sources')
    mic_noise_signal = Instance(ac.SignalGenerator, desc='noise signal configuration')
    mic_noise_source = Instance(ac.UncorrelatedNoiseSource, desc='noise source configuration')
    source_steer = Instance(ac.SteeringVector, desc='steering vector configuration')

    # sampler traits
    micgeom_sampler = Instance(sp.MicGeomSampler, desc='microphone geometry positional noise sampler')
    location_sampler = Instance(sp.LocationSampler, desc='source location sampler')
    signal_seed_sampler = Instance(sp.ContainerSampler, desc='signal seed sampler')
    rms_sampler = Instance(sp.ContainerSampler, desc='signal rms sampler')
    nsources_sampler = Instance(sp.NumericAttributeSampler, desc='number of sources sampler')
    mic_noise_sampler = Instance(sp.ContainerSampler, desc='microphone noise sampler')
    signal_length_sampler = Instance(
        sp.ContainerSampler,
        desc='signal length sampler (only if random_signal_length=True)',
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.create_acoular_pipeline()

    @observe('mode, signal_length, fs, max_nsources, fft_params.items, mic_sig_noise')
    def recreate_acoular_pipeline(self, event):  # noqa: ARG002
        """Recreate the acoular pipeline when an observed trait changes."""
        self.create_acoular_pipeline()

    def create_acoular_pipeline(self):
        """Create all acoular pipeline objects from the configuration traits."""
        self.env = self.create_env()
        self.mics = self.create_mics()
        self.noisy_mics = self.create_mics()
        self.grid = self.create_grid()
        self.source_grid = self.create_source_grid()
        self.steer = self.create_steer()
        self.obs = self.create_obs()
        self.signals = self.create_signals()
        self.sources = self.create_sources()
        self.source_steer = self.create_source_steer()
        self.mic_noise_signal = self.create_mic_noise_signal()
        self.mic_noise_source = self.create_mic_noise_source()
        self.freq_data = self.create_freq_data()
        self.fft_spectra = self.create_fft_spectra()
        self.fft_obs_spectra = self.create_fft_obs_spectra()
        self.beamformer = self.create_beamformer()

    def create_sampler(self):
        """Create all sampler objects from the configuration traits."""
        self.micgeom_sampler = self.create_micgeom_sampler()
        self.location_sampler = self.create_location_sampler()
        self.signal_seed_sampler = self.create_signal_seed_sampler()
        self.rms_sampler = self.create_rms_sampler()
        self.nsources_sampler = self.create_nsources_sampler()
        self.mic_noise_sampler = self.create_mic_noise_sampler()
        self.signal_length_sampler = self.create_signal_length_sampler()

    def get_sampler(self):
        """Return the ordered dict of samplers used to draw a data sample."""
        self.create_sampler()
        sampler = {
            2: self.signal_seed_sampler,
            3: self.rms_sampler,
            4: self.location_sampler,
        }

        if self.max_nsources != self.min_nsources:
            sampler[0] = self.nsources_sampler
        if self.mic_pos_noise:
            sampler[1] = self.micgeom_sampler
        if self.mic_sig_noise:
            sampler[5] = self.mic_noise_sampler
        if self.random_signal_length:
            sampler[6] = self.signal_length_sampler
        return dict(sorted(sampler.items()))  # keys define the sampling order

    def _get_fftfreq(self):
        return self.freq_data.fftfreq()

    def _get_fdim(self, f):
        fftfreq = self._get_fftfreq()
        if f is None:
            return fftfreq.shape[0]
        if isinstance(f, list):
            return len(f)
        return 1

    def _get_mdim(self):
        return self.mics.num_mics

    def _get_tdim(self):
        return None if self.random_signal_length else int(self.signal_length * self.fs)

    def _get_default_feature_kwargs(self, f, num):
        """Return keyword arguments passed to the `_get_default_feature_{name}` methods."""
        return {
            'f': f,
            'num': num,
            'fdim': self._get_fdim(f),
            'mdim': self._get_mdim(),
            'tdim': self._get_tdim(),
            'fftfreq': self._get_fftfreq(),
        }

    def _get_default_feature_time_data(self, **kwargs):
        self._raise_if_not_welch('time_data')
        return TimeDataFeature(time_data=self.freq_data.source, dtype=np.float32, shape=(kwargs['tdim'], None))

    def _get_default_feature_spectrogram(self, **kwargs):
        self._raise_if_not_welch('spectrogram')
        return SpectrogramFeature(
            freq_data=self.fft_spectra,
            f=kwargs['f'],
            num=kwargs['num'],
            dtype=np.complex64,
            shape=(None, kwargs['fdim'], kwargs['mdim']),
        )

    def _get_default_feature_csm(self, **kwargs):
        return CSMFeature(
            freq_data=self.freq_data,
            f=kwargs['f'],
            num=kwargs['num'],
            dtype=np.complex64,
            shape=(kwargs['fdim'], kwargs['mdim'], kwargs['mdim']),
        )

    def _get_default_feature_csmtriu(self, **kwargs):
        return CSMtriuFeature(
            freq_data=self.freq_data,
            f=kwargs['f'],
            num=kwargs['num'],
            dtype=np.float32,
            shape=(kwargs['fdim'], kwargs['mdim'], kwargs['mdim']),
        )

    def _get_default_feature_eigmode(self, **kwargs):
        return EigmodeFeature(
            freq_data=self.freq_data,
            f=kwargs['f'],
            num=kwargs['num'],
            dtype=np.complex64,
            shape=(kwargs['fdim'], kwargs['mdim'], kwargs['mdim']),
        )

    def _get_default_feature_sourcemap(self, **kwargs):
        return SourcemapFeature(
            beamformer=self.beamformer,
            f=kwargs['f'],
            num=kwargs['num'],
            dtype=np.float32,
            shape=(kwargs['fdim'], *self.beamformer.steer.grid.shape),
        )

    def _get_default_feature_loc(self, **kwargs):  # noqa: ARG002
        return LocFeature(dtype=np.float32, shape=(3, None))

    def _get_default_feature_source_strength_analytic(self, **kwargs):
        return AnalyticSourceStrengthFeature(
            freq_data=self.freq_data,
            f=kwargs['f'],
            num=kwargs['num'],
            dtype=np.float32,
            shape=(kwargs['fdim'], None),
        )

    def _raise_if_not_welch(self, feature_name):
        if self.mode != 'welch':
            msg = f"{feature_name} feature is not possible with modes ['analytic', 'wishart']."
            raise ValueError(msg)

    def _get_default_feature_source_strength_estimated(self, **kwargs):
        self._raise_if_not_welch('source_strength_estimated')
        return EstimatedSourceStrengthFeature(
            freq_data=self.fft_obs_spectra,
            f=kwargs['f'],
            num=kwargs['num'],
            dtype=np.float32,
            shape=(kwargs['fdim'], None),
        )

    def _get_default_feature_noise_strength_analytic(self, **kwargs):
        return AnalyticNoiseStrengthFeature(
            freq_data=self.freq_data,
            f=kwargs['f'],
            num=kwargs['num'],
            dtype=np.float32,
            shape=(kwargs['fdim'], kwargs['mdim']),
        )

    def _get_default_feature_noise_strength_estimated(self, **kwargs):
        self._raise_if_not_welch('noise_strength_estimated')
        return EstimatedNoiseStrengthFeature(
            freq_data=self.fft_spectra,
            f=kwargs['f'],
            num=kwargs['num'],
            dtype=np.float32,
            shape=(kwargs['fdim'], kwargs['mdim']),
        )

    def _get_targetmap_feature(self, strength_type, **kwargs):
        if strength_type == 'analytic':
            freq_data = self.freq_data
        else:
            self._raise_if_not_welch(f'targetmap_{strength_type}')
            freq_data = self.fft_obs_spectra
        return TargetmapFeature(
            freq_data=freq_data,
            f=kwargs['f'],
            num=kwargs['num'],
            ref_mic=None,
            strength_type=strength_type,
            grid=self.grid,
            name=f'targetmap_{strength_type}',
            dtype=np.float32,
            shape=(kwargs['fdim'], *self.grid.shape),
        )

    def _get_default_feature_targetmap_analytic(self, **kwargs):
        return self._get_targetmap_feature('analytic', **kwargs)

    def _get_default_feature_targetmap_estimated(self, **kwargs):
        return self._get_targetmap_feature('estimated', **kwargs)

    def _get_default_feature_f(self, **kwargs):
        if kwargs['f'] is None:
            all_f = kwargs['fftfreq']
        elif isinstance(kwargs['f'], list):
            if kwargs['num'] == 0:
                all_f = np.array([kwargs['fftfreq'][np.searchsorted(kwargs['fftfreq'], freq)] for freq in kwargs['f']])
            else:
                all_f = np.array(kwargs['f'])
        else:
            all_f = np.array([kwargs['fftfreq'][np.searchsorted(kwargs['fftfreq'], kwargs['f'])]])

        def get_f(f):
            return {'f': f}

        return create_feature(
            feature_func=partial(get_f, f=all_f),
            name='f',
            shape=(kwargs['fdim'],),
            dtype=np.float32,
        )

    def _get_default_feature_num(self, **kwargs):
        def add_num(num):
            return {'num': num}

        return create_feature(
            feature_func=partial(add_num, num=kwargs['num']),
            name='num',
            shape=(),
            dtype=np.int64,
        )

    def create_env(self):
        """Return the default acoular environment (c=343 m/s)."""
        return ac.Environment(c=343.0)

    def create_mics(self):
        """Return the default microphone geometry (TUB Vogel array)."""
        return ac.MicGeom(pos_total=tub_vogel64_ap1)

    def create_grid(self):
        """Return the default rectangular observation grid."""
        # round of numerical errors
        ap = np.round(self.mics.aperture, decimals=12)
        return ac.RectGrid(
            y_min=-0.5 * ap,
            y_max=0.5 * ap,
            x_min=-0.5 * ap,
            x_max=0.5 * ap,
            z=0.5 * ap,
            increment=1 / 63 * ap,
        )

    def create_source_grid(self):
        """Return the grid used to snap source locations to."""
        return self.create_grid()

    def create_steer(self):
        """Return the steering vector used by the beamformer."""
        return ac.SteeringVector(
            steer_type='true level',
            ref=tub_vogel64_ap1[:, 63],  # centermost mic,
            mics=self.mics,
            grid=self.grid,
            env=self.env,
        )

    def create_obs(self):
        """Return the observation point used as reference position."""
        return ac.MicGeom(pos_total=self.steer.ref[:, np.newaxis])

    def create_beamformer(self):
        """Return the beamformer used for the sourcemap feature."""
        return ac.BeamformerBase(
            r_diag=False,
            precision='float32',
            cached=False,
            freq_data=self.freq_data,
            steer=self.steer,
        )

    def create_signals(self):
        """Return the white noise signal generators, one per possible source."""
        return [
            ac.WNoiseGenerator(
                seed=i + 1,
                sample_freq=self.fs,
                num_samples=int(self.signal_length * self.fs),
            )
            for i in range(self.max_nsources)
        ]

    def create_sources(self):
        """Return the point sources for all signals."""
        return [
            ac.PointSource(
                signal=signal,
                mics=self.noisy_mics,
                env=self.env,
            )
            for signal in self.signals
        ]

    def create_fft_spectra(self):
        """Return the RFFT object used for the spectrogram feature."""
        if self.mic_sig_noise:
            source = ac.Mixer(source=self.mic_noise_source, sources=self.sources)
        else:
            source = ac.SourceMixer(sources=self.sources)
        return ac.RFFT(
            source=source,
            **self.fft_params,
        )

    def create_fft_obs_spectra(self):
        """Return the PowerSpectra object used for the estimated source strength."""
        return ac.PowerSpectra(
            source=ac.SourceMixer(sources=self.sources),
            cached=False,
            **self.fft_params,
        )

    def create_freq_data(self):
        """Return the frequency domain data object matching the configured mode."""
        if self.mode == 'welch':
            if self.mic_sig_noise:
                source = ac.Mixer(source=self.mic_noise_source, sources=self.sources)
            else:
                source = ac.SourceMixer(sources=self.sources)
            return ac.PowerSpectra(
                cached=False,
                source=source,
                **self.fft_params,
            )
        return PowerSpectraAnalytic(
            mode=self.mode,
            num_samples=int(self.signal_length * self.fs),
            sample_freq=self.fs,
            steer=self.source_steer,
            cached=False,
            **self.fft_params,
        )

    def create_mic_noise_signal(self):
        """Return the noise signal generator for the microphone noise."""
        return ac.WNoiseGenerator(
            seed=1000,
            sample_freq=self.fs,
            num_samples=int(self.signal_length * self.fs),
        )

    def create_mic_noise_source(self):
        """Return the uncorrelated noise source for the microphone noise."""
        return ac.UncorrelatedNoiseSource(
            signal=self.mic_noise_signal,
            mics=self.noisy_mics,
        )

    def create_source_steer(self):
        """Return the steering vector used for the analytic spectra."""
        return ac.SteeringVector(
            steer_type='true level',
            ref=self.obs.pos.squeeze(),
            mics=self.noisy_mics,
            grid=ac.ImportGrid(),  # is filled later
            env=self.env,
        )

    def create_micgeom_sampler(self):
        """Return the sampler applying positional noise to the microphone geometry."""
        return sp.MicGeomSampler(
            random_var=norm(loc=0, scale=0.001),
            ddir=np.array([[1.0], [1.0], [0]]),
            target=self.noisy_mics,
            mpos_init=self.mics.pos_total,
        )

    def create_location_sampler(self):
        """Return the sampler for the source locations."""
        ap = np.round(self.mics.aperture, decimals=12)
        z = self.grid.z
        location_sampler = sp.LocationSampler(
            random_var=(norm(0, 0.1688 * ap), norm(0, 0.1688 * ap), norm(z, 0)),
            x_bounds=(-0.5 * ap, 0.5 * ap),
            y_bounds=(-0.5 * ap, 0.5 * ap),
            z_bounds=(0.5 * ap, 0.5 * ap),
            nsources=self.max_nsources,
        )
        if self.snap_to_grid:
            location_sampler.grid = self.source_grid
        return location_sampler

    def create_rms_sampler(self):
        """Return the sampler for the source signal RMS values."""
        random_func = partial(sample_rms, self.max_nsources)
        return sp.ContainerSampler(random_func=random_func)

    def create_signal_seed_sampler(self):
        """Return the sampler for the signal seeds."""
        return sp.ContainerSampler(random_func=sample_signal_seed)

    def create_nsources_sampler(self):
        """Return the sampler for the number of sources."""
        return sp.NumericAttributeSampler(
            random_var=poisson(mu=3, loc=1),
            attribute='nsources',
            equal_value=True,
            target=[self.location_sampler],
            filter=lambda x: (x <= self.max_nsources) and (x >= self.min_nsources),
        )

    def create_mic_noise_sampler(self):
        """Return the sampler for the microphone noise variance."""
        return sp.ContainerSampler(random_func=sample_mic_noise_variance)

    def create_signal_length_sampler(self):
        """Return the sampler for the signal length."""
        return sp.ContainerSampler(random_func=sample_signal_length)

    @staticmethod
    def _prepare_noise_params(sampler, prms_sq):
        noise_sampler = sampler.get(5)
        if noise_sampler is not None:
            noise_signal_ratio = noise_sampler.target  # normalized noise variance
            return prms_sq.sum() * noise_signal_ratio
        return None

    @staticmethod
    def _prepare_mics(sampler, mics):
        micgeom_sampler = sampler.get(1)
        if micgeom_sampler is None:
            return mics
        return micgeom_sampler.target

    @staticmethod
    def _prepare_source_params(sampler, fs):
        seed_sampler = sampler.get(2)
        rms_sampler = sampler.get(3)
        loc_sampler = sampler.get(4)
        signal_length_sampler = sampler.get(6)
        loc = loc_sampler.target
        rms_sq = rms_sampler.target[: loc.shape[1]] ** 2
        source_seeds = [seed_sampler.target + i for i in range(loc.shape[1])]
        num_samples = int(signal_length_sampler.target * fs) if signal_length_sampler is not None else None
        return loc, rms_sq, source_seeds, num_samples

    @staticmethod
    def _prepare_signals_welch(prms_sq, sources, num_samples, source_seeds):
        signals = get_all_source_signals(sources)
        for i, signal in enumerate(signals):
            signal.seed = source_seeds[i]
            signal.rms = np.sqrt(prms_sq[i])
            if num_samples is not None:
                signal.num_samples = num_samples
        return signals

    @staticmethod
    def _prepare_sources_welch(sources, loc, mics):
        # set source locations
        subset_sources = sources[: loc.shape[1]]
        for i, src in enumerate(subset_sources):
            src.loc = (loc[0, i], loc[1, i], loc[2, i])  # apply wishart locations
            src.mics = mics
        return subset_sources

    @staticmethod
    def _prepare_spectra_welch(subset_sources, freq_data, fft_spectra, fft_obs_spectra, obs):
        freq_data.source.sources = subset_sources  # apply subset of sources
        fft_spectra.source = freq_data.source  # only for spectrogram feature
        # update observation point
        obs_sources = deepcopy(subset_sources)
        for src in obs_sources:
            src.mics = obs
        fft_obs_spectra.source = ac.SourceMixer(sources=obs_sources)

    @staticmethod
    def _prepare_noise_welch(sampler, prms_sq, seed, freq_data, num_samples, mics):
        noise_prms_sq = DatasetSyntheticConfig._prepare_noise_params(sampler, prms_sq)
        mic_noise = get_uncorrelated_noise_source_recursively(freq_data.source)
        if mic_noise:
            mic_noise_signal = mic_noise[0].signal
            mic_noise_signal.num_samples = num_samples
            if noise_prms_sq is not None:
                mic_noise_signal.rms = np.sqrt(noise_prms_sq)
                mic_noise_signal.seed = seed
                freq_data.source.source.mics = mics

    @staticmethod
    def _prepare_spectra_wishart(
        mics, freq_data, loc, prms_sq, source_seeds, noise_prms_sq, num_samples, custom_transfer=None
    ):
        nfft = freq_data.fftfreq().shape[0]
        if num_samples is not None:
            freq_data.num_samples = num_samples
        freq_data.steer.grid = ac.ImportGrid(pos=loc)  # set source locations
        freq_data.steer.mics = mics
        freq_data.seed = source_seeds[0]
        freq_data.Q = np.repeat(np.diag(prms_sq / nfft)[np.newaxis, :, :], nfft, axis=0)
        if noise_prms_sq is not None:
            sig_identity = np.eye(mics.num_mics)[np.newaxis, :, :] * (noise_prms_sq / nfft)
            freq_data.noise = np.repeat(sig_identity, nfft, axis=0)
        else:
            freq_data.noise = None
        freq_data.custom_transfer = custom_transfer

    @classmethod
    def calc_welch_prepare_func(
        cls, sampler, mics, beamformer, sources, source_steer, fft_spectra, fft_obs_spectra, obs
    ):
        """Prepare sources, signals and spectra for the welch mode."""
        freq_data = beamformer.freq_data
        mics = cls._prepare_mics(sampler, mics)
        loc, prms_sq, source_seeds, num_samples = cls._prepare_source_params(sampler, freq_data.sample_freq)
        source_steer.grid = ac.ImportGrid(pos=loc)
        subset_sources = cls._prepare_sources_welch(sources, loc, mics)
        signals = cls._prepare_signals_welch(prms_sq * source_steer.r0**2, subset_sources, num_samples, source_seeds)
        num_samples = signals[0].num_samples
        cls._prepare_spectra_welch(subset_sources, freq_data, fft_spectra, fft_obs_spectra, obs)
        cls._prepare_noise_welch(sampler, prms_sq, source_seeds[0] + 1000, freq_data, num_samples, mics)
        return {
            'loc': loc,
            'prms_sq': prms_sq,
        }

    @classmethod
    def calc_analytic_prepare_func(cls, sampler, mics, freq_data):
        """Prepare the wishart spectra for the analytic mode."""
        mics = cls._prepare_mics(sampler, mics)
        loc, prms_sq, source_seeds, num_samples = cls._prepare_source_params(sampler, freq_data.sample_freq)
        noise_prms_sq = cls._prepare_noise_params(sampler, prms_sq)
        # set Wishart simulator
        cls._prepare_spectra_wishart(
            mics,
            freq_data,
            loc,
            prms_sq,
            source_seeds,
            noise_prms_sq,
            num_samples,
        )
        return {
            'loc': loc,
            'prms_sq': prms_sq,
        }

    def get_prepare_func(self):
        """Return the prepare function matching the configured mode."""
        if self.mode == 'welch':
            prepare_func = partial(
                self.calc_welch_prepare_func,
                mics=self.mics,
                beamformer=self.beamformer,
                sources=self.sources,
                source_steer=self.source_steer,
                fft_spectra=self.fft_spectra,
                fft_obs_spectra=self.fft_obs_spectra,
                obs=self.obs,
            )
        else:
            prepare_func = partial(self.calc_analytic_prepare_func, mics=self.mics, freq_data=self.beamformer.freq_data)
        return prepare_func


__all__ = ['DatasetSyntheticConfig']
