"""Feature classes for extracting microphone array data from sampled datasets."""

import inspect
import warnings
from functools import partial

import acoular as ac
from acoupipe.datasets.base.callbacks import call_with_supported_context
from acoupipe.datasets.features._sources import (
    get_point_sources_recursively,
    get_uncorrelated_noise_source_recursively,
)
from acoupipe.datasets.features.spectra_analytic import PowerSpectraAnalytic

import numpy as np
from numpy.linalg import eigh
from traits.api import (
    Callable,
    Either,
    Enum,
    Float,
    HasPrivateTraits,
    Instance,
    Int,
    List,
    Property,
    Str,
    Tuple,
    cached_property,
)


def get_frequency_index_range(freq, f, num):
    """Return the left and right indices that define the frequency range to integrate over.

    Parameters
    ----------
    freq : numpy.array
        frequency vector (can be determined by evaluating `freqdata()` method
        at a `acoular.PowerSpectra` instance)
    f : float
        the frequency (or center frequency) of interest
    num : int
        the frequency band (0: single frequency line, 1: octave band, 3: third octave band)

    Returns
    -------
    tuple
        left and right index that belongs to the frequency of interest
    """
    if num == 0:
        # single frequency line
        ind = np.searchsorted(freq, f)
        if ind >= len(freq):
            warnings.warn(
                f'Queried frequency ({f:g} Hz) not in resolved frequency range. Returning zeros.',
                Warning,
                stacklevel=2,
            )
            ind = None
        elif freq[ind] != f:
            warnings.warn(
                f'Queried frequency ({f:g} Hz) not in set of '
                'discrete FFT sample frequencies. '
                f'Using frequency {freq[ind]:g} Hz instead.',
                Warning,
                stacklevel=2,
            )
        return (ind, ind + 1)
    # fractional octave band
    f1 = f * 2.0 ** (-0.5 / num)
    f2 = f * 2.0 ** (+0.5 / num)
    ind1 = np.searchsorted(freq, f1)
    ind2 = np.searchsorted(freq, f2)
    if ind1 == ind2:
        warnings.warn(
            f'Queried frequency band ({f1:g} to {f2:g} Hz) does not '
            'include any discrete FFT sample frequencies. '
            'Returning zeros.',
            Warning,
            stacklevel=2,
        )
    return (ind1, ind2)


class Feature(HasPrivateTraits):
    """Base class for features.

    Attributes
    ----------
    name : str
        Name of the feature.
    dtype : callable or None
        Numpy dtype of the feature. ``None`` if unknown.
    shape : tuple or None
        Shape of the feature. ``None`` if unknown.
    prepare_func : callable or None
        Optional callback that runs immediately before the calculation of this
        feature, for every sample. ``None`` if no preparation is needed.

    """

    name = Str
    dtype = Callable(None)
    shape = Either(Tuple, None)
    prepare_func = Callable(None, desc='optional per-feature prepare callback')

    def get_prepare_func(self):
        """Return the optional prepare callback of this feature.

        Returns
        -------
        callable or None
            The value of :attr:`prepare_func`.
        """
        return self.prepare_func

    def calc(self):
        """Calculate the feature for the current sample.

        Subclasses override this method. It may declare ``sampler``, ``data``
        and ``parameters`` by name and returns a dictionary that maps the
        feature name to its value.

        Raises
        ------
        NotImplementedError
            If the subclass does not implement the calculation.
        """
        msg = f'{type(self).__name__} does not implement calc().'
        raise NotImplementedError(msg)

    def get_feature_func(self, parameters=None):
        """Return the callable that is evaluated for every sample.

        The returned callable runs the prepare callback (:meth:`get_prepare_func`),
        if any, and then the calculation (:meth:`calc`). A dictionary
        returned by the prepare callback is merged into ``data`` before the
        calculation.

        Parameters
        ----------
        parameters : ParameterSet, optional
            Parameters of the :class:`~acoupipe.datasets.base.config.Config`.

        Returns
        -------
        callable
            Callable with signature ``f(sampler, data) -> dict``.

        Notes
        -----
        Legacy code still works as subclasses that override this method
        (legacy workflow) replace this wrapper.
        """
        calc_func = self.calc
        prepare_func = self.get_prepare_func()
        context = {} if parameters is None else {'parameters': parameters}

        def feature_func(sampler, data):
            if prepare_func is not None:
                result = call_with_supported_context(prepare_func, sampler=sampler, data=data, **context)
                if isinstance(result, dict):
                    data.update(result)
            return call_with_supported_context(calc_func, sampler=sampler, data=data, **context)

        return feature_func


class TimeDataFeature(Feature):
    """TimeDataFeature class for handling time data.

    Attributes
    ----------
    name : str
        Name of the feature (default='time_data').
    time_data : instance of class acoular.SamplesGenerator
        The source delivering the time data.
    """

    name = Str('time_data')
    time_data = Instance(ac.SamplesGenerator, desc='time data')

    def calc(self):
        """Return the time data of the current sample."""
        return {self.name: self.dtype(ac.tools.return_result(self.time_data))}


class TargetmapFeature(Feature):
    """Calculate a map of the source strengths on a grid at the source locations."""

    name = Str('targetmap')
    freq_data = Instance(ac.BaseSpectra, desc='cross spectral matrix calculation class')
    f = Either(None, Float, List(Float), desc='frequency')
    num = Int
    ref_mic = Either(Int, None, default=None, desc='reference microphone index')
    strength_type = Either('analytic', 'estimated', desc='source strength type')
    grid = Instance(ac.Grid, desc='grid')
    strength_feature = Property(
        depends_on=['freq_data', 'f', 'num', 'strength_type'],
        desc='feature that calculates the source strengths',
    )

    @cached_property
    def _get_strength_feature(self):
        if self.strength_type == 'analytic':
            strength_feature = AnalyticSourceStrengthFeature
        else:
            strength_feature = EstimatedSourceStrengthFeature
        return strength_feature(freq_data=self.freq_data, f=self.f, num=self.num)

    def calc(self, data):
        """Return the source strengths at the source locations ``data['loc']``."""
        grid = self.grid
        loc = data['loc']
        strength = call_with_supported_context(self.strength_feature.calc, data=data)[self.strength_feature.name]
        # create target map
        if type(grid) is ac.RectGrid:
            loc = loc[:2]
        elif type(grid) is ac.RectGrid3D:
            loc = loc[:3]
        else:
            msg = f'Unknown grid type {type(grid)}.'
            raise NotImplementedError(msg)
            # other grid types in Acoular do not provide an index method!
        target_map = np.zeros((strength.shape[0], *grid.shape))
        for j in range(loc.shape[1]):
            index = grid.index(*loc[:, j])
            target_map[(slice(None), *index)] += strength[:, j]
        return {self.name: target_map}


class SourcemapFeature(Feature):
    """Handle the generation of sourcemaps obtained with microphone array methods.

    Attributes
    ----------
    name : str
        Name of the feature (default='sourcemap').
    beamformer : instance of class acoular.BeamformerBase
        The beamformer to calculate the sourcemap.
    f : float
        The center frequency or list of frequencies of the dataset.
        If None, all frequencies are included.
    num : integer
        Controls the width of the frequency bands considered; defaults to
        0 (single frequency line).

        ===  =====================
        num  frequency band width
        ===  =====================
        0    single frequency line
        1    octave band
        3    third-octave band
        n    1/n-octave band
        ===  =====================
    fidx : list of tuples
        List of tuples containing the start and end indices of the frequency bands to be
        considered. Is determined automatically from attr:`f` and attr:`num`.
    """

    name = Str('sourcemap')
    beamformer = Instance(ac.BeamformerBase, desc='beamformer')
    f = Either(None, Float, List(Float), desc='frequency')
    num = Int
    fidx = Property(desc='frequency indices')

    def _get_fidx(self):
        """Return a list of tuples containing the frequency indices."""
        if self.f is not None:
            f = [self.f] if isinstance(self.f, float | int) else self.f
            fidx = [get_frequency_index_range(self.beamformer.freq_data.fftfreq(), f_, self.num) for f_ in f]
        else:
            if self.num != 0:
                msg = 'Frequencies "f" must be given if a fractional octave band is specified.'
                raise ValueError(msg)
            fidx = None
        return fidx

    def _set_freq_limits(self):
        """Set the beamformer frequency limits to calculate only the necessary frequencies."""
        if self.beamformer.freq_data is not None:
            if self.fidx is not None:
                self.beamformer.freq_data.ind_low = min([f[0] for f in self.fidx])
                self.beamformer.freq_data.ind_high = max([f[1] for f in self.fidx])
            else:
                self.beamformer.freq_data.ind_low = 0
                self.beamformer.freq_data.ind_high = None

    def calc(self):
        """Calculate the sourcemap at the frequencies :attr:`f`, or at all discrete frequencies."""
        self._set_freq_limits()
        beamformer = self.beamformer
        if self.f is None:
            f, num = beamformer.freq_data.fftfreq(), 0
        else:
            f, num = ([self.f] if isinstance(self.f, float | int) else self.f), self.num
        return {self.name: np.array([beamformer.synthetic(freq, num=num) for freq in f])}


class SpectraFeature(Feature):
    """Handles the calculation of features in the frequency domain.

    Attributes
    ----------
    name : str
        Name of the feature.
    freq_data : instance of class acoular.BaseSpectra
        The frequency data to calculate the feature for.
    f : float
        the frequency (or center frequency) of interest
    num : int
        the frequency band (0: single frequency line, 1: octave band, 3: third octave band)
    fidx : list of tuples
        List of tuples containing the start and end indices of the frequency bands to be considered.
    """

    freq_data = Instance(ac.BaseSpectra, desc='spectrogram')
    f = Either(None, Float, List(Float), desc='frequency')
    num = Int
    fidx = Property(desc='frequency indices')

    def _get_fidx(self):
        if self.f is not None:
            f = [self.f] if isinstance(self.f, float | int) else self.f
            fidx = [get_frequency_index_range(self.freq_data.fftfreq(), f_, self.num) for f_ in f]
        else:
            if self.num != 0:
                msg = 'Frequencies "f" must be given if a fractional octave band is specified.'
                raise ValueError(msg)
            fidx = None
        return fidx

    def _set_freq_limits(self):
        """Set the beamformer frequency limits to calculate only the necessary frequencies."""
        if self.freq_data is not None:
            if self.fidx is not None:
                self.freq_data.ind_low = min([f[0] for f in self.fidx])
                self.freq_data.ind_high = max([f[1] for f in self.fidx])
            else:
                self.freq_data.ind_low = 0
                self.freq_data.ind_high = None

    def _sum_bands(self, values):
        """Return ``values`` summed over the frequency bands :attr:`fidx` along the first axis."""
        return np.array([values[indices[0] : indices[1]].sum(0) for indices in self.fidx])

    def _get_band_csm(self):
        """Return the CSM of the current sample, summed over the bands :attr:`fidx`."""
        self._set_freq_limits()
        csm = self.freq_data.csm[:]
        if self.fidx is None:
            return csm
        return np.array([csm[indices[0] : indices[1]].sum(0) for indices in self.fidx], dtype=complex)


class SpectrogramFeature(SpectraFeature):
    """SpectrogramFeature class for handling spectrogram features.

    Attributes
    ----------
    name : str
        Name of the feature (default='spectrogram').
    freq_data : instance of class acoular.RFFT
        The object which calculates the spectrogram data.
    f : float
        the frequency (or center frequency) of interest
    num : int
        the frequency band (0: single frequency line, 1: octave band, 3: third octave band)
    fidx : list of tuples
        List of tuples containing the start and end indices of the frequency bands to be considered.
    """

    name = Str('spectrogram')
    freq_data = Instance(ac.RFFT, desc='spectrogram')

    def calc(self):
        """Calculate the spectrogram, summed over the frequency bands :attr:`fidx` if given."""
        freq_data = self.freq_data
        spectrogram = ac.tools.return_result(freq_data).reshape((-1, freq_data.num_freqs, freq_data.num_channels))
        if self.fidx is not None:
            spectrogram = np.array(
                [spectrogram[:, indices[0] : indices[1]].sum(1) for indices in self.fidx],
                dtype=complex,
            ).swapaxes(0, 1)
        return {self.name: spectrogram}


class CSMFeature(SpectraFeature):
    """CSMFeature class for handling cross-spectral matrix calculation.

    Attributes
    ----------
    name : str
        Name of the feature (default='csm').
    freq_data : instance of class acoular.PowerSpectra
        The object which calculates the cross-spectral matrix.
    f : float
        the frequency (or center frequency) of interest
    num : int
        the frequency band (0: single frequency line, 1: octave band, 3: third octave band)
    fidx : list of tuples
        List of tuples containing the start and end indices of the frequency bands to be considered.
    """

    name = Str('csm')
    freq_data = Instance(ac.PowerSpectra, desc='cross spectral matrix')

    def calc(self):
        """Calculate the complex-valued CSM with shape (numfreq, num_mics, num_mics)."""
        return {self.name: self._get_band_csm()}


class CSMtriuFeature(SpectraFeature):
    """Calculate the real-valued upper triangle of the cross spectral matrix."""

    name = Str('csmtriu')
    freq_data = Instance(ac.PowerSpectra, desc='cross spectral matrix calculation class')

    @staticmethod
    def _transform(csm):
        csmtriu_real = np.zeros(csm.shape)
        csm_triu_imag = np.zeros(csm.shape)
        num_mics = csm.shape[1]
        for i in range(csm.shape[0]):
            csmtriu_real[i][np.triu_indices(num_mics)] = np.real(csm[i])[
                np.triu_indices(num_mics)
            ]  # add real part at upper triangular matrix
            csm_triu_imag[i][np.triu_indices(num_mics)] = np.imag(csm[i])[np.triu_indices(num_mics)]
        return csmtriu_real + csm_triu_imag.transpose(0, 2, 1)

    def calc(self):
        """Calculate the real-valued CSM with shape (numfreq, num_mics, num_mics)."""
        return {self.name: self._transform(self._get_band_csm())}


class EigmodeFeature(SpectraFeature):
    """Calculate the eigenvalue-scaled eigenvectors of the cross spectral matrix."""

    name = Str('eigmode')
    freq_data = Instance(ac.PowerSpectra, desc='cross spectral matrix calculation class')

    @staticmethod
    def _transform(csm):
        eva, eve = eigh(csm)
        return eva[:, np.newaxis, :] * eve[:]

    def calc(self):
        """Calculate the eigenvalue-scaled eigenvectors with shape (numfreq, num_mics, num_mics)."""
        return {self.name: self._transform(self._get_band_csm())}


class LocFeature(Feature):
    """Return the sampled source locations as feature."""

    name = Str('loc')

    def calc(self, data):
        """Return the source locations ``data['loc']``."""
        return {self.name: data['loc']}


class AnalyticSourceStrengthFeature(SpectraFeature):
    """Calculate the analytic source strengths from the squared source RMS."""

    name = Str('source_strength_analytic')

    def calc(self, data):
        """Calculate the analytic source strengths from the squared source RMS in ``data``."""
        nfft = self.freq_data.fftfreq().shape[0]
        strength = np.tile(data['prms_sq'] / nfft, (nfft, 1))
        if data.get('h_sq') is not None:
            strength *= data['h_sq']
        if self.fidx is None:
            return {self.name: strength}
        return {self.name: self._sum_bands(strength)}


class EstimatedSourceStrengthFeature(SpectraFeature):
    """Estimate the source strengths from separately calculated cross spectral matrices."""

    name = Str('source_strength_estimated')
    ref_mic = Either(Int, None, default=None, desc='reference microphone index')

    def calc(self):
        """Estimate the strength of each point source from its separately calculated CSM."""
        _raise_if_analytic_spectra(self.freq_data, self.name)
        self._set_freq_limits()
        freq_data = self.freq_data
        fidx = self.fidx
        init_source = freq_data.source
        sources = get_point_sources_recursively(init_source)
        nfft = freq_data.fftfreq().shape[0]

        if fidx is None:
            strength = np.zeros((nfft, len(sources)))
            for j, src in enumerate(sources):
                freq_data.source = src
                strength[:, j] = np.real(freq_data.csm[:, 0, 0])
        else:
            strength = np.zeros((len(fidx), len(sources)))
            for j, src in enumerate(sources):
                freq_data.source = src
                csm = freq_data.csm[:]
                strength[:, j] = np.real(
                    np.array([csm[indices[0] : indices[1]].sum(0).diagonal() for indices in fidx], dtype=complex),
                ).reshape((-1,))
        freq_data.source = init_source  # reset source in case of subsequent feature calculation
        return {self.name: strength}


class AnalyticNoiseStrengthFeature(SpectraFeature):
    """Calculate the analytic noise strength at each microphone."""

    name = Str('noise_strength_analytic')
    cross_strength = Enum(False)  # can later be extended for cross-power values
    freq_data = Instance(ac.BaseSpectra, desc='cross spectral matrix calculation class')

    def calc(self):
        """Calculate the analytic noise strength at each microphone."""
        if isinstance(self.freq_data, PowerSpectraAnalytic):
            return {self.name: self._calc_from_analytic_spectra()}
        if isinstance(self.freq_data, ac.BaseSpectra):
            strength = self._calc_from_noise_source()
            return {self.name: strength if self.fidx is None else self._sum_bands(strength)}
        msg = f'No feature function with freq_data type {self.freq_data.__class__.__name__}.'
        raise NotImplementedError(msg)

    def _calc_from_noise_source(self):
        """Return the noise strength per frequency from the white noise source of the time data."""
        freq_data = self.freq_data
        sources = get_uncorrelated_noise_source_recursively(freq_data.source)
        nfft = freq_data.fftfreq().shape[0]
        if len(sources) == 0:
            num_mics = get_point_sources_recursively(freq_data.source)[0].mics.num_mics
            return np.zeros((nfft, num_mics))
        if len(sources) > 1:
            msg = 'Only one uncorrelated noise source is supported.'
            raise ValueError(msg)
        source = sources[0]
        if not isinstance(source.signal, ac.WNoiseGenerator):
            msg = f'Cannot handle source signal type {source.signal.__class__.__name__}.'
            raise NotImplementedError(msg)
        return np.ones((nfft, source.mics.num_mics)) * (source.signal.rms**2 / nfft)

    def _calc_from_analytic_spectra(self):
        """Return the noise strength from the noise CSM of analytic spectra, summed over bands."""
        self._set_freq_limits()
        freq_data = self.freq_data
        fidx = self.fidx
        if freq_data.noise is None:
            nfreq = freq_data.fftfreq().shape[0] if fidx is None else len(fidx)
            return np.zeros((nfreq, freq_data.steer.mics.num_mics))
        if fidx is None:
            nfft = freq_data.fftfreq().shape[0]
            strength = np.stack([freq_data.noise[i].diagonal() for i in range(nfft)], axis=0)
        else:
            strength = np.array(
                [freq_data.noise[indices[0] : indices[1]].sum(0).diagonal() for indices in fidx],
                dtype=complex,
            )
        return np.real(strength)


class EstimatedNoiseStrengthFeature(SpectraFeature):
    """Estimate the noise strength at each microphone from the noise source spectrum."""

    name = Str('noise_strength_estimated')

    def calc(self):
        """Estimate the noise strength at each microphone from the spectrum of the noise source."""
        _raise_if_analytic_spectra(self.freq_data, self.name)
        freq_data = self.freq_data
        if not isinstance(freq_data, ac.RFFT):
            msg = f'Unsupported freq_data type {freq_data.__class__}.'
            raise NotImplementedError(msg)
        sources = get_uncorrelated_noise_source_recursively(freq_data.source)
        if len(sources) == 0:
            num_mics = get_point_sources_recursively(freq_data.source)[0].mics.num_mics
            strength = np.zeros((freq_data.fftfreq().shape[0], num_mics))
        elif len(sources) == 1:
            freq_data.source = sources[0]
            strength = ac.tools.return_result(source=ac.AutoPowerSpectra(source=freq_data)).mean(0)
            strength = strength.reshape(freq_data.num_freqs, freq_data.num_channels)
        else:
            msg = 'Only one uncorrelated noise source is supported.'
            raise ValueError(msg)
        return {self.name: strength if self.fidx is None else self._sum_bands(strength)}


def combine_feature_funcs(feature_funcs):
    """
    Combine feature functions into a single callable.

    The returned callable calls the feature functions in the given order and merges
    their outputs into one dictionary. Feature functions that accept a ``data``
    parameter receive the dictionary of all previously calculated outputs.

    Parameters
    ----------
    feature_funcs : list of callable
        Feature functions. Each function takes a ``sampler`` and optionally ``data``
        as keyword arguments and returns a dictionary of feature names and values.

    Returns
    -------
    callable
        Function with signature ``f(sampler) -> dict`` that calculates all features.
    """

    def calc_features(sampler, feature_funcs):
        data = {}
        for ffunc in feature_funcs:
            # Check if ffunc accepts a 'data' parameter
            sig = inspect.signature(ffunc)
            if 'data' in sig.parameters:
                data.update(ffunc(sampler=sampler, data=data))
            else:
                data.update(ffunc(sampler=sampler))
        return data

    return partial(calc_features, feature_funcs=feature_funcs)


def get_tf_mappers(feature_objects):
    """
    Get the TensorFlow encoders, shapes and dtypes of features.

    The feature ``idx``, which is added to each sample by the pipeline, is always included
    first, followed by the given features in list order. Requires TensorFlow, since the
    encodings are inferred with :func:`~acoupipe.tf.encodings.infer_tf_encoding`.

    Parameters
    ----------
    feature_objects : list of Feature
        Feature objects providing ``name``, ``dtype`` and ``shape``.

    Returns
    -------
    encoders : dict
        Feature names mapped to the encoder functions used for TFRecord files.
    shapes : dict
        Feature names mapped to the TensorFlow shapes.
    dtypes : dict
        Feature names mapped to the TensorFlow dtypes.
    """
    from acoupipe.tf.encodings import infer_tf_encoding  # noqa: PLC0415

    encoders, shapes, dtypes = {}, {}, {}
    specs = [('idx', np.int32, ())]
    specs += [(feature.name, feature.dtype, feature.shape) for feature in feature_objects]
    for name, dtype, shape in specs:
        encoders[name], dtypes[name], shapes[name] = infer_tf_encoding(dtype, shape)
    return encoders, shapes, dtypes


def remove_unrequested(sampler, data, keep):  # noqa: ARG001
    """
    Remove all outputs from a sample dictionary that were not requested.

    Used as the last function of a combined feature function (see
    :func:`combine_feature_funcs`) to remove auxiliary outputs, e.g. of the prepare
    function. The dictionary is modified in-place, since `combine_feature_funcs`
    merges the returned dictionary into ``data``.
    The key ``idx`` is added afterwards by the pipeline and is not affected.

    Parameters
    ----------
    sampler : dict
        Sampler objects of the pipeline (unused).
    data : dict
        Outputs of all previously called feature functions.
    keep : list of str
        Names of the outputs to keep.

    Returns
    -------
    dict
        The modified ``data`` dictionary.
    """
    for key in [key for key in data if key not in keep]:
        del data[key]
    return data


def create_feature(feature_func, name, shape, dtype, prepare_func=None):
    """Create a feature object from a calculation function and an optional prepare callback."""

    class _CustomFeature(Feature):
        # staticmethod keeps the signature of feature_func for the context injection
        calc = staticmethod(feature_func)

    return _CustomFeature(name=name, shape=shape, dtype=dtype, prepare_func=prepare_func)


def _raise_if_analytic_spectra(freq_data, name):
    """Raise a ValueError if an estimated strength is requested from analytic or Wishart spectra.

    The sample CSM of :class:`PowerSpectraAnalytic` in Wishart mode is drawn jointly for sources and
    noise. Separate estimates of the source and noise strength therefore do not exist.
    """
    if isinstance(freq_data, PowerSpectraAnalytic):
        msg = (
            f"Feature '{name}' is only available with mode='welch'. With modes ['analytic', 'wishart'], "
            'use the corresponding analytic feature instead.'
        )
        raise ValueError(msg)  # noqa: TRY004 (the type of freq_data reflects the mode, a value)
