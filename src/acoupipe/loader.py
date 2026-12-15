"""Provides classes to load the datasets stored with derived classes.

See :class:`~acoupipe.writer.BaseWriteDataset`.
"""

import contextlib
from os import path

from acoular import config
from acoupipe.base import DataGenerator
from acoupipe.utils import read_h5_value

from h5py import File as H5File
from traits.api import CInt, Dict, File, Instance, List, Property, cached_property, on_trait_change

config.h5library = 'h5py'


class BaseLoadDataset(DataGenerator):
    """Base class for all derived classes intended to load data.

    Loads data stored by :class:`~acoupipe.writer.BaseWriteDataset`.

    This class has no functionality and should not be used.
    """

    #:Full name of the file with data.
    name = File(filter=['*'], desc='name of data file')

    def load_data(self):
        """Open a dataset file and set attributes."""


class LoadH5Dataset(BaseLoadDataset):
    """Loads data sets stored into `*.h5` file format.

    This class loads data from `*.h5` files and
    provides information like the number of
    samples (:attr:`numsamples`). Nested groups in samples and metadata are
    returned as dictionaries; datasets retain their stored shapes and dtypes.
    """

    #: Full name of the .h5 file with data.
    name = File(filter=['*.h5'], desc='name of data file')

    #: Basename of the .h5 file with data, is set automatically.
    basename = Property(depends_on='name', desc='basename of data file')

    #: Number of data samples, is set automatically / read from file.
    numsamples = CInt(0, desc='number of samples in the dataset')

    #: Names of features, is set automatically / read from file.
    features = List(desc='names of the features in the dataset')

    #: Number of features, is set automatically / read from file.
    numfeatures = CInt(0, desc='number of features in the dataset')

    #: Number of features, is set automatically / read from file.
    indices = List(desc='the indices of the dataset')

    #: HDF5 file object
    h5f = Instance(H5File, transient=True)

    #: Provides metadata stored in HDF5 file object
    metadata = Dict(desc='metadata contained in .h5 file')

    def __init__(self, **traits):
        """Load the initial file outside Traits notifications so errors propagate."""
        super().__init__(**traits)
        if self.name:
            self.load_data()

    @cached_property
    def _get_basename(self):
        return path.splitext(path.basename(self.name))[0]

    @on_trait_change('basename', post_init=True)
    def load_data(self):
        """Open the file and set attributes; close and re-raise if initialization fails."""
        if not path.isfile(self.name):
            # no file there
            self.numsamples = 0
            self.numfeatures = 0
            msg = f'No such file: {self.name}'
            raise FileNotFoundError(msg)
        if self.h5f is not None:
            with contextlib.suppress(IOError):
                self.h5f.close()
        self.h5f = H5File(self.name, mode='r')
        try:
            self.load_metadata()
        except Exception:
            self.h5f.close()
            raise

    def load_metadata(self):
        """Load metadata from .h5 file. Only for internal use."""
        self.metadata = {}
        indices = list(self.h5f.keys())
        if 'metadata' in indices:
            indices.remove('metadata')
            for feature in self.h5f['/metadata']:
                self.metadata[feature] = read_h5_value(self.h5f['/metadata'][feature])
        int_indices = list(map(int, indices))
        int_indices.sort()
        self.indices = list(map(str, int_indices))
        self.numsamples = len(self.indices)
        if self.numsamples > 0:
            self.numfeatures = len(self.h5f[self.indices[0]].keys())
            self.features = list(self.h5f[self.indices[0]].keys())

    def get_dataset_generator(self, features=None):
        """Create a callable that returns a generator object.

        This object can be used in conjunction with the Tensorflow `tf.data.Dataset` API to create
        a data generator with the :meth:`from_generator` method of the `Tensorflow Dataset API`_
        to feed machine learning models.

        Example to create a repeatable data set with the `tf.data.Dataset` API is given below.
        The generator always yields the sample index ``idx`` in addition to the selected features.

        >>> import tensorflow as tf
        >>> from acoupipe.datasets.synthetic import DatasetSynthetic
        >>> from acoupipe.loader import LoadH5Dataset
        >>> dataset = DatasetSynthetic()
        >>> dataset.save_h5(features=['loc'], split='training', size=2, name='example.h5')
        >>> h5data = LoadH5Dataset(name='example.h5')
        >>> generator = h5data.get_dataset_generator(features=['loc'])
        >>> sig = {
        ...     'loc': tf.TensorSpec(shape=(3, None), dtype=tf.float32),
        ...     'idx': tf.TensorSpec(shape=(), dtype=tf.int64),
        ... }
        >>> dataset = tf.data.Dataset.from_generator(generator, output_signature=sig).repeat()
        >>> data = next(iter(dataset))
        >>> data['loc'].shape[0], int(data['idx'])
        (3, 0)

        Parameters
        ----------
        features : list, optional
            Names of top-level features to yield, by default None (all features).
            Selecting a nested feature includes its entire dictionary.

        Returns
        -------
        callable
            A callable that returns a generator object
        """

        def sample_generator():
            for idx in self.indices:
                data = {
                    key: read_h5_value(value)
                    for key, value in self.h5f[idx].items()
                    if features is None or key in features
                }
                data['idx'] = idx
                yield data

        return sample_generator

    def get_data(self):
        """Yield the dataset samples in ascending sample index order (e.g. 1,2,...,N).

        Returns
        -------
        dict
            Dictionary containing a sample of the dataset
            {feature_name[key] : feature[values]}
        """
        yield from self.get_dataset_generator()()
