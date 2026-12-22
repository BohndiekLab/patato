#  Copyright (c) Thomas Else 2023-25.
#  License: MIT

from collections.abc import Sequence

from .gpu_preprocessing_algorithm import GPUMSOTPreProcessor
from .jax_preprocessing_algorithm import PreProcessor
from .preprocessing_algorithm import NumpyPreProcessor
from .processing_algorithm import TimeSeriesProcessingAlgorithm

PREPROCESSING_METHODS: Sequence[type(TimeSeriesProcessingAlgorithm)] = [
    NumpyPreProcessor,
    GPUMSOTPreProcessor,
    PreProcessor,
]

PREPROCESSING_NAMES = {x.get_algorithm_name(): x for x in PREPROCESSING_METHODS}
