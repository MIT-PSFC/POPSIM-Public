import math
import time
import typing

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
import xbatcher
from jaxtyping import Array
from loguru import logger

from popsim.array_utils import contiguous_true_end_of_axis_mask
from popsim.ml._types import TrainableModel, TrainingMetadata
from popsim.ml.envs import ModuleEvalEnvInput
from popsim.ml.preprocess_utils import expand_time_dim, shift_time_to_not_nan, trim_time_to_not_nan
from popsim.ml.utils import pad_time_with_epsilon_xr

if typing.TYPE_CHECKING:
    from popsim.ml.sample_starts import SampleStarts

DEFAULT_SAMPLE_DIM = "sample"
DEFAULT_HISTORY_DIM = "history"
HISTORY_VAR_SUFFIX = "_history"
# Bool on (sample, history) beside the history variables,
# True on the rows that are steps of the episode where every history variable held a value
HISTORY_VALID_VAR = "history_valid"
# Level of the sample index that xbatcher numbers the segments of an episode with, in time order
SEGMENT_INDEX_LEVEL = "input_batch"
PRNG_KEY_VAR = "prng_key"


def _load_with_retry(ds: xr.Dataset, max_attempts: int = 3) -> xr.Dataset:
    """Load a dataset into memory, retrying transient I/O failures.

    Reads from network filesystems or zarr stores can fail intermittently.
    Only OSError and RuntimeError are retried, since netCDF and HDF5 raise RuntimeError on failed reads.
    """
    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            return ds.load()
        except (OSError, RuntimeError) as exc:
            last_exc = exc
            if attempt < max_attempts:
                logger.warning(
                    f"Dataset load failed on attempt {attempt}/{max_attempts}, retrying. error_type={type(exc).__name__}, error={exc!r}"
                )
                time.sleep(0.1 * attempt)
    raise RuntimeError(f"Dataset load failed after {max_attempts} attempts") from last_exc


class XarrayPreppedDataset:
    """A thin wrapper around an xr.Dataset that also contains necessary metadata for training models."""

    ds: xr.Dataset
    training_metadata: TrainingMetadata
    n_padded: int  # Trailing samples that repeat the last real sample, set by DataLoader when pad_last=True

    def __init__(self, ds: xr.Dataset, training_metadata: TrainingMetadata, n_padded: int = 0):
        if ds[training_metadata.sample_coord].ndim != 1:
            raise ValueError(f"The sample coordinate '{training_metadata.sample_coord}' must be 1D.")

        if next(iter(ds.dims)) != training_metadata.sample_dim:
            ds = ds.transpose(training_metadata.sample_dim, ...)
        self.ds = ds
        self.training_metadata = training_metadata
        self.n_padded = n_padded

    def __len__(self):
        return self.sample_coord.size

    def __getitem__(self, idx) -> "XarrayPreppedDataset":
        return self.select_samples(idx)

    def select_samples(self, idx, n_padded: int = 0) -> "XarrayPreppedDataset":
        """Select samples by position along the sample dim.
        n_padded marks how many trailing samples are padding duplicates."""
        sample_dim = self.training_metadata.sample_dim
        ds_slice = self.ds.isel({sample_dim: idx})
        return XarrayPreppedDataset(ds_slice, self.training_metadata, n_padded=n_padded)

    def __eq__(self, other: "XarrayPreppedDataset") -> bool:
        # xr.Dataset requires special handling for equality comparison.
        ds_equals = self.ds.equals(other.ds)
        return ds_equals

    def __hash__(self):
        # Hash based on the id of the dataset and the training metadata
        return hash((id(self.ds), id(self.training_metadata)))

    def get_inputs_and_targets(self):
        training_metadata, ds = self.training_metadata, self.ds
        input_vars = training_metadata.input_vars
        if PRNG_KEY_VAR in ds and PRNG_KEY_VAR not in input_vars:
            input_vars = [*input_vars, PRNG_KEY_VAR]

        def _sample_coords_to_drop(ds_in: xr.Dataset) -> list[str]:
            sample_coords = [c for c in ds_in.coords if training_metadata.sample_dim in ds_in[c].dims]
            sample_index = ds_in.indexes.get(training_metadata.sample_dim)
            # Drop the parent MultiIndex coord together with its levels to avoid xarray deprecation warnings.
            if sample_index is not None and getattr(sample_index, "names", None):
                if training_metadata.sample_dim not in sample_coords and any(
                    level_name in sample_coords for level_name in sample_index.names if level_name is not None
                ):
                    sample_coords.append(training_metadata.sample_dim)
            return sample_coords

        if self.training_metadata.is_time_dependent:
            # Get the time and sample coordinate variable, then drop them from the dataset.
            # We want to drop them because having different coordinates will re-trigger JIT compilation.
            da_time = ds[training_metadata.time_dep_metadata.time_coord]
            samples = ds[training_metadata.sample_coord]
            ds = ds.drop_vars(_sample_coords_to_drop(ds))

            inputs = _load_with_retry(ds[input_vars])
            targets = _load_with_retry(ds[training_metadata.target_vars])

            # If the sample dimension is not in the time dimension (i.e. all samples have the same time base), expand time to include the sample dimension.
            if training_metadata.sample_dim not in da_time.dims:
                da_time = da_time.expand_dims({training_metadata.sample_dim: samples})

            # Grab the first time slice to get the initial state.
            # A model without state (e.g. a sequence model) has no state_init_vars, and an empty Dataset has no time dim to select.
            state_init_vars = training_metadata.time_dep_metadata.state_init_vars
            if state_init_vars:
                state_init = _load_with_retry(ds[state_init_vars].isel({training_metadata.time_dep_metadata.time_dim: 0}))
            else:
                state_init = ds[[]]
            # The history variables have no time dim, the initial state gets them whole
            history_var_names = training_metadata.time_dep_metadata.history_vars
            if history_var_names:
                ds_history = _load_with_retry(ds[history_var_names])
                state_init = state_init.assign(ds_history.data_vars)

            if training_metadata.convert_xr_to_jnp:
                state_init = ds_to_dict_jnp(state_init)
                inputs = ds_to_dict_jnp(inputs)
                targets = ds_to_dict_jnp(targets)

            env_input = ModuleEvalEnvInput(
                initial_state=state_init,
                inputs=inputs,
                time=da_time.data,
            )

            return env_input, targets
        else:
            # Time-independent case.
            ds = ds.drop_vars(_sample_coords_to_drop(ds))
            inputs = _load_with_retry(ds[input_vars])
            targets = _load_with_retry(ds[training_metadata.target_vars])

            if training_metadata.convert_xr_to_jnp:
                inputs = ds_to_dict_jnp(inputs)
                targets = ds_to_dict_jnp(targets)
            return inputs, targets

    @property
    def sample_coord(self) -> str:
        """Get the sample coordinate."""
        sample_coord_name = self.training_metadata.sample_coord
        return self.ds[sample_coord_name]

    @property
    def n_samples(self) -> int:
        """Get the number of samples in the dataset."""
        return self.sample_coord.size

    def update_prng_seed(self, key: int) -> "XarrayPreppedDataset":
        """Generate new random numbers for each sample in the dataset and add them as a new variable."""
        rng = np.random.default_rng(key)
        random_numbers = rng.integers(low=0, high=2**32, size=(self.n_samples,))
        if PRNG_KEY_VAR in self.ds:
            self.ds[PRNG_KEY_VAR].data = random_numbers
        else:
            self.ds[PRNG_KEY_VAR] = xr.DataArray(random_numbers, dims=[self.training_metadata.sample_dim])


class DataLoader:
    def __init__(
        self,
        dataset: XarrayPreppedDataset,
        batch_size: int,
        shuffle: bool,
        drop_last: bool = False,
        pad_last: bool = False,
        key: jax.random.PRNGKey = jax.random.key(0),  # noqa: B008
        generate_prng: bool = False,
        fill_last: bool = False,
        sample_starts: "SampleStarts | None" = None,
        **kwargs,
    ):
        # The base key never changes, each pass draws from its epoch number folded into it.
        # So the random draws of a pass depend only on the key and the epoch, never on how many passes ran before.
        self.key = key
        # The epoch number of the next pass, advanced by every pass and pinned by set_epoch
        self.epoch = 0
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.pad_last = pad_last
        self.fill_last = fill_last
        self.generate_prng = generate_prng
        # Rewrites the initial state of every sample of a pass (popsim.ml.sample_starts), None for the measured starts
        self.sample_starts = sample_starts
        if sample_starts is not None and sample_starts.dataset is not dataset:
            raise ValueError("sample_starts must be built on the dataset of the loader")

        if self.generate_prng and not shuffle:
            raise ValueError("generate_prng must be False if shuffle is False")

        if sum([self.drop_last, self.pad_last, self.fill_last]) > 1:
            raise ValueError("drop_last, pad_last and fill_last are mutually exclusive")

        if self.drop_last and len(self.indices) < self.batch_size:
            logger.warning(
                f"drop_last requested but the dataset has only {len(self.indices)} samples, "
                f"fewer than batch_size={self.batch_size}. Keeping the single partial batch."
            )

    def __len__(self):
        complete_batches, remainder = divmod(len(self.indices), self.batch_size)
        # Keep a single partial batch even with drop_last so tiny datasets are not dropped entirely
        if self.drop_last and complete_batches > 0:
            return complete_batches
        return complete_batches + bool(remainder)

    def set_epoch(self, epoch: int, model: TrainableModel | None = None):
        """Draw the next pass as pass number epoch (from 0), whatever passes ran before.

        A trainer calls it before every pass with the model it trains, as that pass starts.
        A trainer resumed after epoch completed epochs calls it too,
        so the resumed run trains on the batches an uninterrupted run would.
        The batches do not depend on model, the sample_starts of the loader prepare the initial states of the pass with it.
        """
        self.epoch = epoch
        if self.sample_starts is not None:
            self.sample_starts.start_epoch(epoch, model)

    def __iter__(self):
        epoch = self.epoch
        epoch_key = jax.random.fold_in(self.key, epoch)
        self.epoch += 1
        key_prng, key_permutation, key_fill = jax.random.split(epoch_key, 3)

        if self.generate_prng:
            # When shuffling, presume training mode.
            # In x32 mode Jax defaults to int32, so we use that here. This is plenty of seeds and keys in either mode.
            seed = jax.random.randint(key_prng, (), minval=0, maxval=jnp.iinfo(jnp.int32).max, dtype=jnp.int32).item()
            self.dataset.update_prng_seed(seed)

        sample_starts = self.sample_starts

        def EpochIterator(data, batch_size: int, indices: typing.Sequence[int], pad_last: bool):
            # Padding only helps when full batches exist.
            # A single partial batch already has a stable shape.
            pad_last = pad_last and len(indices) > batch_size
            for i in range(0, len(indices), batch_size):
                idx = indices[i : i + batch_size]
                n_padded = batch_size - len(idx) if pad_last else 0
                if n_padded > 0:
                    # Repeat the last real sample so the final batch needs no extra XLA compilation.
                    # Training masks the duplicates via n_padded, evaluation trims them.
                    idx = np.concatenate([idx, np.repeat(idx[-1], n_padded)])
                batch = data.select_samples(idx, n_padded=n_padded)
                if sample_starts is not None:
                    batch = sample_starts.restarted_batch(batch, idx, epoch)
                yield batch

        # shuffle (permutation) indices every epoch
        indices = jax.random.permutation(key_permutation, self.indices).__array__() if self.shuffle else self.indices
        n_full = len(indices) - len(indices) % self.batch_size
        # Keep a single partial batch even with drop_last so tiny datasets are not dropped entirely
        if self.drop_last and n_full > 0:
            indices = indices[:n_full]
        # Filling only applies when full batches exist, a single partial batch already has a stable shape
        if self.fill_last and 0 < n_full < len(indices):
            indices = self._filled_indices(indices, n_full, key_fill)
        return EpochIterator(self.dataset, self.batch_size, indices, self.pad_last)

    def _filled_indices(self, indices: np.ndarray, n_full: int, key_fill: jax.Array) -> np.ndarray:
        """indices with the final partial batch filled up to batch_size by samples drawn without replacement from the full batches.

        Every sample of the epoch keeps its slot, and the fill samples are seen a second time.
        So every batch is full, real and equally weighted, and a new fill is drawn every epoch.
        """
        n_fill = self.batch_size - (len(indices) - n_full)
        indices_full_batches = indices[:n_full]
        indices_fill = jax.random.choice(key_fill, indices_full_batches, (n_fill,), replace=False).__array__()
        return np.concatenate([indices, indices_fill])

    def limit_size(self, size: int, coord: str) -> "DataLoader":
        """Create a copy of the present DataLoader but with a restricted size along the specified coordinate.
        The resulting DataLoader's dataset has every entry corresponding to the first N unique values of this coordinate.

        Args:
            size (int): The size to limit the dataset to.
            coord (str): The coordinate along which to limit the dataset.

        Returns:
            DataLoader: A new DataLoader instance with the limited dataset.
        """
        if self.sample_starts is not None:
            raise ValueError("The sample_starts of a loader are built on its dataset, build them on the limited dataset instead.")

        if coord in self.ds.coords or coord in self.ds.dims:
            # Check if coord is a level in any MultiIndex
            multiindex_dim = None
            for dim_name, index in self.ds.indexes.items():
                if hasattr(index, "names") and coord in index.names:
                    multiindex_dim = dim_name
                    break

            # Get unique values of the coordinate and limit them
            coord_vals = np.unique(self.ds[coord].values)[:size]

            if multiindex_dim:
                # Avoid xarray MultiIndex level drop deprecation from where(..., drop=True).
                mask = np.isin(self.ds[coord].values, coord_vals)
                lim_ds = self.ds.isel({multiindex_dim: mask})
            elif coord not in self.ds.indexes:
                # Non-indexed coord case.
                mask = self.ds[coord].isin(coord_vals)
                lim_ds = self.ds.where(mask, drop=True)
            else:
                # Regular dimension or indexed coordinate case
                lim_ds = self.ds.sel({coord: coord_vals})
        else:
            raise ValueError(f"Coordinate '{coord}' not found in dataset dimensions or coordinates")

        prep_ds = XarrayPreppedDataset(lim_ds, self.dataset.training_metadata)
        # Extract integer from PRNG key if needed
        lim_dl = DataLoader(prep_ds, self.batch_size, self.shuffle, self.drop_last, self.pad_last, key=self.key, fill_last=self.fill_last)

        return lim_dl

    @property
    def indices(self):
        return np.arange(len(self.dataset))

    @property
    def ds(self) -> xr.Dataset:
        return self.dataset.ds

    @property
    def metrics(self) -> dict:
        out = {"n_samples": self.dataset.n_samples, "n_GB": self.dataset.ds.nbytes / 1e9}
        return out

    @property
    def metadata(self) -> TrainingMetadata:
        return self.dataset.training_metadata


def ds_to_dict_jnp(ds: xr.Dataset) -> dict[str, Array]:
    return {var: jnp.asarray(ds[var].values) for var in ds.data_vars}


def episode_and_time_dims(ds: xr.Dataset, episode_var_name: str, time_var_name: str) -> tuple[str, str]:
    """Given a dataset and the names of the episode and time variables, extract the dimension names of these variables and check that they are consistent.

    Args:
        ds (xr.Dataset): Dataset containing the episode and time variables.
        episode_var_name (str): Name of the episode variable.
        time_var_name (str): Name of the time variable.

    Returns:
        tuple[str, str]: The dimension names of the episode and time variables.
    """
    # Extract the dimension of the episode variable and make sure it is one-dimensional.
    episode_coord = ds[episode_var_name]
    episode_var_dims = list(episode_coord.sizes.keys())
    assert len(episode_var_dims) == 1, f"Expected one dimension for episode var {episode_coord}"
    episode_var_dim = episode_var_dims[0]

    # Extract the dimension of the time variable.
    time_coord = ds[time_var_name]
    time_var_dims = set(time_coord.sizes.keys())

    time_var_dims_minus_episode = [d for d in time_var_dims if d != episode_var_dim]

    assert len(time_var_dims_minus_episode) == 1, (
        f"For time var {time_coord}, expected one dimension besides the episode dimension, got {time_var_dims_minus_episode}"
    )
    time_var_dim = time_var_dims_minus_episode[0]
    return episode_var_dim, time_var_dim


def _drop_nan_and_repad(ds_orig, time_var_dim, how, subset):
    """Given a dataset composed of a SINGLE episode, drop time slices where NaNs are present according to the specified method,
    and then pad the end of the episode with NaNs to maintain the original length in the time dimension.
    Note: data is not dropped and padded independently between episodes, so this function should only be applied with ds.groupby(episode_dim).map()
    """
    original_size = ds_orig.sizes[time_var_dim]
    ds_cleaned = ds_orig.dropna(time_var_dim, how=how, subset=subset)
    new_size = ds_cleaned.sizes[time_var_dim]
    if new_size < original_size:
        n_pad = original_size - new_size
        ds_padded = ds_cleaned.pad({time_var_dim: (0, n_pad)}, constant_values=np.nan)
        if time_var_dim in ds_orig.indexes:
            # An index on the time dimension only labels positions here (a 1D time expanded along the episodes gets one).
            # The kept slices move up to the front, so the episode keeps the labels it had:
            # the padded index skips the dropped positions and ends in one NaN per dropped slice,
            # and combining the episodes aligns on it, which puts the dropped slices back or fails on the repeated NaN.
            # Only the index variable is assigned, any other coordinate on the dimension stays with its slices.
            ds_padded = ds_padded.assign_coords({time_var_dim: ds_orig[time_var_dim].variable})
        return ds_padded
    else:
        return ds_cleaned


def _without_trailing_nan_slices(ds: xr.Dataset, time_dim: str, subset: typing.Iterable[str]) -> xr.Dataset:
    """Cut the time dimension after the last slice where any of the subset variables holds a value in any episode.

    The slices after it are padding.
    A slice before it that is NaN in every episode is a gap in time and stays a step,
    so no sample holds steps from both sides of it.
    """
    mask_slice_valued = np.zeros(ds.sizes[time_dim], dtype=bool)
    for name in subset:
        da = ds[name]
        if time_dim not in da.dims:
            continue
        other_dims = [dim for dim in da.dims if dim != time_dim]
        da_valued = da.notnull()
        da_slice_valued = da_valued.any(other_dims)
        mask_slice_valued |= da_slice_valued.values
    mask_trailing_nan = contiguous_true_end_of_axis_mask(~mask_slice_valued, axis=0)
    n_slices_kept = mask_slice_valued.size - int(mask_trailing_nan.sum())
    return ds.isel({time_dim: slice(0, n_slices_kept)})


def _padded_for_last_window(ds: xr.Dataset, time_dim: str, segment_length: int, segment_stride: int) -> xr.Dataset:
    """Pad the end of the time dimension with NaN so that a whole window starts at every stride up to the last time step.

    xbatcher only makes whole windows, so without the padding the steps after the last whole window are in no sample.
    The padded slices are NaN, as the slices after the end of a short episode are.
    A variable that can hold neither a NaN nor a NaT repeats its last slice instead and keeps its dtype.
    """
    n_times = ds.sizes[time_dim]
    last_window_start = ((n_times - 1) // segment_stride) * segment_stride
    n_pad = last_window_start + segment_length - n_times
    if n_pad <= 0:
        return ds
    pad_width = {time_dim: (0, n_pad)}
    ds_padded = ds.pad(pad_width)
    for name, variable in ds.variables.items():
        holds_nan = variable.dtype.kind in "fcmM"
        if time_dim not in variable.dims or holds_nan:
            continue
        ds_padded[name] = variable.pad(pad_width, mode="edge")
    return ds_padded


def _check_segment_arguments(segment_length: int | None, segment_overlap: int, max_padding_fraction: float) -> None:
    """Raise for a segment overlap or a padding fraction that no set of samples exists for"""
    if not 0 <= max_padding_fraction <= 1:
        raise ValueError(f"max_padding_fraction must be from 0 to 1. Got {max_padding_fraction}.")
    if segment_length is None and segment_overlap != 0:
        raise ValueError("segment_overlap should be 0 when segment_length is None.")
    if segment_length is not None and not 0 <= segment_overlap < segment_length:
        raise ValueError(
            f"segment_overlap must be at least 0 and less than segment_length. Got overlap {segment_overlap} and length {segment_length}."
        )


def _samples_within_padding_limit(sample_ds: xr.Dataset, time_coord: str, time_dim: str, max_padding_fraction: float) -> xr.Dataset:
    """Drop the samples with too much padding, before the end of every sample is forward-filled.

    The padding of a sample is its time steps without a valid time, the steps after the end of its episode.
    A sample is dropped when more than max_padding_fraction of its time steps are padding.
    A sample holding a single valid time step is always dropped:
    the last step of its episode alone spans no time, so a loss integrated over time gets nothing from it.
    """
    n_times = sample_ds.sizes[time_dim]
    n_valid_times = sample_ds[time_coord].notnull().sum(time_dim).values
    n_padded_times = n_times - n_valid_times
    mask_single_step = n_valid_times == 1
    mask_over_padded = (n_valid_times > 1) & (n_padded_times > max_padding_fraction * n_times)
    mask_dropped = mask_single_step | mask_over_padded
    if not mask_dropped.any():
        return sample_ds
    n_single_step = int(mask_single_step.sum())
    n_over_padded = int(mask_over_padded.sum())
    logger.info(
        f"Dropped {n_single_step} samples holding a single valid time step, the last step of their episode, "
        f"and {n_over_padded} samples with more than {max_padding_fraction:.0%} of their {n_times} time steps padded."
    )
    return sample_ds.isel({DEFAULT_SAMPLE_DIM: ~mask_dropped})


def _count_interior_dropped_slices(
    ds: xr.Dataset, episode_dim: str, time_dim: str, how: str, subset: typing.Iterable[str]
) -> tuple[int, int]:
    """Count the time slices a NaN drop takes from inside the episodes, and the episodes it takes one from.

    A slice dropped before the first or after the last complete slice of an episode only shortens the episode,
    since the slices holding a NaN are trimmed from both ends afterwards.
    One dropped from between complete slices leaves a longer time step across the gap.
    The slices counted as dropped are those Dataset.dropna drops from each episode along time_dim.
    """
    count_valid = xr.zeros_like(ds[episode_dim], dtype=np.int64)
    size_per_slice = 0
    for name in subset:
        variable = ds[name]
        if time_dim not in variable.dims:
            continue
        dims_reduced = [dim for dim in variable.dims if dim not in (episode_dim, time_dim)]
        count_valid_variable = variable.count(dims_reduced)
        count_valid = count_valid + count_valid_variable
        size_per_slice += math.prod(variable.sizes[dim] for dim in dims_reduced)
    if time_dim not in count_valid.dims:
        return 0, 0
    count_valid_values = count_valid.transpose(episode_dim, time_dim).values
    mask_complete = count_valid_values == size_per_slice
    mask_dropped = ~mask_complete if how == "any" else count_valid_values == 0
    mask_complete_reversed = mask_complete[:, ::-1]
    complete_at_or_before = np.maximum.accumulate(mask_complete, axis=1)
    complete_at_or_after = np.maximum.accumulate(mask_complete_reversed, axis=1)[:, ::-1]
    mask_interior_dropped = mask_dropped & complete_at_or_before & complete_at_or_after
    mask_episode_with_gap = mask_interior_dropped.any(axis=1)
    n_slices = int(mask_interior_dropped.sum())
    n_episodes = int(mask_episode_with_gap.sum())
    return n_slices, n_episodes


def _backfilled_along_axis(values: np.ndarray, axis: int) -> np.ndarray:
    """Values with every NaN replaced by the next value further along an axis that is not NaN, a NaN without one is kept"""
    is_nan = np.isnan(values)
    if not is_nan.any():
        return values
    axis_length = values.shape[axis]
    positions_shape = [1] * values.ndim
    positions_shape[axis] = axis_length
    positions = np.arange(axis_length).reshape(positions_shape)
    valid_positions = np.where(is_nan, axis_length - 1, positions)
    valid_positions_reversed = np.flip(valid_positions, axis=axis)
    next_valid_positions_reversed = np.minimum.accumulate(valid_positions_reversed, axis=axis)
    next_valid_positions = np.flip(next_valid_positions_reversed, axis=axis)
    return np.take_along_axis(values, next_valid_positions, axis=axis)


def _checked_history_vars(ds: xr.Dataset, history_vars: list[str] | None, history_length: int, training_vars: set[str]) -> list[str]:
    """History variables of a time-dependent dataloader as a list without repeats, empty for None, after checking them against the dataset"""
    if not history_vars:
        return []
    if history_length < 1:
        raise ValueError(f"history_length must be at least 1 with history_vars. Got {history_length}.")
    history_vars_untrained = sorted(set(history_vars) - training_vars)
    if history_vars_untrained:
        raise ValueError(f"history_vars must be among the input, target, state_init, and extra vars. Got {history_vars_untrained}.")
    history_names = {f"{history_var}{HISTORY_VAR_SUFFIX}" for history_var in history_vars} | {HISTORY_VALID_VAR}
    dataset_names = set(ds.variables)
    history_names_taken = sorted(history_names & dataset_names)
    if history_names_taken or DEFAULT_HISTORY_DIM in ds.dims:
        raise ValueError(f"The dataset already holds the history variables {history_names_taken} or the dimension {DEFAULT_HISTORY_DIM}.")
    history_vars_unique = dict.fromkeys(history_vars)
    return list(history_vars_unique)


def sample_history_variables(
    ds_episodes: xr.Dataset,
    history_vars: list[str],
    history_length: int,
    episode_dim: str,
    time_dim: str,
    sample_episode_positions: np.ndarray,
    sample_start_positions: np.ndarray,
    squeezed_dims: typing.Sequence[str] = (),
) -> dict[str, tuple[tuple[str, ...], np.ndarray]]:
    """History of samples that start at given time positions of their episodes: the history_length time steps before each start.

    Each history variable "<var>_history" has dims (sample, history, *other dims of var), most recent step last.
    Before the first time step of the episode the history repeats that first step.
    A NaN in the history takes the next later value that is not NaN, at the latest the first step of the sample.
    HISTORY_VALID_VAR has dims (sample, history) and is True on the rows that are neither of those:
    a step of the episode where every history variable held a value.

    Args:
        ds_episodes (xr.Dataset): The episodes the samples start in, on (episode_dim, time_dim, ...)
        history_vars (list[str]): Names of the variables to return the history of
        history_length (int): Number of time steps in the history
        episode_dim (str): Name of the episode dimension of ds_episodes
        time_dim (str): Name of the time dimension of ds_episodes
        sample_episode_positions (np.ndarray): Position of the episode of every sample along episode_dim
        sample_start_positions (np.ndarray): Position of the first step of every sample along time_dim.
            No history variable may hold a NaN at that step, or the backfill leaves a NaN in the history.
        squeezed_dims (Sequence[str], optional): Dimensions of size 1 to squeeze out of the history, defaults to ()

    Returns:
        dict[str, tuple[tuple[str, ...], np.ndarray]]: Dims and values of every history variable and of HISTORY_VALID_VAR, by name.
            Empty without history_vars.
    """
    if not history_vars:
        return {}
    history_vars_without_time = [v for v in history_vars if not {episode_dim, time_dim} <= set(ds_episodes[v].dims)]
    if history_vars_without_time:
        raise ValueError(f"history_vars must vary over the episodes and over time. Got {history_vars_without_time}.")
    # A negative position would index from the end without an error
    n_episodes, n_times = ds_episodes.sizes[episode_dim], ds_episodes.sizes[time_dim]
    mask_episode_outside = (sample_episode_positions < 0) | (sample_episode_positions >= n_episodes)
    mask_start_outside = (sample_start_positions < 0) | (sample_start_positions >= n_times)
    if mask_episode_outside.any() or mask_start_outside.any():
        raise ValueError(
            f"{int(mask_episode_outside.sum())} samples are in no episode of the {n_episodes} "
            f"and {int(mask_start_outside.sum())} start outside the {n_times} time steps."
        )

    # One more step than the history, the first step of the sample, which holds no NaN and so ends every backfill
    window_offsets = np.arange(-history_length, 1)
    window_positions_unclipped = sample_start_positions[:, None] + window_offsets[None, :]
    mask_in_episode = window_positions_unclipped[:, :-1] >= 0
    window_positions = np.maximum(window_positions_unclipped, 0)

    history_variables = {}
    mask_measured = np.ones_like(mask_in_episode)
    for history_var in history_vars:
        da_episodes = ds_episodes[history_var].transpose(episode_dim, time_dim, ...)
        episode_values = da_episodes.values
        window_values = episode_values[sample_episode_positions[:, None], window_positions]
        mask_nan = np.isnan(window_values[:, :-1])
        other_axes = tuple(range(2, mask_nan.ndim))
        mask_nan_row = mask_nan.any(axis=other_axes)
        mask_measured &= ~mask_nan_row
        window_values = _backfilled_along_axis(window_values, axis=1)
        history_values = window_values[:, :-1]
        other_dims = da_episodes.dims[2:]
        da_history = xr.DataArray(history_values, dims=(DEFAULT_SAMPLE_DIM, DEFAULT_HISTORY_DIM, *other_dims))
        other_dims_squeezed = [dim for dim in other_dims if dim in squeezed_dims]
        da_history = da_history.squeeze(other_dims_squeezed)
        history_variables[f"{history_var}{HISTORY_VAR_SUFFIX}"] = (da_history.dims, da_history.values)
    history_valid = mask_in_episode & mask_measured
    history_variables[HISTORY_VALID_VAR] = ((DEFAULT_SAMPLE_DIM, DEFAULT_HISTORY_DIM), history_valid)
    return history_variables


def _sample_history(
    ds_episodes: xr.Dataset,
    sample_ds: xr.Dataset,
    history_vars: list[str],
    history_length: int,
    episode_dim: str,
    time_dim: str,
    segment_stride: int,
    squeezed_dims: list[str],
) -> xr.Dataset:
    """Attach to every sample the past of its episode: the history_length time steps before the first step of the sample.
    TODO(ZanderKeith): Make a notebook on why this is necessary for time-dependent module training

    Sample k of an episode starts at time position k * segment_stride of ds_episodes, so the positions are exact.
    The variables are those of sample_history_variables.

    Args:
        ds_episodes (xr.Dataset): The episodes the samples were segmented from, on (episode_dim, time_dim, ...).
        sample_ds (xr.Dataset): The samples, with the episode and the segment index as levels of the sample index.
        history_vars (list[str]): Names of the variables to attach the history of.
        history_length (int): Number of time steps in the history.
        episode_dim (str): Name of the episode dimension of ds_episodes.
        time_dim (str): Name of the time dimension of ds_episodes.
        segment_stride (int): Number of time steps between the starts of two consecutive segments of an episode.
        squeezed_dims (list[str]): Dimensions of size 1 that were squeezed out of sample_ds.

    Returns:
        xr.Dataset: sample_ds with the history variables added.
    """
    if not history_vars:
        return sample_ds
    episode_index = ds_episodes.get_index(episode_dim)
    sample_episode_labels = sample_ds[episode_dim].values
    sample_episode_positions = episode_index.get_indexer(sample_episode_labels)
    sample_segment_idxs = sample_ds[SEGMENT_INDEX_LEVEL].values
    sample_start_positions = sample_segment_idxs * segment_stride
    history_variables = sample_history_variables(
        ds_episodes=ds_episodes,
        history_vars=history_vars,
        history_length=history_length,
        episode_dim=episode_dim,
        time_dim=time_dim,
        sample_episode_positions=sample_episode_positions,
        sample_start_positions=sample_start_positions,
        squeezed_dims=squeezed_dims,
    )
    return sample_ds.assign(history_variables)


def make_standard_dataloaders(
    ds: xr.Dataset,
    time_coord: str,
    episode_coord: str,
    input_vars: list[str],
    target_vars: list[str],
    split_fracs: typing.Sequence[float] = (0.6, 0.2, 0.2),
    key: int = 42,
    convert_xr_to_jnp: bool = True,
    extra_vars: list[str] | None = None,
    state_init_vars: list[str] | None = None,
    batch_size: int | None = None,
    segment_length: int | None = None,
    segment_overlap: int | None = 0,
    nan_handling: str = "drop_slice_all",
    history_vars: list[str] | None = None,
    history_length: int = 0,
) -> typing.Sequence[DataLoader]:
    """Create standard training, validation, and test DataLoaders from a single dataset by splitting along the episode dimension.

    Args:
        ds (xr.Dataset): Input dataset.
        time_coord (str): Name of the time coordinate variable.
        episode_coord (str): Name of the episode coordinate variable (e.g. "shot" or "simulation").
        input_vars (list[str]): Names of the input variables that go into the model.
        target_vars (list[str]): Names of the target variables that the model predicts.
        split_fracs (typing.Sequence[float], optional): Fractions to split the dataset into. Should sum to 1.0. Defaults to (0.6, 0.2, 0.2).
        key (int, optional): Random seed for shuffling the dataset before splitting. Defaults to 42.
        convert_xr_to_jnp (bool, optional): Whether to convert the xarray dataset to a dictionary of jnp arrays before loading the data into the model. Defaults to True.
        extra_vars (list[str], optional): Names of additional variables to include in the dataset.
        state_init_vars (list[str], optional): Names of the variables required to initialize the state of the module.
        batch_size (int, optional): Number of samples in each batch. If None, load all samples in a single batch.
        segment_length (int, optional): Number of time steps used in each training segment. If None, then treat the full episode as a segment.
        segment_overlap (int, optional): Number of time steps that each segment overlaps with the previous segment. Defaults to 0.
        nan_handling (str, optional): Passed to make_time_dep_dataloader, see that function for details. Defaults to "drop_slice_all".
        history_vars (list[str], optional): Passed to make_time_dep_dataloader, see that function for details. Defaults to None.
        history_length (int, optional): Passed to make_time_dep_dataloader, see that function for details. Defaults to 0.
    Returns:
        typing.Sequence[DataLoader]: List of DataLoaders for training, validation, and testing.
    """

    episode_var_dim, _ = episode_and_time_dims(ds, episode_coord, time_coord)
    datasets = ds.popsim_ml.split_along_dim(episode_var_dim, split_fracs, key)

    return make_dataloaders(
        datasets=datasets,
        time_coord=time_coord,
        episode_coord=episode_coord,
        input_vars=input_vars,
        target_vars=target_vars,
        convert_xr_to_jnp=convert_xr_to_jnp,
        extra_vars=extra_vars,
        state_init_vars=state_init_vars,
        batch_size=batch_size,
        segment_length=segment_length,
        segment_overlap=segment_overlap,
        shuffle=[True if i == 0 else False for i in range(len(datasets))],
        nan_handling=nan_handling,
        history_vars=history_vars,
        history_length=history_length,
    )


def _broadcast_per_dataset(name: str, value, n_datasets: int, scalar_types: tuple[type, ...], none_default: list | None = None) -> list:
    """One value per dataset for a make_dataloaders argument.

    A scalar is repeated for every dataset, a sequence must have one entry per dataset,
    and None becomes none_default when one is given.
    """
    if value is None and none_default is not None:
        return none_default
    if isinstance(value, scalar_types):
        return [value] * n_datasets
    if isinstance(value, typing.Sequence) and not isinstance(value, str):
        if len(value) != n_datasets:
            raise ValueError(
                f"If {name} is provided as a sequence, it must have one value per dataset. Got {len(value)} values for {n_datasets} datasets."
            )
        return list(value)
    type_names = " or ".join(scalar_type.__name__ for scalar_type in scalar_types)
    raise ValueError(f"{name} must be of type {type_names}, or a sequence of them. Got {type(value)}")


def make_dataloaders(
    datasets: list[xr.Dataset],
    time_coord: str,
    episode_coord: str,
    input_vars: list[str],
    target_vars: list[str],
    convert_xr_to_jnp: bool = True,
    extra_vars: list[str] | None = None,
    state_init_vars: list[str] | None = None,
    batch_size: int | typing.Sequence[int | None] | None = None,
    segment_length: int | typing.Sequence[int | None] | None = None,
    segment_overlap: int | typing.Sequence[int | None] | None = 0,
    shuffle: bool | typing.Sequence[bool] | None = None,
    nan_handling: str | typing.Sequence[str] = "drop_slice_all",
    drop_last: bool | typing.Sequence[bool] = False,
    pad_last: bool | typing.Sequence[bool] = False,
    fill_last: bool | typing.Sequence[bool] = False,
    history_vars: list[str] | None = None,
    history_length: int = 0,
    max_padding_fraction: float | typing.Sequence[float] = 1.0,
) -> typing.Sequence[DataLoader]:
    """Create DataLoaders from a list of datasets. Each dataset is processed independently to create a DataLoader.

    `batch_size`, `segment_length`, `segment_overlap`, `shuffle`, `nan_handling`, `drop_last`, `pad_last`, `fill_last`, and `max_padding_fraction` may be provided as sequences of the same size as the number of datasets,
    in which case each dataset will be processed with the corresponding value from the sequence.
    If they are provided as a single value, that value will be used for all datasets.
    If `shuffle` is not provided, the first dataset will be shuffled and the rest will not be, which is a common pattern for train/val/test splits.

    Args:
        datasets (list[xr.Dataset]): List of datasets to create DataLoaders from.
        time_coord (str): Name of the time coordinate variable.
        episode_coord (str): Name of the episode coordinate variable (e.g. "shot" or "simulation").
        input_vars (list[str]): Names of the input variables that go into the model.
        target_vars (list[str]): Names of the target variables that the model predicts.
        convert_xr_to_jnp (bool, optional): Whether to convert the xarray dataset to a dictionary of jnp arrays before loading the data into the model. Defaults to True.
        extra_vars (list[str], optional): Names of additional variables to include in the dataset.
        state_init_vars (list[str], optional): Names of the variables required to initialize the state of the module.
        batch_size (int, typing.Sequence[int], optional): Number of samples in each batch. If None, load all samples in a single batch.
        segment_length (int, typing.Sequence[int], optional): Number of time steps used in each training segment. If None, then treat the full episode as a segment.
        segment_overlap (int, typing.Sequence[int], optional): Number of time steps that each segment overlaps with the previous segment. Defaults to 0.
        shuffle (bool, typing.Sequence[bool], optional): Whether to shuffle the samples in each DataLoader. If None, only the first DataLoader is shuffled.
        nan_handling (str, typing.Sequence[str], optional): Passed to make_time_dep_dataloader, see that function for details. Defaults to "drop_slice_all".
        drop_last (bool, typing.Sequence[bool], optional): Whether to drop the final partial batch so all batches have the same shape. Defaults to False.
        pad_last (bool, typing.Sequence[bool], optional): Whether to pad the final partial batch by repeating the last sample so all batches have the same shape. Consumers must trim the padded duplicates before aggregating. Defaults to False.
        fill_last (bool, typing.Sequence[bool], optional): Whether to fill the final partial batch with samples drawn at random from the rest of the epoch, so every batch is full and every sample counts. Meant for training. Defaults to False.
        history_vars (list[str], optional): Passed to make_time_dep_dataloader for every dataset, see that function for details. Defaults to None.
        history_length (int, optional): Passed to make_time_dep_dataloader for every dataset, see that function for details. Defaults to 0.
        max_padding_fraction (float, typing.Sequence[float], optional): Passed to make_time_dep_dataloader, see that function for details. Defaults to 1.0.

    Returns:
        list[DataLoader]: List of DataLoaders created from the input datasets.
    """
    if state_init_vars is None and (segment_length is not None or segment_overlap != 0):
        raise ValueError(
            "segment_length and segment_overlap are only valid for making time-dependent dataloaders, when state_init_vars are provided"
        )
    if state_init_vars is None and history_vars:
        raise ValueError("history_vars are only valid for making time-dependent dataloaders, when state_init_vars are provided")
    if state_init_vars is None and max_padding_fraction != 1.0:
        raise ValueError("max_padding_fraction is only valid for making time-dependent dataloaders, when state_init_vars are provided")

    n_datasets = len(datasets)
    batch_size = _broadcast_per_dataset("batch_size", batch_size, n_datasets, (int,), none_default=[None] * n_datasets)
    segment_length = _broadcast_per_dataset("segment_length", segment_length, n_datasets, (int,), none_default=[None] * n_datasets)
    segment_overlap = _broadcast_per_dataset("segment_overlap", segment_overlap, n_datasets, (int,), none_default=[0] * n_datasets)
    # By default, only shuffle the first dataset.
    shuffle_first_only = [i == 0 for i in range(n_datasets)]
    shuffle = _broadcast_per_dataset("shuffle", shuffle, n_datasets, (bool,), none_default=shuffle_first_only)
    nan_handling = _broadcast_per_dataset("nan_handling", nan_handling, n_datasets, (str,))
    drop_last = _broadcast_per_dataset("drop_last", drop_last, n_datasets, (bool,))
    pad_last = _broadcast_per_dataset("pad_last", pad_last, n_datasets, (bool,))
    fill_last = _broadcast_per_dataset("fill_last", fill_last, n_datasets, (bool,))
    max_padding_fraction = _broadcast_per_dataset("max_padding_fraction", max_padding_fraction, n_datasets, (float, int))

    if state_init_vars is None:

        def dl_fun(ds_, batch_size, shuffle, drop_last, pad_last, fill_last):
            return make_time_indep_dataloader(
                ds=ds_,
                time_coord=time_coord,
                episode_coord=episode_coord,
                input_vars=input_vars,
                target_vars=target_vars,
                convert_xr_to_jnp=convert_xr_to_jnp,
                extra_vars=extra_vars,
                batch_size=batch_size,
                shuffle=shuffle,
                drop_last=drop_last,
                pad_last=pad_last,
                fill_last=fill_last,
            )

        return [
            dl_fun(ds_, batch_size, sh, dl_, pl, fl)
            for ds_, batch_size, sh, dl_, pl, fl in zip(datasets, batch_size, shuffle, drop_last, pad_last, fill_last, strict=True)
        ]
    else:

        def dl_fun(
            ds_, batch_size, segment_length, segment_overlap, shuffle, nan_handling, drop_last, pad_last, fill_last, max_padding_fraction
        ):
            return make_time_dep_dataloader(
                ds=ds_,
                time_coord=time_coord,
                episode_coord=episode_coord,
                state_init_vars=state_init_vars,
                input_vars=input_vars,
                target_vars=target_vars,
                convert_xr_to_jnp=convert_xr_to_jnp,
                extra_vars=extra_vars,
                segment_length=segment_length,
                segment_overlap=segment_overlap,
                batch_size=batch_size,
                shuffle=shuffle,
                nan_handling=nan_handling,
                drop_last=drop_last,
                pad_last=pad_last,
                fill_last=fill_last,
                history_vars=history_vars,
                history_length=history_length,
                max_padding_fraction=max_padding_fraction,
            )

        return [
            dl_fun(ds_, batch_size, seg_len, seg_overlap, sh, nan_handling, dl_, pl, fl, max_pad)
            for ds_, batch_size, seg_len, seg_overlap, sh, nan_handling, dl_, pl, fl, max_pad in zip(
                datasets,
                batch_size,
                segment_length,
                segment_overlap,
                shuffle,
                nan_handling,
                drop_last,
                pad_last,
                fill_last,
                max_padding_fraction,
                strict=True,
            )
        ]


def make_time_indep_dataloader(
    ds: xr.Dataset,
    time_coord: str,
    episode_coord: str,
    input_vars: list[str],
    target_vars: list[str],
    convert_xr_to_jnp: bool = True,
    extra_vars: list[str] | None = None,
    batch_size: int | None = None,
    shuffle: bool = True,
    generate_prng: bool = False,
    drop_last: bool = False,
    pad_last: bool = False,
    fill_last: bool = False,
) -> DataLoader:
    """Create a DataLoader for training tasks that do not require time dependence.

    Args:
        ds (xr.Dataset): Input dataset.
        time_coord (str): Name of the time coordinate variable.
        episode_coord (str): Name of the episode coordinate variable (e.g. "shot" or "simulation").
        input_vars (list[str]): Names of the input variables that go into the model.
        target_vars (list[str]): Names of the target variables that the model predicts.
        convert_xr_to_jnp (bool, optional): Whether to convert the xarray dataset to a dictionary of jnp arrays before loading the data into the model. Defaults to True.
        extra_vars (list[str], optional): Names of additional variables to include in the dataset. Defaults to None.
        batch_size (int, optional): Number of samples in each batch. If None, load all samples in a single batch. Defaults to None.
        shuffle (bool, optional): Whether to shuffle the samples. Defaults to True.
        generate_prng (bool, optional): Whether to generate a prng variable for each sample in the dataset. This is only valid if shuffle is True. Defaults to False.
        drop_last (bool, optional): Whether to drop the final partial batch so all batches have the same shape. Defaults to False.
        pad_last (bool, optional): Whether to pad the final partial batch by repeating the last sample. Defaults to False.
        fill_last (bool, optional): Whether to fill the final partial batch with samples drawn at random from the rest of the epoch. Defaults to False.

    Returns:
        DataLoader: DataLoader for training the model wrapping a XarrayPreppedDataset.
    """
    if extra_vars is None:
        extra_vars = []

    ds = ds[input_vars + target_vars + extra_vars]
    episode_var_dim, time_var_dim = episode_and_time_dims(ds, episode_coord, time_coord)

    # Load time coordinate into memory for consistency with time-dependent dataloader.
    # Must happen before the stack
    # (replacing a multi-index level coordinate after stacking is deprecated in xarray)
    if ds[time_coord].chunks is not None:
        ds[time_coord] = ds[time_coord].load()

    stacked_ds = ds.stack({DEFAULT_SAMPLE_DIM: (episode_var_dim, time_var_dim)})
    sample_ds = stacked_ds.dropna(DEFAULT_SAMPLE_DIM)
    n_slots = stacked_ds.sizes[DEFAULT_SAMPLE_DIM]
    n_samples = sample_ds.sizes[DEFAULT_SAMPLE_DIM]
    mask_valid_time = ds[time_coord].notnull()
    n_valid_times = int(mask_valid_time.sum())
    logger.info(
        f"Kept {n_samples} samples out of {n_slots} (episode, time) slots, {n_valid_times} of which hold a valid time. "
        "Every other slot holds a NaN in one of the variables."
    )
    sample_ds = sample_ds.transpose(DEFAULT_SAMPLE_DIM, ...)

    if batch_size is None:
        batch_size = len(sample_ds[DEFAULT_SAMPLE_DIM])

    train_meta = TrainingMetadata(
        sample_coord=DEFAULT_SAMPLE_DIM,
        sample_dim=DEFAULT_SAMPLE_DIM,
        input_vars=input_vars,
        target_vars=target_vars,
        convert_xr_to_jnp=convert_xr_to_jnp,
        time_dep_metadata=None,
    )
    nan_report, nans_found = sample_ds.popsim_ml.generate_nan_report()

    if nans_found:
        logger.warning(f"NaNs found in dataset. NaN report: \n{nan_report}")

    prepped_ds = XarrayPreppedDataset(
        ds=sample_ds,
        training_metadata=train_meta,
    )

    dl = DataLoader(
        dataset=prepped_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        pad_last=pad_last,
        fill_last=fill_last,
        generate_prng=generate_prng,
    )
    return dl


def make_time_dep_dataloader(
    ds: xr.Dataset,
    time_coord: str,
    episode_coord: str,
    state_init_vars: list[str],
    input_vars: list[str],
    target_vars: list[str],
    convert_xr_to_jnp: bool = True,
    extra_vars: list[str] | None = None,
    segment_length: int | None = None,
    segment_overlap: int = 0,
    batch_size: int | None = None,
    shuffle: bool = True,
    generate_prng: bool = False,
    nan_handling: str = "drop_slice_all",
    drop_last: bool = False,
    pad_last: bool = False,
    fill_last: bool = False,
    history_vars: list[str] | None = None,
    history_length: int = 0,
    max_padding_fraction: float = 1.0,
) -> DataLoader:
    """Given a multi-episode time series dataset, generate a DataLoader. This function does some pre-processing, and you should expect the resultant data to have the following properties:
        1 (optionally). Time slices where any of the input/target/state/extra vars are NaN are dropped
        - How this is handled is determined by the `nan_handling` argument. "drop_slice_any" and "drop_slice_all" will remove time slices with any or all NaNs respectively (note that this will cause inconsistent timesteps), while "drop_segment" will keep all time slices but drop samples containing NaNs after segmenting (loses more data but maintains consistent timesteps).
        2. The data is segmented into samples of length `segment_length` with `segment_overlap` overlap.
        - A sample starts every `segment_length - segment_overlap` steps up to the last step of the episode,
        so the samples of an episode do not depend on the lengths of the other episodes.
        - A `segment_length` longer than the time axis gives one sample per episode, padded to that length.
        3. Incomplete samples at the end of the episode have their data and times forward-filled.
        - With a `segment_length`, a sample holding a single valid time step, the last step of its episode alone, is dropped,
        since it spans no time.
        - With a `segment_length`, a sample with more than `max_padding_fraction` of its time steps forward-filled is dropped.
        - Without one, every episode is one sample padded to the longest episode, and none is dropped for its padding.
        - Each filled time is one time_epsilon after the time before it,
        and the simple Euler and discrete steppers hold the state over those steps.
        4. Samples where input/target/state/extra vars contain NaN are dropped, or error is raised.
        5 (optionally). Every sample carries the past of its episode in the variables "<var>_history" of the `history_vars`,
        which are handed to the state initialization beside the first time step of the state_init_vars.
        - Dims are (sample, history, *other dims of var): the `history_length` time steps before the first step of the sample, most recent last.
        - A sample that starts mid-episode gets the steps of the episode before it, whatever the segment length and overlap.
        - Before the first time step of the episode the history repeats that first step, so a sample at the start of an episode gets it `history_length` times.
        - A NaN in the past (a gap kept by "drop_segment") takes the next later value that is not NaN. The history never holds a NaN.
        - The bool variable "history_valid" on (sample, history) goes with them: True on the rows that are steps of the episode
        where every history variable held a value, False on the repeats of the first step and on the filled NaN rows.
        - Time slices dropped by "drop_slice_any" or "drop_slice_all" are not steps, in the history as in the samples.

    Args:
        ds (xr.Dataset): Input dataset.
        time_coord (str): Name of the time coordinate variable.
        episode_coord (str): Name of the episode coordinate variable (e.g. "shot" or "simulation").
        state_init_vars (list[str]): Names of the variables required to initialize the state of the module.
        input_vars (list[str]): Names of the variables to be fed into the "Inputs" structure of the module.
        target_vars (list[str]): Names of the target variables that the module predicts.
        convert_xr_to_jnp (bool, optional): Whether to convert the xarray dataset to a dictionary of jnp arrays before loading the data into the model. Defaults to True.
        extra_vars (list[str], optional): Names of additional variables to include in the dataset. Defaults to None.
        segment_length (typing.Optional[int], optional): Number of time steps used in each training segment. If None, then treat the full episode as a segment. Defaults to None.
        segment_overlap (int): Number of time steps that each segment overlaps with the previous segment. Defaults to 0.
        batch_size (int, optional): Number of samples in each batch. If None, load all samples in a single batch. Defaults to None.
        shuffle (bool, optional): Whether to shuffle the samples. Defaults to True.
        generate_prng (bool, optional): Whether to generate a prng variable for each sample in the dataset. This is only valid if shuffle is True. Defaults to False.
        nan_handling (str, optional): Method for handling NaN values in the dataset. If "drop_slice_all", time slices where all of the vars are NaN are dropped, and if NaNs remain raises ValueError. If "drop_slice_any", time slices where any of the vars are NaN are dropped. If "drop_segment", samples containing NaNs are dropped. Defaults to "drop_slice_all".
        drop_last (bool, optional): Whether to drop the final partial batch so all batches have the same shape. Defaults to False.
        pad_last (bool, optional): Whether to pad the final partial batch by repeating the last sample. Defaults to False.
        fill_last (bool, optional): Whether to fill the final partial batch with samples drawn at random from the rest of the epoch. Defaults to False.
        history_vars (list[str], optional): Names of the variables whose past is attached to every sample, each one of the input/target/state/extra vars. Defaults to None.
        history_length (int, optional): Number of time steps in the history, at least 1 with history_vars. Defaults to 0.
        max_padding_fraction (float, optional): Largest fraction of the time steps of a sample that may be forward-filled padding, from 0 to 1.
            A sample at the end of an episode with more padding is dropped.
            Only applies with a `segment_length`.
            Defaults to 1.0, which keeps every sample with at least 2 valid time steps.

    Returns:
        DataLoader: DataLoader for training the model wrapping a XarrayPreppedDataset.
    """
    if extra_vars is None:
        extra_vars = []

    _check_segment_arguments(segment_length, segment_overlap, max_padding_fraction)

    assert time_coord in ds.coords, f"Time coordinate {time_coord} not found in dataset."
    assert episode_coord in ds.coords, f"Episode coordinate {episode_coord} not found in dataset."

    if nan_handling not in ["drop_slice_all", "drop_slice_any", "drop_segment"]:
        raise ValueError(
            f"Invalid nan_handling method {nan_handling}. Must be one of 'drop_slice_all', 'drop_slice_any', or 'drop_segment'."
        )

    training_vars = set(input_vars + target_vars + state_init_vars + extra_vars)
    ds = ds[training_vars]
    history_vars = _checked_history_vars(ds, history_vars, history_length, training_vars)
    history_var_names = [f"{history_var}{HISTORY_VAR_SUFFIX}" for history_var in history_vars]
    if history_vars:
        history_var_names.append(HISTORY_VALID_VAR)
    episode_var_dim, time_var_dim = episode_and_time_dims(ds, episode_coord, time_coord)

    # If dataset has 1D time, expand to 2D along the shot dimension.
    if episode_var_dim not in ds[time_coord].dims:
        ds, time_var_dim = expand_time_dim(ds, episode_var_dim, time_coord, f"{time_var_dim}_slice")

    if nan_handling in ("drop_slice_all", "drop_slice_any"):
        # "drop_slice_all" drops the time slices where all of the training vars are NaN, and any NaN left raises an error later.
        # "drop_slice_any" drops the time slices where any of the training vars are NaN.
        how = "all" if nan_handling == "drop_slice_all" else "any"
        n_interior_slices, n_interior_episodes = _count_interior_dropped_slices(ds, episode_var_dim, time_var_dim, how, training_vars)
        if n_interior_slices > 0:
            logger.warning(
                f"nan_handling={nan_handling!r} dropped {n_interior_slices} time slices from between kept slices of {n_interior_episodes} episodes. "
                "The time step across each gap is longer than the others, "
                "and a module that advances a fixed time per call (StepperType.DISCRETE) falls behind the targets after it."
            )
        ds = ds.groupby(episode_var_dim).map(lambda episode: _drop_nan_and_repad(episode, time_var_dim, how=how, subset=training_vars))

    # Shift each episode to remove time slices where any nan is present at the start
    ds = shift_time_to_not_nan(
        ds, episode_dim=episode_var_dim, time_coord=time_coord, time_dim=time_var_dim, how="any", subset=training_vars
    )
    # Set the time coordinate to NaN after the last non-NaN time slice in each episode
    ds = trim_time_to_not_nan(
        ds, episode_dim=episode_var_dim, time_coord=time_coord, time_dim=time_var_dim, how="any", subset=training_vars
    )
    # Reduce the size of the dataset by cutting the padding after the last time slice that holds a value in any episode
    ds = _without_trailing_nan_slices(ds, time_var_dim, training_vars)

    # Construct the model_dims dictionary to define the input dimension the model will see.
    # We want the model to see a fixed number of time steps and data from a single episode.
    # However, we want to keep all other dimensions the same.
    non_episode_time_dims = {k: v for k, v in ds.sizes.items() if k not in [episode_var_dim, time_var_dim]}

    segments_episodes = segment_length is not None
    if segment_length is None:
        # If the segment length is not specified, use the full episode as the segment.
        segment_length = ds.sizes[time_var_dim]

    model_dims = {time_var_dim: segment_length} | non_episode_time_dims
    segment_stride = segment_length - segment_overlap
    ds = _padded_for_last_window(ds, time_var_dim, segment_length, segment_stride)

    # Use a first call to Xbatcher to segment the episodes to the desired length and create a dataset with dimensions
    # (sample, time, other_dims).
    sample_ds = next(
        iter(
            xbatcher.BatchGenerator(
                ds, input_dims=model_dims, input_overlap={time_var_dim: segment_overlap}, concat_input_dims=True, preload_batch=False
            )
        )
    )

    def _restore_non_episode_time_dims(sample_ds, non_episode_time_dims):
        """Restore the original names of the non-episode time dimensions in the sample dataset

        The BatchGenerator adds "_input" to every input dimension to avoid name collisions in the patches
        (Consider the case where time is [1, 2, 3] and gets segmented into [1, 2] and [2, 3])
        That is only needed for the windowed time dimension, whose coords differ per patch.
        Non-windowed dims span the full dimension with identical coords in every patch,
        so they can be restored to their original names for everything downstream to use.
        """

        for dim in non_episode_time_dims:
            suffixed_dim = f"{dim}_input"
            if suffixed_dim in sample_ds.dims:
                if dim in sample_ds.coords:
                    # The BatchGenerator demoted the original dim coordinate onto the suffixed dim.
                    # Swapping promotes it back to an indexed dimension coordinate.
                    sample_ds = sample_ds.swap_dims({suffixed_dim: dim})
                else:
                    sample_ds = sample_ds.rename({suffixed_dim: dim})
        return sample_ds

    sample_ds = _restore_non_episode_time_dims(sample_ds, non_episode_time_dims)

    time_dim_sample_ds = f"{time_var_dim}_input"

    # Drop samples made from the batching process where the data is all NaN.
    sample_ds = sample_ds.dropna(DEFAULT_SAMPLE_DIM, how="all", subset=training_vars)

    # Squeeze the sample_ds to get rid of extraneous dimensions.
    # For example, when "segment_length=1", we get rid of the "time" dimension.
    # The sample dimension stays, a dataset can hold a single sample.
    extraneous_dims = [dim for dim, size in sample_ds.sizes.items() if size == 1 and dim != DEFAULT_SAMPLE_DIM]
    sample_ds = sample_ds.squeeze(extraneous_dims)

    # A whole episode as the sample is padded to the longest episode, which says nothing about the episode
    if segments_episodes:
        sample_ds = _samples_within_padding_limit(sample_ds, time_coord, time_dim_sample_ds, max_padding_fraction)

    # Forward fill the end of each sample along the time dimension to handle segments with unequal lengths.
    # This is distinct from forward-filling the whole dataset because this set of nans are artificially created via the segmenting process.
    sample_ds = ffill_end_of_time_padding(sample_ds, time_coord, time_dim_sample_ds)

    # This always needs to get run to ensure there are no NaNs in the resulting samples
    nan_report, nans_found = sample_ds.popsim_ml.generate_nan_report()
    if nans_found:
        if nan_handling == "drop_slice_all":
            raise ValueError(
                f"NaN values found in dataset after dropping time slices where all training vars are NaN.\n\
                NaN report: \n{nan_report}\n\
                Consider using a different nan_handling method or preprocessing the dataset to handle NaNs before passing to dataloader creation."
            )

        # Drop samples where any remaining data is NaN
        original_n_samples = sample_ds.sizes[DEFAULT_SAMPLE_DIM]
        sample_ds = sample_ds.dropna(DEFAULT_SAMPLE_DIM, how="any", subset=training_vars)
        n_dropped_samples = original_n_samples - sample_ds.sizes[DEFAULT_SAMPLE_DIM]
        logger.warning(
            f"Dropped {n_dropped_samples} out of {original_n_samples} samples with NaNs after segmenting and padding.\n\
            NaN report: \n{nan_report}\n\
            Consider preprocessing the dataset to handle NaNs before passing to dataloader creation.",
            stacklevel=2,
        )
        if sample_ds.sizes[DEFAULT_SAMPLE_DIM] == 0:
            raise ValueError("All samples were dropped due to NaN values. Cannot create DataLoader.")

    sample_ds = _sample_history(
        ds_episodes=ds,
        sample_ds=sample_ds,
        history_vars=history_vars,
        history_length=history_length,
        episode_dim=episode_var_dim,
        time_dim=time_var_dim,
        segment_stride=segment_stride,
        squeezed_dims=extraneous_dims,
    )

    if batch_size is None:
        batch_size = len(sample_ds[DEFAULT_SAMPLE_DIM])

    train_meta = TrainingMetadata(
        sample_coord=DEFAULT_SAMPLE_DIM,
        sample_dim=DEFAULT_SAMPLE_DIM,
        input_vars=input_vars,
        target_vars=target_vars,
        convert_xr_to_jnp=convert_xr_to_jnp,
        time_dep_metadata=TrainingMetadata.TimeDepMetadata(
            state_init_vars=state_init_vars, time_coord=time_coord, time_dim=time_dim_sample_ds, history_vars=history_var_names
        ),
    )

    prepped_ds = XarrayPreppedDataset(
        ds=sample_ds,
        training_metadata=train_meta,
    )

    dl = DataLoader(
        dataset=prepped_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        pad_last=pad_last,
        fill_last=fill_last,
        generate_prng=generate_prng,
    )
    return dl


def ffill_end_of_time_padding(ds: xr.Dataset, time_coord: str, time_dim: str) -> xr.Dataset:
    """The segmenting process results in nan-padding to handle segments with unequal lengths. This function forward-fills in the nan-padding at the end of the time dimension.

    Args:
        ds (xr.Dataset): dataset with nan-padding at the end of the time dimension.
        time_coord (str): time coordinate variable.
        time_dim (str): time dimension.

    Returns:
        xr.Dataset: dataset with nan-padding at the end of the time dimension filled in.
    """

    # For some reason, if we don't reset the time coordinate, in some cases the time coordinate is dropped
    # by the xr.where operation.
    ds = ds.reset_coords(time_coord)

    # xarray ffill and dataset variable assignment internally call drop_vars on MultiIndex level coords,
    # which triggers a DeprecationWarning unless the parent MultiIndex coord is also dropped.
    # Temporarily flatten the sample MultiIndex, perform all operations, then restore it.
    sample_index_names = None
    if DEFAULT_SAMPLE_DIM in ds.indexes:
        sample_index = ds.indexes[DEFAULT_SAMPLE_DIM]
        if getattr(sample_index, "names", None):
            sample_index_names = list(sample_index.names)
            ds = ds.reset_index(DEFAULT_SAMPLE_DIM)

    # Build the mask after index reset so coords on the mask don't reintroduce MultiIndex coords.
    time_axis = ds[time_coord].dims.index(time_dim)
    padding_mask = contiguous_true_end_of_axis_mask(ds[time_coord].isnull().values, axis=time_axis)
    padding_mask_da = xr.DataArray(padding_mask, dims=ds[time_coord].dims, coords=ds[time_coord].coords)

    ds = xr.where(padding_mask_da, ds.ffill(time_dim), ds)

    ds[time_coord] = pad_time_with_epsilon_xr(ds[time_coord].load(), time_dim)
    if DEFAULT_SAMPLE_DIM in ds[time_coord].dims:
        # Drop samples where time is all NaN.
        ds = ds.dropna(DEFAULT_SAMPLE_DIM, how="all", subset=[time_coord])

    # Restore the MultiIndex that was temporarily flattened above,
    # and put the time coordinate back
    if sample_index_names is not None:
        ds = ds.set_index({DEFAULT_SAMPLE_DIM: sample_index_names})
    ds = ds.set_coords(time_coord)
    return ds
