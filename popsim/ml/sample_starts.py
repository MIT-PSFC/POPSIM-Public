"""Initial states of the training samples of a time-dependent dataloader that differ from the measurement.

A training sample starts from the measured state at its first time step, so a model only trains on rollouts that start without an error.
A SampleStarts rewrites named state variables of the initial state of every training sample, anew in every pass:
- StartNoise: the measured state variable times a lognormal factor, which needs no rollout
- GeneralizedTeacherForcing: a mix of the measurement and the state the live model predicts for the first time step of the sample,
  from a rollout over every whole training episode at the start of the pass (sparse generalized teacher forcing, the data as demonstrator)

A DataLoader takes one as its sample_starts.
The history of a state variable that a sample carries (HISTORY_VAR_SUFFIX) takes the factor or the mix of its sample, row by row.
The inputs and the targets stay the measurements.
Every random draw is keyed by the seed and the epoch, so a resumed run draws what an uninterrupted one would.
"""

from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from loguru import logger

from popsim.ml._types import TrainableModel, TrainingMetadata
from popsim.ml.dataloading import HISTORY_VALID_VAR, HISTORY_VAR_SUFFIX, DataLoader, XarrayPreppedDataset
from popsim.ml.envs import ModuleEvalEnvInput
from popsim.ml.eval import eval_model_on_data
from popsim.utils import steps_advance_time

# Share of the measurement in a start that holds no prediction
MEASURED_SHARE = 1.0


def _sample_first_values(da: xr.DataArray, sample_dim: str) -> np.ndarray:
    """Values of da as a float64 numpy array, the sample dim first"""
    da_sample_first = da.transpose(sample_dim, ...)
    values = np.asarray(da_sample_first.data)
    return values.astype(np.float64)


def _per_sample(sample_values: np.ndarray, like: np.ndarray) -> np.ndarray:
    """sample_values [sample] or [sample, history] with trailing axes of length 1, so it broadcasts against like"""
    n_trailing_axes = like.ndim - sample_values.ndim
    return sample_values.reshape(sample_values.shape + (1,) * n_trailing_axes)


def _finite_over_trailing_axes(values: np.ndarray, n_leading_axes: int) -> np.ndarray:
    """True where every value over the axes after the first n_leading_axes is finite"""
    mask_finite = np.isfinite(values)
    trailing_axes = tuple(range(n_leading_axes, values.ndim))
    return mask_finite.all(axis=trailing_axes)


def _sample_times(ds: xr.Dataset, metadata: TrainingMetadata) -> np.ndarray:
    """Times of the samples of ds [sample, time], in the dtype the dataset holds them in"""
    sample_dim = metadata.sample_dim
    da_time = ds[metadata.time_dep_metadata.time_coord]
    if sample_dim not in da_time.dims:
        da_time = da_time.expand_dims({sample_dim: ds.sizes[sample_dim]})
    da_time_sample_first = da_time.transpose(sample_dim, metadata.time_dep_metadata.time_dim)
    return np.asarray(da_time_sample_first.data)


def _episode_keys(ds: xr.Dataset, episode_key_vars: Sequence[str], metadata: TrainingMetadata) -> list[tuple]:
    """Key of the episode of every sample of ds: its values of episode_key_vars, a variable over time read at the first time step"""
    time_dim = metadata.time_dep_metadata.time_dim
    key_columns = []
    for key_var in episode_key_vars:
        da_key = ds[key_var]
        if time_dim in da_key.dims:
            da_key = da_key.isel({time_dim: 0})
        if da_key.dims != (metadata.sample_dim,):
            raise ValueError(
                f"The episode key variable {key_var} must vary over the samples alone, or over the samples and time. Got {da_key.dims}."
            )
        key_values = np.asarray(da_key.data)
        key_column = key_values.tolist()
        key_columns.append(key_column)
    episode_keys = zip(*key_columns, strict=True)
    return list(episode_keys)


def _real_step_counts(times: np.ndarray) -> np.ndarray:
    """Number of time steps of every sample or whole episode [sample, time] before its padded tail"""
    times_jnp = jnp.asarray(times)
    steps_advance_times = jax.vmap(steps_advance_time)
    advances_jnp = steps_advance_times(times_jnp)
    advances = np.asarray(advances_jnp)
    # Once a step does not advance time every later step is padding too
    advances_unbroken = np.logical_and.accumulate(advances, axis=1)
    return 1 + advances_unbroken.sum(axis=1)


def _matched_start_positions(
    sample_keys: list[tuple],
    sample_times: np.ndarray,
    sample_step_counts: np.ndarray,
    episode_keys: list[tuple],
    episode_times: np.ndarray,
    episode_step_counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Row of the whole episode of every sample, and the position of the first time step of the sample in it, both -1 without a match.

    A sample is matched to the whole episode with its key, and its first time to the nearest time of that episode before the padded tail,
    within half of the shortest time step of the episode.
    Every later time step of a matched sample before its padded tail must then be the time step of the episode at the same distance
    from the match, which raises when the whole episode and the samples were not cut from the same time steps.
    """
    episode_rows_by_key = {episode_key: episode_row for episode_row, episode_key in enumerate(episode_keys)}
    if len(episode_rows_by_key) != len(episode_keys):
        raise ValueError("Two whole episodes of one loader share an episode key, name more episode_key_vars.")
    sample_row_list = [episode_rows_by_key.get(sample_key, -1) for sample_key in sample_keys]
    sample_rows = np.array(sample_row_list, dtype=np.int64)
    sample_positions = np.full(sample_rows.shape, -1, dtype=np.int64)
    step_offsets = np.arange(sample_times.shape[1])

    # The samples of one episode are a slice of the samples sorted by episode row
    sample_order = np.argsort(sample_rows, kind="stable")
    rows_sorted = sample_rows[sample_order]
    rows_matched, slice_starts, slice_sizes = np.unique(rows_sorted, return_index=True, return_counts=True)
    row_list = rows_matched.tolist()
    slice_start_list = slice_starts.tolist()
    slice_size_list = slice_sizes.tolist()
    for episode_row, slice_start, slice_size in zip(row_list, slice_start_list, slice_size_list, strict=True):
        if episode_row < 0:
            continue
        episode_samples = sample_order[slice_start : slice_start + slice_size]
        times_real = episode_times[episode_row, : episode_step_counts[episode_row]]
        start_times = sample_times[episode_samples, 0]
        positions_after = np.searchsorted(times_real, start_times)
        positions_after = np.minimum(positions_after, times_real.size - 1)
        positions_before = np.maximum(positions_after - 1, 0)
        start_differences_after = times_real[positions_after] - start_times
        start_differences_before = times_real[positions_before] - start_times
        distances_after = np.abs(start_differences_after)
        distances_before = np.abs(start_differences_before)
        positions_nearest = np.where(distances_before < distances_after, positions_before, positions_after)
        distances_nearest = np.minimum(distances_before, distances_after)
        # An episode of a single step only matches a sample that starts at its time
        time_steps = np.diff(times_real)
        tolerance = 0.5 * time_steps.min() if time_steps.size > 0 else 0.0
        mask_time_matched = distances_nearest <= tolerance
        samples_matched = episode_samples[mask_time_matched]
        positions_matched = positions_nearest[mask_time_matched]
        sample_positions[samples_matched] = positions_matched

        step_positions = positions_matched[:, None] + step_offsets[None, :]
        mask_step_real = step_offsets[None, :] < sample_step_counts[samples_matched][:, None]
        mask_step_in_episode = step_positions < times_real.size
        step_positions_held = np.minimum(step_positions, times_real.size - 1)
        step_differences = times_real[step_positions_held] - sample_times[samples_matched]
        mask_step_matched = mask_step_in_episode & (np.abs(step_differences) <= tolerance)
        mask_sample_off = (mask_step_real & ~mask_step_matched).any(axis=1)
        if mask_sample_off.any():
            raise ValueError(
                f"{int(mask_sample_off.sum())} training samples of the episode {episode_keys[episode_row]} hold time steps "
                "its whole episode does not hold at the same distance from their first step. "
                "The whole episodes must hold the time steps the training samples were cut from."
            )
    sample_rows_matched = np.where(sample_positions >= 0, sample_rows, -1)
    return sample_rows_matched, sample_positions


class RestartedDataset(XarrayPreppedDataset):
    """Samples of a time-dependent dataset whose initial state holds other values of some variables than the dataset.

    restarted_values maps a variable of the initial state, a state variable or a history variable,
    to its values with the sample dim first and the other dims in the order the dataset holds them.
    The inputs and the targets are those of the dataset.
    """

    def __init__(self, dataset: XarrayPreppedDataset, restarted_values: Mapping[str, np.ndarray]):
        super().__init__(dataset.ds, dataset.training_metadata, n_padded=dataset.n_padded)
        self.restarted_values = dict(restarted_values)

    def select_samples(self, idx, n_padded: int = 0) -> "RestartedDataset":
        dataset_selected = super().select_samples(idx, n_padded=n_padded)
        values_selected = {name: values[idx] for name, values in self.restarted_values.items()}
        return RestartedDataset(dataset_selected, values_selected)

    def get_inputs_and_targets(self):
        env_input, targets = super().get_inputs_and_targets()
        initial_state = env_input.initial_state
        if isinstance(initial_state, xr.Dataset):
            sample_dim = self.training_metadata.sample_dim
            restarted_vars = {}
            for name, values in self.restarted_values.items():
                da_measured = initial_state[name]
                da_sample_first = da_measured.transpose(sample_dim, ...)
                values_typed = values.astype(da_measured.dtype)
                da_restarted = da_sample_first.copy(data=values_typed)
                restarted_vars[name] = da_restarted.transpose(*da_measured.dims)
            restarted_state = initial_state.assign(restarted_vars)
        else:
            # The arrays of a converted initial state keep the sample dim first
            restarted_state = dict(initial_state)
            for name, values in self.restarted_values.items():
                restarted_state[name] = jnp.asarray(values, dtype=initial_state[name].dtype)
        restarted_input = ModuleEvalEnvInput(initial_state=restarted_state, inputs=env_input.inputs, time=env_input.time)
        return restarted_input, targets


class SampleStarts:
    """Rewrites state variables of the initial state of the training samples of a time-dependent dataset, anew in every pass.

    A DataLoader given one calls start_epoch from its set_epoch, and restarted_batch on every batch it draws.
    dataset is the dataset of that loader, and state_vars are the rewritten variables of its initial state.
    A subclass prepares a pass in _prepare_pass and gives the values of a batch in _restarted_values.
    """

    def __init__(self, dataset: XarrayPreppedDataset, state_vars: Sequence[str], seed: int):
        metadata = dataset.training_metadata
        if not metadata.is_time_dependent:
            raise ValueError("Only the samples of a time-dependent dataset have an initial state.")
        state_var_set = set(state_vars)
        state_vars_unknown = sorted(state_var_set.difference(metadata.time_dep_metadata.state_init_vars))
        if state_vars_unknown:
            raise ValueError(f"The rewritten variables must be among the state_init_vars of the dataset. Got {state_vars_unknown}.")
        self.dataset = dataset
        self.state_vars = list(state_vars)
        self.seed = seed
        self._sample_dim = metadata.sample_dim
        self._time_dim = metadata.time_dep_metadata.time_dim
        dataset_history_vars = metadata.time_dep_metadata.history_vars
        # History variable of every state variable the samples carry the past of
        self._history_vars = {
            state_var: f"{state_var}{HISTORY_VAR_SUFFIX}"
            for state_var in self.state_vars
            if f"{state_var}{HISTORY_VAR_SUFFIX}" in dataset_history_vars
        }
        # The pass start_epoch prepared
        self._epoch_started: int | None = None

    def start_epoch(self, epoch: int, model: TrainableModel | None) -> None:
        """Prepare pass epoch (from 0), with the live model at its start"""
        rng = np.random.default_rng((self.seed, epoch))
        self._prepare_pass(epoch, model, rng)
        self._epoch_started = epoch

    def restarted_batch(self, batch: XarrayPreppedDataset, sample_positions: np.ndarray, epoch: int) -> RestartedDataset:
        """batch of pass epoch with its initial state rewritten, sample_positions the positions of its samples in the dataset"""
        if self._epoch_started != epoch:
            raise RuntimeError(
                f"Pass {epoch} was not prepared by start_epoch, the last prepared is {self._epoch_started}. Call set_epoch on the loader before every pass."
            )
        restarted_values = self._restarted_values(batch, sample_positions)
        return RestartedDataset(batch, restarted_values)

    def _prepare_pass(self, epoch: int, model: TrainableModel | None, rng: np.random.Generator) -> None:
        raise NotImplementedError

    def _restarted_values(self, batch: XarrayPreppedDataset, sample_positions: np.ndarray) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def _measured_starts(self, batch: XarrayPreppedDataset) -> dict[str, np.ndarray]:
        """Measured value of every state variable at the first time step of the samples of batch [sample, ...]"""
        measured_starts = {}
        for state_var in self.state_vars:
            da_start = batch.ds[state_var].isel({self._time_dim: 0})
            measured_starts[state_var] = _sample_first_values(da_start, self._sample_dim)
        return measured_starts

    def _measured_histories(self, batch: XarrayPreppedDataset) -> dict[str, np.ndarray]:
        """Measured history of every state variable the samples of batch carry the past of [sample, history, ...]"""
        measured_histories = {}
        for state_var, history_var in self._history_vars.items():
            measured_histories[state_var] = _sample_first_values(batch.ds[history_var], self._sample_dim)
        return measured_histories


class StartNoise(SampleStarts):
    """Start every training sample from its measured state variables times lognormal factors.

    One factor per sample, state variable, and pass multiplies the state variable and every row of its history.
    noise_width is the standard deviation of the log of a factor.
    No model is read, so a pass needs no rollout.
    """

    def __init__(self, dataset: XarrayPreppedDataset, state_vars: Sequence[str], noise_width: float, seed: int):
        super().__init__(dataset, state_vars, seed)
        if not noise_width > 0:
            raise ValueError(f"noise_width must be above 0. Got {noise_width}.")
        self.noise_width = noise_width
        # Standard normal draw of every sample and state variable of the prepared pass [sample, state variable]
        self._pass_noise_draws: np.ndarray | None = None

    def _prepare_pass(self, epoch: int, model: TrainableModel | None, rng: np.random.Generator) -> None:
        self._pass_noise_draws = rng.standard_normal((len(self.dataset), len(self.state_vars)))

    def _restarted_values(self, batch: XarrayPreppedDataset, sample_positions: np.ndarray) -> dict[str, np.ndarray]:
        noise_draws = self._pass_noise_draws[sample_positions]
        noise_factors = np.exp(self.noise_width * noise_draws)
        measured_starts = self._measured_starts(batch)
        measured_histories = self._measured_histories(batch)
        restarted_values = {}
        for var_idx, state_var in enumerate(self.state_vars):
            var_factors = noise_factors[:, var_idx]
            measured_start = measured_starts[state_var]
            start_factors = _per_sample(var_factors, measured_start)
            restarted_values[state_var] = measured_start * start_factors
            if state_var in measured_histories:
                measured_history = measured_histories[state_var]
                history_factors = _per_sample(var_factors, measured_history)
                restarted_values[self._history_vars[state_var]] = measured_history * history_factors
        return restarted_values


class GeneralizedTeacherForcing(SampleStarts):
    """Start every training sample from a mix of its measured state and the state the live model predicts for its first time step.

    At the start of every pass the model is rolled out over every whole training episode, from the first step of the episode.
    A sample then starts from share x measured + (1 - share) x predicted, with the share of the measurement drawn per sample and pass:
    1 with probability alpha_coin, so the sample starts from the measurement alone, and alpha_blend otherwise.
    alpha_coin 0 blends every start, alpha_blend 0 starts every sample from the measurement or from the prediction, whole.
    Over the first ramp_epochs passes the predicted part of every start is scaled by epoch / ramp_epochs,
    so the first pass starts from the measurements and runs no rollout.

    whole_episode_dls are loaders whose samples are the whole training episodes, unshuffled, with the time steps of the training samples.
    state_prediction_vars maps every rewritten state variable to the variable of the rollout output that predicts it.
    A prediction that names the dims of its state variable after the sample and time dims is put in their order,
    one that does not must hold them in that order.
    episode_key_vars are variables of both datasets that together name the episode of a sample.
    A sample keeps its measured start where no whole episode holds its first time step, or the prediction of a state variable is not finite there.
    A row of a history is mixed where the prediction of every state variable with a history is finite at its time step
    and HISTORY_VALID_VAR marks it as a step of the episode, in a sample that starts from a prediction.
    Row k before the first step of a sample is read k steps before it in the whole episode,
    so the whole episodes must hold the time steps the training samples were cut from.
    A matched sample with a time step its whole episode does not hold raises, and so does a dataset without one matched sample.
    """

    def __init__(
        self,
        dataset: XarrayPreppedDataset,
        whole_episode_dls: Sequence[DataLoader],
        state_prediction_vars: Mapping[str, str],
        episode_key_vars: Sequence[str],
        alpha_blend: float,
        alpha_coin: float,
        ramp_epochs: int,
        seed: int,
    ):
        super().__init__(dataset, list(state_prediction_vars), seed)
        if not 0 <= alpha_blend <= MEASURED_SHARE:
            raise ValueError(f"alpha_blend must be from 0 to {MEASURED_SHARE}. Got {alpha_blend}.")
        if not 0 <= alpha_coin <= 1:
            raise ValueError(f"alpha_coin must be from 0 to 1. Got {alpha_coin}.")
        if ramp_epochs < 1:
            raise ValueError(f"ramp_epochs must be at least 1. Got {ramp_epochs}.")
        if not whole_episode_dls:
            raise ValueError("Generalized teacher forcing needs loaders of the whole training episodes.")
        self.whole_episode_dls = list(whole_episode_dls)
        self.state_prediction_vars = dict(state_prediction_vars)
        self.alpha_blend = alpha_blend
        self.alpha_coin = alpha_coin
        self.ramp_epochs = ramp_epochs

        n_samples = len(dataset)
        sample_keys = _episode_keys(dataset.ds, episode_key_vars, dataset.training_metadata)
        sample_times = _sample_times(dataset.ds, dataset.training_metadata)
        sample_step_counts = _real_step_counts(sample_times)
        # Whole-episode loader of every sample, the row of its episode there, and the position of its first step in it, -1 without one
        self._sample_loader_idxs = np.full(n_samples, -1, dtype=np.int64)
        self._sample_episode_rows = np.full(n_samples, -1, dtype=np.int64)
        self._sample_start_positions = np.full(n_samples, -1, dtype=np.int64)
        # Time steps of every whole episode of every loader before its padded tail
        self._episode_step_counts: list[np.ndarray] = []
        for loader_idx, whole_episode_dl in enumerate(self.whole_episode_dls):
            episode_keys = _episode_keys(whole_episode_dl.ds, episode_key_vars, whole_episode_dl.metadata)
            episode_times = _sample_times(whole_episode_dl.ds, whole_episode_dl.metadata)
            episode_step_counts = _real_step_counts(episode_times)
            self._episode_step_counts.append(episode_step_counts)
            episode_rows, start_positions = _matched_start_positions(
                sample_keys, sample_times, sample_step_counts, episode_keys, episode_times, episode_step_counts
            )
            mask_matched = (start_positions >= 0) & (self._sample_loader_idxs < 0)
            self._sample_loader_idxs[mask_matched] = loader_idx
            self._sample_episode_rows[mask_matched] = episode_rows[mask_matched]
            self._sample_start_positions[mask_matched] = start_positions[mask_matched]
        n_matched = int((self._sample_loader_idxs >= 0).sum())
        if n_matched == 0:
            raise ValueError(
                f"No training sample was matched to a whole episode by {list(episode_key_vars)} and its first time, every start would stay measured."
            )
        logger.info(f"Generalized teacher forcing matched {n_matched} of {n_samples} training samples to a whole episode.")

        # Of the prepared pass: the scale of the predicted part of a start, the uniform draw of every sample,
        # and per whole-episode loader the predicted state variables [episode, time, ...], None for a pass that reads no prediction
        self._pass_ramp = 0.0
        self._pass_coin_draws: np.ndarray | None = None
        self._pass_predictions: list[dict[str, np.ndarray]] | None = None

    def _prepare_pass(self, epoch: int, model: TrainableModel | None, rng: np.random.Generator) -> None:
        self._pass_ramp = min(epoch / self.ramp_epochs, 1.0)
        self._pass_coin_draws = rng.random(len(self.dataset))
        self._pass_predictions = None
        # A pass of measured starts reads no prediction
        if self._pass_ramp == 0 or self.alpha_blend == MEASURED_SHARE:
            return
        if model is None:
            raise ValueError("Generalized teacher forcing needs the live model at the start of every pass.")
        self._pass_predictions = [self._episode_predictions(model, loader_idx) for loader_idx in range(len(self.whole_episode_dls))]

    def _episode_predictions(self, model: TrainableModel, loader_idx: int) -> dict[str, np.ndarray]:
        """State variables the model predicts over the whole episodes of one loader [episode, time, ...], NaN over the padded tails"""
        whole_episode_dl = self.whole_episode_dls[loader_idx]
        metadata = whole_episode_dl.metadata
        time_dim = metadata.time_dep_metadata.time_dim
        eval_data = eval_model_on_data(model, whole_episode_dl)
        output_ds = eval_data.output_ds
        episode_step_counts = self._episode_step_counts[loader_idx]
        time_positions = np.arange(output_ds.sizes[time_dim])
        mask_padded = time_positions[None, :] >= episode_step_counts[:, None]
        predictions = {}
        for state_var, prediction_var in self.state_prediction_vars.items():
            state_dims = self.dataset.ds[state_var].dims
            state_other_dims = [dim for dim in state_dims if dim not in (self._sample_dim, self._time_dim)]
            da_predicted = output_ds[prediction_var]
            # An output array without dim names holds its other dims in the order the module returned them
            other_dims_named = set(state_other_dims).issubset(da_predicted.dims)
            other_dims_ordered = state_other_dims if other_dims_named else [...]
            da_predicted = da_predicted.transpose(metadata.sample_dim, time_dim, *other_dims_ordered)
            predicted = np.array(da_predicted.data, dtype=np.float64)
            predicted[mask_padded] = np.nan
            predictions[state_var] = predicted
        return predictions

    def _restarted_values(self, batch: XarrayPreppedDataset, sample_positions: np.ndarray) -> dict[str, np.ndarray]:
        if self._pass_predictions is None:
            return {}
        measured_starts = self._measured_starts(batch)
        measured_histories = self._measured_histories(batch)
        predicted_starts, predicted_histories = self._predicted_values(sample_positions, measured_starts, measured_histories)

        coin_draws = self._pass_coin_draws[sample_positions]
        mask_coin_measured = coin_draws < self.alpha_coin
        final_shares = np.where(mask_coin_measured, MEASURED_SHARE, self.alpha_blend)
        measured_shares = MEASURED_SHARE - self._pass_ramp * (MEASURED_SHARE - final_shares)

        # A sample starts from a prediction only where every state variable has one
        mask_start_predicted = np.ones(sample_positions.shape, dtype=bool)
        for predicted_start in predicted_starts.values():
            mask_start_predicted &= _finite_over_trailing_axes(predicted_start, n_leading_axes=1)

        restarted_values = {}
        for state_var, measured_start in measured_starts.items():
            start_shares = _per_sample(measured_shares, measured_start)
            mixed_start = start_shares * measured_start + (MEASURED_SHARE - start_shares) * predicted_starts[state_var]
            mask_start = _per_sample(mask_start_predicted, measured_start)
            restarted_values[state_var] = np.where(mask_start, mixed_start, measured_start)
        if not measured_histories:
            return restarted_values

        history_valid_values = _sample_first_values(batch.ds[HISTORY_VALID_VAR], self._sample_dim)
        history_valid = history_valid_values.astype(bool)
        # A sample without a predicted start keeps its whole measured history, so its past and its start are one rollout
        mask_row_predicted = history_valid & mask_start_predicted[:, None]
        for predicted_history in predicted_histories.values():
            mask_row_predicted &= _finite_over_trailing_axes(predicted_history, n_leading_axes=2)
        for state_var, measured_history in measured_histories.items():
            history_shares = _per_sample(measured_shares, measured_history)
            mixed_history = history_shares * measured_history + (MEASURED_SHARE - history_shares) * predicted_histories[state_var]
            mask_rows = _per_sample(mask_row_predicted, measured_history)
            restarted_values[self._history_vars[state_var]] = np.where(mask_rows, mixed_history, measured_history)
        return restarted_values

    def _predicted_values(
        self, sample_positions: np.ndarray, measured_starts: dict[str, np.ndarray], measured_histories: dict[str, np.ndarray]
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Predicted state variables at the first step of the samples [sample, ...] and over their histories [sample, history, ...].

        The shapes are those of the measured values, NaN where the pass holds no prediction.
        """
        loader_idxs = self._sample_loader_idxs[sample_positions]
        episode_rows = self._sample_episode_rows[sample_positions]
        start_positions = self._sample_start_positions[sample_positions]
        predicted_starts = {state_var: np.full(measured_start.shape, np.nan) for state_var, measured_start in measured_starts.items()}
        predicted_histories = {
            state_var: np.full(measured_history.shape, np.nan) for state_var, measured_history in measured_histories.items()
        }
        for loader_idx, predictions in enumerate(self._pass_predictions):
            mask_loader = loader_idxs == loader_idx
            if not mask_loader.any():
                continue
            loader_rows = episode_rows[mask_loader]
            loader_positions = start_positions[mask_loader]
            for state_var, predicted in predictions.items():
                if predicted.shape[2:] != measured_starts[state_var].shape[1:]:
                    raise ValueError(
                        f"The prediction of {state_var} has the dims {predicted.shape[2:]} after sample and time, "
                        f"the state variable {measured_starts[state_var].shape[1:]}."
                    )
                predicted_starts[state_var][mask_loader] = predicted[loader_rows, loader_positions]
                if state_var not in measured_histories:
                    continue
                n_history = measured_histories[state_var].shape[1]
                # Most recent row last, the step before the first step of the sample
                history_offsets = np.arange(-n_history, 0)
                history_positions = loader_positions[:, None] + history_offsets[None, :]
                mask_in_episode = history_positions >= 0
                history_positions_held = np.where(mask_in_episode, history_positions, 0)
                history_values = predicted[loader_rows[:, None], history_positions_held]
                mask_rows = _per_sample(mask_in_episode, history_values)
                predicted_histories[state_var][mask_loader] = np.where(mask_rows, history_values, np.nan)
        return predicted_starts, predicted_histories
