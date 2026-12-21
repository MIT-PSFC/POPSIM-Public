"""Initial states of training samples under StartNoise and GeneralizedTeacherForcing, on hand-made episodes.

Two episodes, each state x a ramp, so a value names its episode and its time step.
The samples are 20 steps long at a stride of 10, and every sample carries x over the 30 steps before it.
A stand-in prediction is the measured x plus PREDICTION_OFFSET, so a mixed start shows the share of each.
"""

import types

import numpy as np
import pytest
import xarray as xr

import popsim.ml.sample_starts as sample_starts_module
from popsim.ml.dataloading import DEFAULT_SAMPLE_DIM, HISTORY_VALID_VAR, DataLoader, XarrayPreppedDataset, make_time_dep_dataloader
from popsim.ml.sample_starts import (
    GeneralizedTeacherForcing,
    RestartedDataset,
    StartNoise,
    _matched_start_positions,
    _real_step_counts,
)
from popsim.modules.module_examples import InputIntegrator
from popsim.simulate import StepperType
from popsim.tests.input_alignment import InputIntegratorEnv

EPISODE_LENGTHS = (50, 35)
# First time [s] of each episode, the second starts before 0
EPISODE_START_TIMES = (0.1, -0.02)
TIME_STEP_S = 1e-3
# Rise of x from one step to the next
X_STEP = 1e-3
SEGMENT_LENGTH = 20
SEGMENT_STRIDE = 10
HISTORY_LENGTH = 30
BATCH_SIZE = 4
SEED = 3
PREDICTION_OFFSET = 10.0
# The stand-in rollout reads no model
STAND_IN_MODEL = "stand-in model"
RHO = np.array([0.0, 0.5, 1.0])
# Two whole episodes of 4 and 3 steps for the matching tests, the second padded by a repeat of its last time
MATCHING_EPISODE_TIMES = np.array([[0.0, 1.0, 2.0, 3.0], [10.0, 11.0, 12.0, 12.0]])
MATCHING_EPISODE_STEP_COUNTS = np.array([4, 3])
MATCHING_EPISODE_KEYS = [(0, 7), (1, 7)]


def _episodes(input_value: float = 0.0, device: float = 0.0) -> xr.Dataset:
    """Two episodes, numbered 100 and 101.

    x is a ramp of 1 per episode row and X_STEP per step, the profile p the same ramp times 1 + rho,
    the input u is input_value at every step, and device names the device of both episodes.
    """
    n_episodes, n_times = len(EPISODE_LENGTHS), max(EPISODE_LENGTHS)
    time = np.full((n_episodes, n_times), np.nan)
    x = np.full((n_episodes, n_times), np.nan)
    u = np.full((n_episodes, n_times), np.nan)
    device_values = np.full((n_episodes, n_times), np.nan)
    for episode_row, (length, start_time) in enumerate(zip(EPISODE_LENGTHS, EPISODE_START_TIMES, strict=True)):
        step_idxs = np.arange(length)
        time[episode_row, :length] = start_time + TIME_STEP_S * step_idxs
        x[episode_row, :length] = 1.0 + episode_row + X_STEP * step_idxs
        u[episode_row, :length] = input_value
        device_values[episode_row, :length] = device
    p = x[:, :, None] * (1.0 + RHO[None, None, :])
    return xr.Dataset(
        {
            "x": (("episode", "time_idx"), x),
            "p": (("episode", "time_idx", "rho"), p),
            "u": (("episode", "time_idx"), u),
            "device": (("episode", "time_idx"), device_values),
        },
        coords={"episode": 100 + np.arange(n_episodes), "time": (("episode", "time_idx"), time), "rho": RHO},
    )


def _dataloader(ds: xr.Dataset, state_vars: list[str], whole_episodes: bool, convert_xr_to_jnp: bool = False) -> DataLoader:
    """Loader of the training samples of ds, or of its whole episodes"""
    return make_time_dep_dataloader(
        ds,
        time_coord="time",
        episode_coord="episode",
        state_init_vars=state_vars,
        input_vars=["u", "device"],
        target_vars=state_vars,
        convert_xr_to_jnp=convert_xr_to_jnp,
        segment_length=None if whole_episodes else SEGMENT_LENGTH,
        segment_overlap=0 if whole_episodes else SEGMENT_LENGTH - SEGMENT_STRIDE,
        batch_size=None if whole_episodes else BATCH_SIZE,
        shuffle=not whole_episodes,
        history_vars=state_vars,
        history_length=HISTORY_LENGTH,
    )


def _offset_rollout(prediction_offsets: dict[str, dict[int, float]]):
    """Stand-in of eval_model_on_data: every state variable named in prediction_offsets as measured, plus the offset of its episode.

    The output variable of state variable v is v_pred. An episode whose number a state variable does not list gets no prediction of it.
    """

    def eval_model_on_data(model, whole_episode_dl):
        ds_episodes = whole_episode_dl.ds
        episode_numbers = ds_episodes["episode"].values.tolist()
        output_vars = {}
        for state_var, episode_offsets in prediction_offsets.items():
            offset_list = [episode_offsets.get(episode_number, np.nan) for episode_number in episode_numbers]
            offsets = np.array(offset_list)
            da_offsets = xr.DataArray(offsets, dims=DEFAULT_SAMPLE_DIM)
            output_vars[f"{state_var}_pred"] = ds_episodes[state_var] + da_offsets
        output_ds = xr.Dataset(output_vars)
        return types.SimpleNamespace(output_ds=output_ds)

    return eval_model_on_data


def _teacher_forced_loader(monkeypatch, prediction_offsets: dict[str, dict[int, float]], **settings) -> DataLoader:
    """Training loader of the two episodes under teacher forcing of the state variables in prediction_offsets, with the stand-in rollout"""
    stand_in_rollout = _offset_rollout(prediction_offsets)
    monkeypatch.setattr(sample_starts_module, "eval_model_on_data", stand_in_rollout)
    ds = _episodes()
    state_vars = list(prediction_offsets)
    train_dl = _dataloader(ds, state_vars, whole_episodes=False)
    whole_episode_dl = _dataloader(ds, state_vars, whole_episodes=True)
    forcing_settings = {"alpha_blend": 0.5, "alpha_coin": 0.0, "ramp_epochs": 4, **settings}
    teacher_forcing = GeneralizedTeacherForcing(
        train_dl.dataset,
        [whole_episode_dl],
        state_prediction_vars={state_var: f"{state_var}_pred" for state_var in state_vars},
        episode_key_vars=["episode"],
        seed=SEED,
        **forcing_settings,
    )
    return DataLoader(train_dl.dataset, batch_size=BATCH_SIZE, shuffle=True, sample_starts=teacher_forcing)


def _sample_first(variables, name: str) -> np.ndarray:
    """Variable name of an initial state, of the targets, or of a dataset with the sample dim first, whether xarray or converted to arrays"""
    variable = variables[name]
    if isinstance(variable, xr.DataArray):
        variable_sample_first = variable.transpose(DEFAULT_SAMPLE_DIM, ...)
        return variable_sample_first.values
    return np.asarray(variable)


def _pass_arrays(dl: DataLoader, epoch: int, state_var: str = "x", model=STAND_IN_MODEL) -> dict[str, np.ndarray]:
    """Of every sample of pass epoch, in the order drawn: episode, measured and restarted start and history, validity, and target"""
    dl.set_epoch(epoch, model)
    names = ("episode", "measured", "start", "measured_history", "history", "valid", "target", "measured_target")
    columns: dict[str, list] = {name: [] for name in names}
    history_var = f"{state_var}_history"
    for batch in dl:
        env_input, targets = batch.get_inputs_and_targets()
        initial_state = env_input.initial_state
        time_dim = batch.training_metadata.time_dep_metadata.time_dim
        ds_first_step = batch.ds.isel({time_dim: 0})
        history_valid = _sample_first(initial_state, HISTORY_VALID_VAR)
        columns["episode"].append(batch.ds["episode"].values)
        columns["measured"].append(_sample_first(ds_first_step, state_var))
        columns["start"].append(_sample_first(initial_state, state_var))
        columns["measured_history"].append(_sample_first(batch.ds, history_var))
        columns["history"].append(_sample_first(initial_state, history_var))
        columns["valid"].append(history_valid.astype(bool))
        columns["target"].append(_sample_first(targets, state_var))
        columns["measured_target"].append(_sample_first(batch.ds, state_var))
    return {name: np.concatenate(values) for name, values in columns.items()}


class TestStartNoise:
    def test_one_lognormal_factor_per_sample_on_start_and_history(self):
        noise_width = 0.1
        train_dl = _dataloader(_episodes(), ["x"], whole_episodes=False)
        noise = StartNoise(train_dl.dataset, ["x"], noise_width=noise_width, seed=SEED)
        dl = DataLoader(train_dl.dataset, batch_size=BATCH_SIZE, shuffle=True, sample_starts=noise)

        arrays = _pass_arrays(dl, epoch=2)
        factors = arrays["start"] / arrays["measured"]
        history_factors = arrays["history"] / arrays["measured_history"]
        # One factor per sample, on its start and on every row of its history
        sample_factors = np.broadcast_to(factors[:, None], history_factors.shape)
        np.testing.assert_allclose(history_factors, sample_factors, rtol=1e-12)
        factors_rounded = np.round(factors, 9)
        assert np.unique(factors_rounded).size == factors.size
        # The targets stay the measurements
        np.testing.assert_array_equal(arrays["target"], arrays["measured_target"])

        # The same pass again draws the same factors
        arrays_again = _pass_arrays(dl, epoch=2)
        np.testing.assert_array_equal(arrays_again["start"], arrays["start"])

        # Other passes draw other factors, whose logs have the width as their standard deviation
        log_factor_list = []
        for epoch in range(3, 53):
            arrays_epoch = _pass_arrays(dl, epoch)
            epoch_factors = arrays_epoch["start"] / arrays_epoch["measured"]
            epoch_log_factors = np.log(epoch_factors)
            log_factor_list.append(epoch_log_factors)
        log_factors = np.concatenate(log_factor_list)
        # About 450 draws, so the standard error of their standard deviation is 3 percent of it
        assert log_factors.std() == pytest.approx(noise_width, rel=0.15)
        assert abs(log_factors.mean()) < 0.02

    def test_factor_reaches_converted_initial_state(self):
        train_dl = _dataloader(_episodes(), ["x"], whole_episodes=False, convert_xr_to_jnp=True)
        noise = StartNoise(train_dl.dataset, ["x"], noise_width=0.1, seed=SEED)
        dl = DataLoader(train_dl.dataset, batch_size=BATCH_SIZE, shuffle=False, sample_starts=noise)
        dl.set_epoch(0)
        batch = next(iter(dl))
        env_input, _ = batch.get_inputs_and_targets()
        time_dim = batch.training_metadata.time_dep_metadata.time_dim
        measured = batch.ds["x"].isel({time_dim: 0}).values
        measured_history = batch.ds["x_history"].values
        factors = _sample_first(env_input.initial_state, "x") / measured
        history_factors = _sample_first(env_input.initial_state, "x_history") / measured_history
        assert not np.allclose(factors, 1.0)
        sample_factors = np.broadcast_to(factors[:, None], history_factors.shape)
        np.testing.assert_allclose(history_factors, sample_factors, rtol=1e-6)

    def test_pass_not_prepared_raises(self):
        train_dl = _dataloader(_episodes(), ["x"], whole_episodes=False)
        noise = StartNoise(train_dl.dataset, ["x"], noise_width=0.1, seed=SEED)
        dl = DataLoader(train_dl.dataset, batch_size=BATCH_SIZE, shuffle=True, sample_starts=noise)
        dl.set_epoch(0)
        list(dl)
        # The loader advanced to pass 1 itself, which set_epoch did not prepare
        with pytest.raises(RuntimeError, match="was not prepared"):
            list(dl)


class TestEpisodeMatching:
    def test_padded_tail_of_whole_episode_holds_no_step(self):
        whole_episode_dl = _dataloader(_episodes(), ["x"], whole_episodes=True)
        episode_times = _sample_first(whole_episode_dl.ds, "time")
        assert episode_times.shape == (2, 50)
        step_counts = _real_step_counts(episode_times)
        assert step_counts.tolist() == [50, 35]

    def test_start_matched_by_key_and_nearest_time(self):
        sample_keys = [(1, 7), (0, 7), (0, 7), (1, 7), (2, 7), (1, 7)]
        # The third is 0.4 of a step off a time, the fourth past the last step, the fifth of no episode, the sixth more than half a step off
        sample_start_times = np.array([11.0, 2.0, 0.6, 13.0, 1.0, 12.51])
        # Samples of a single step, so only their first time is matched
        sample_times = sample_start_times[:, None]
        sample_step_counts = np.ones(sample_start_times.size, dtype=np.int64)
        episode_rows, start_positions = _matched_start_positions(
            sample_keys, sample_times, sample_step_counts, MATCHING_EPISODE_KEYS, MATCHING_EPISODE_TIMES, MATCHING_EPISODE_STEP_COUNTS
        )
        assert episode_rows.tolist() == [1, 0, 0, -1, -1, -1]
        assert start_positions.tolist() == [1, 2, 1, -1, -1, -1]

    def test_sample_with_step_its_whole_episode_lacks_raises(self):
        # Both start at a time of the first episode. The second then steps to 2.7, further than half a step from every time of the episode
        sample_keys = [(0, 7), (0, 7)]
        sample_times = np.array([[1.0, 2.0, 3.0], [1.0, 2.7, 3.0]])
        sample_step_counts = np.array([3, 3])
        with pytest.raises(ValueError, match="1 training samples of the episode"):
            _matched_start_positions(
                sample_keys, sample_times, sample_step_counts, MATCHING_EPISODE_KEYS, MATCHING_EPISODE_TIMES, MATCHING_EPISODE_STEP_COUNTS
            )

    def test_no_matched_sample_raises(self):
        ds = _episodes()
        train_dl = _dataloader(ds, ["x"], whole_episodes=False)
        ds_other_episodes = ds.assign_coords(episode=[200, 201])
        whole_episode_dl = _dataloader(ds_other_episodes, ["x"], whole_episodes=True)
        with pytest.raises(ValueError, match="No training sample was matched"):
            GeneralizedTeacherForcing(
                train_dl.dataset,
                [whole_episode_dl],
                state_prediction_vars={"x": "x_pred"},
                episode_key_vars=["episode"],
                alpha_blend=0.5,
                alpha_coin=0.0,
                ramp_epochs=4,
                seed=SEED,
            )


class TestGeneralizedTeacherForcing:
    def test_blend_follows_ramp_and_keeps_measurement_without_prediction(self, monkeypatch):
        # Only the first episode has a prediction
        dl = _teacher_forced_loader(monkeypatch, {"x": {100: PREDICTION_OFFSET}})
        for epoch, predicted_share in ((0, 0.0), (2, 0.25), (4, 0.5), (9, 0.5)):
            arrays = _pass_arrays(dl, epoch)
            mask_first = arrays["episode"] == 100
            assert mask_first.any() and (~mask_first).any()
            np.testing.assert_allclose(
                arrays["start"][mask_first], arrays["measured"][mask_first] + predicted_share * PREDICTION_OFFSET, rtol=1e-12
            )
            np.testing.assert_array_equal(arrays["start"][~mask_first], arrays["measured"][~mask_first])
            # A valid row of the history takes the mix of its sample, a row before the episode keeps the repeated first step
            mask_mixed_rows = arrays["valid"] & mask_first[:, None]
            mask_unmixed_rows = ~arrays["valid"] & mask_first[:, None]
            assert mask_mixed_rows.any() and mask_unmixed_rows.any()
            history_offsets = np.where(mask_mixed_rows, predicted_share * PREDICTION_OFFSET, 0.0)
            np.testing.assert_allclose(arrays["history"], arrays["measured_history"] + history_offsets, rtol=1e-12)
            np.testing.assert_array_equal(arrays["target"], arrays["measured_target"])

    def test_first_pass_runs_no_rollout(self, monkeypatch):
        dl = _teacher_forced_loader(monkeypatch, {"x": {100: PREDICTION_OFFSET}})
        stand_in_rollout = _offset_rollout({"x": {100: PREDICTION_OFFSET}})
        rollout_models = []

        def counted_rollout(model, whole_episode_dl):
            rollout_models.append(model)
            return stand_in_rollout(model, whole_episode_dl)

        monkeypatch.setattr(sample_starts_module, "eval_model_on_data", counted_rollout)
        dl.set_epoch(0, "model of pass 0")
        assert rollout_models == []
        dl.set_epoch(1, "model of pass 1")
        assert rollout_models == ["model of pass 1"]

    def test_coin_leaves_samples_on_measurement_and_blends_others(self, monkeypatch):
        offsets = {"x": {100: PREDICTION_OFFSET, 101: PREDICTION_OFFSET}}
        dl = _teacher_forced_loader(monkeypatch, offsets, alpha_blend=0.5, alpha_coin=0.25)
        measured_flags = []
        for epoch in range(4, 64):
            arrays = _pass_arrays(dl, epoch)
            predicted_shares = (arrays["start"] - arrays["measured"]) / PREDICTION_OFFSET
            mask_measured = np.isclose(predicted_shares, 0.0, atol=1e-9)
            mask_blended = np.isclose(predicted_shares, 0.5, atol=1e-9)
            assert np.all(mask_measured | mask_blended)
            # The history of a sample left on the measurement is measured too
            np.testing.assert_array_equal(arrays["history"][mask_measured], arrays["measured_history"][mask_measured])
            measured_flags.append(mask_measured)
        measured_flags_all = np.concatenate(measured_flags)
        # Over the 60 passes the standard error of the fraction is 0.02
        assert abs(measured_flags_all.mean() - 0.25) < 0.08

        # In the ramp the probability of a measured start is the same, and the predicted part of the blended starts is scaled
        arrays_ramp = _pass_arrays(dl, epoch=2)
        predicted_shares_ramp = (arrays_ramp["start"] - arrays_ramp["measured"]) / PREDICTION_OFFSET
        mask_measured_ramp = np.isclose(predicted_shares_ramp, 0.0, atol=1e-9)
        mask_blended_ramp = np.isclose(predicted_shares_ramp, 0.25, atol=1e-9)
        assert np.all(mask_measured_ramp | mask_blended_ramp)
        # The same pass again draws the same coins
        arrays_again = _pass_arrays(dl, epoch=2)
        np.testing.assert_array_equal(arrays_again["start"], arrays_ramp["start"])

    def test_coin_alone_starts_whole_from_measurement_or_prediction(self, monkeypatch):
        offsets = {"x": {100: PREDICTION_OFFSET, 101: PREDICTION_OFFSET}}
        dl = _teacher_forced_loader(monkeypatch, offsets, alpha_blend=0.0, alpha_coin=0.5)
        predicted_share_list = []
        for epoch in range(4, 12):
            arrays = _pass_arrays(dl, epoch)
            predicted_share_list.append((arrays["start"] - arrays["measured"]) / PREDICTION_OFFSET)
        predicted_shares = np.concatenate(predicted_share_list)
        mask_measured = np.isclose(predicted_shares, 0.0, atol=1e-9)
        mask_predicted = np.isclose(predicted_shares, 1.0, atol=1e-9)
        assert np.all(mask_measured | mask_predicted)
        assert mask_measured.any() and mask_predicted.any()

    def test_profile_state_mixed_point_by_point(self, monkeypatch):
        offsets = {"p": {100: PREDICTION_OFFSET, 101: PREDICTION_OFFSET}}
        dl = _teacher_forced_loader(monkeypatch, offsets, alpha_blend=0.25)
        arrays = _pass_arrays(dl, epoch=4, state_var="p")
        assert arrays["start"].shape[1:] == RHO.shape
        assert arrays["history"].shape[1:] == (HISTORY_LENGTH, RHO.size)
        np.testing.assert_allclose(arrays["start"], arrays["measured"] + 0.75 * PREDICTION_OFFSET, rtol=1e-12)
        history_offsets = np.where(arrays["valid"][:, :, None], 0.75 * PREDICTION_OFFSET, 0.0)
        np.testing.assert_allclose(arrays["history"], arrays["measured_history"] + history_offsets, rtol=1e-12)

    def test_sample_without_prediction_of_one_state_variable_keeps_every_measurement(self, monkeypatch):
        # x is predicted in both episodes, the profile p in the first alone
        offsets = {"x": {100: PREDICTION_OFFSET, 101: PREDICTION_OFFSET}, "p": {100: PREDICTION_OFFSET}}
        dl = _teacher_forced_loader(monkeypatch, offsets, alpha_blend=0.5)
        for state_var in ("x", "p"):
            arrays = _pass_arrays(dl, epoch=4, state_var=state_var)
            mask_first = arrays["episode"] == 100
            assert mask_first.any() and (~mask_first).any()
            np.testing.assert_allclose(arrays["start"][mask_first], arrays["measured"][mask_first] + 0.5 * PREDICTION_OFFSET, rtol=1e-12)
            np.testing.assert_array_equal(arrays["start"][~mask_first], arrays["measured"][~mask_first])
            np.testing.assert_array_equal(arrays["history"][~mask_first], arrays["measured_history"][~mask_first])

    def test_selected_samples_keep_their_starts(self, monkeypatch):
        offsets = {"x": {100: PREDICTION_OFFSET, 101: PREDICTION_OFFSET}}
        dl = _teacher_forced_loader(monkeypatch, offsets)
        dl.set_epoch(4, STAND_IN_MODEL)
        batch = next(iter(dl))
        assert isinstance(batch, RestartedDataset)
        env_input, _ = batch.get_inputs_and_targets()
        batch_selected = batch.select_samples([2, 0])
        env_input_selected, _ = batch_selected.get_inputs_and_targets()
        start = _sample_first(env_input.initial_state, "x")
        start_selected = _sample_first(env_input_selected.initial_state, "x")
        time_dim = batch.training_metadata.time_dep_metadata.time_dim
        measured_selected = batch_selected.ds["x"].isel({time_dim: 0}).values
        np.testing.assert_array_equal(start_selected, start[[2, 0]])
        np.testing.assert_allclose(start_selected, measured_selected + 0.5 * PREDICTION_OFFSET, rtol=1e-12)
        history = _sample_first(env_input.initial_state, "x_history")
        history_selected = _sample_first(env_input_selected.initial_state, "x_history")
        np.testing.assert_array_equal(history_selected, history[[2, 0]])

    def test_episodes_of_one_number_told_apart_by_second_key(self, monkeypatch):
        """Two devices hold episodes of the same numbers, a sample reads the prediction of the episode of its device"""
        device_offsets = {0.0: 10.0, 1.0: 20.0}

        def device_rollout(model, whole_episode_dl):
            ds_episodes = whole_episode_dl.ds
            device = ds_episodes["device"].values[0, 0].item()
            output_ds = xr.Dataset({"x_pred": ds_episodes["x"] + device_offsets[device]})
            return types.SimpleNamespace(output_ds=output_ds)

        monkeypatch.setattr(sample_starts_module, "eval_model_on_data", device_rollout)
        device_datasets = [_episodes(device=device) for device in device_offsets]
        train_dls = [_dataloader(ds, ["x"], whole_episodes=False) for ds in device_datasets]
        whole_episode_dls = [_dataloader(ds, ["x"], whole_episodes=True) for ds in device_datasets]
        train_sample_parts = [train_dl.ds for train_dl in train_dls]
        train_samples = xr.concat(train_sample_parts, dim=DEFAULT_SAMPLE_DIM, coords="different", compat="equals")
        train_dataset = XarrayPreppedDataset(train_samples, train_dls[0].metadata)
        teacher_forcing = GeneralizedTeacherForcing(
            train_dataset,
            whole_episode_dls,
            state_prediction_vars={"x": "x_pred"},
            episode_key_vars=["device", "episode"],
            alpha_blend=0.0,
            alpha_coin=0.0,
            ramp_epochs=1,
            seed=SEED,
        )
        dl = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, sample_starts=teacher_forcing)
        dl.set_epoch(1, STAND_IN_MODEL)
        for batch in dl:
            env_input, _ = batch.get_inputs_and_targets()
            time_dim = batch.training_metadata.time_dep_metadata.time_dim
            ds_first_step = batch.ds.isel({time_dim: 0})
            device_list = ds_first_step["device"].values.tolist()
            offset_list = [device_offsets[device] for device in device_list]
            offsets = np.array(offset_list)
            np.testing.assert_allclose(env_input.initial_state["x"].values, ds_first_step["x"].values + offsets, rtol=1e-12)

    def test_start_equals_state_of_whole_episode_rollout(self):
        """Under a constant input the integrator ramps x from the first x of the episode at another rate than the measured ramp.

        Past the ramp of the teacher forcing every sample starts from that rollout at its first time step,
        and every valid row of its history holds the rollout at the time step of the row.
        """
        input_value = 2.0
        rollout_x_step = input_value * TIME_STEP_S
        ds = _episodes(input_value=input_value)
        # The integrator env reads arrays, so both loaders convert their samples
        train_dl = _dataloader(ds, ["x"], whole_episodes=False, convert_xr_to_jnp=True)
        whole_episode_dl = _dataloader(ds, ["x"], whole_episodes=True, convert_xr_to_jnp=True)
        teacher_forcing = GeneralizedTeacherForcing(
            train_dl.dataset,
            [whole_episode_dl],
            state_prediction_vars={"x": "state.x"},
            episode_key_vars=["episode"],
            alpha_blend=0.0,
            alpha_coin=0.0,
            ramp_epochs=1,
            seed=SEED,
        )
        dl = DataLoader(train_dl.dataset, batch_size=BATCH_SIZE, shuffle=True, sample_starts=teacher_forcing)
        env = InputIntegratorEnv(module=InputIntegrator(), stepper=StepperType.SIMPLE_EULER)

        arrays = _pass_arrays(dl, epoch=1, model=env)
        first_x = 1.0 + (arrays["episode"] - 100)
        # The measured ramp names the step of the episode a sample starts at
        start_steps = np.rint((arrays["measured"] - first_x) / X_STEP)
        assert np.unique(start_steps).size >= 4
        np.testing.assert_allclose(arrays["start"], first_x + rollout_x_step * start_steps, rtol=1e-9)
        row_offsets = np.arange(-HISTORY_LENGTH, 0)
        row_steps = start_steps[:, None] + row_offsets[None, :]
        rollout_history = first_x[:, None] + rollout_x_step * row_steps
        history_expected = np.where(arrays["valid"], rollout_history, arrays["measured_history"])
        np.testing.assert_allclose(arrays["history"], history_expected, rtol=1e-9)
