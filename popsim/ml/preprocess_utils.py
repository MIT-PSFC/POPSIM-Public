import typing

import numpy as np
import xarray as xr

DatasetOrDataArray = xr.Dataset | xr.DataArray


def maybe_groupby_and_map(
    ds: DatasetOrDataArray, dim: str, func: typing.Callable[[DatasetOrDataArray], DatasetOrDataArray]
) -> DatasetOrDataArray:
    """If the dataset(array) has the specified dimension, group by that dimension and apply the function to each group. Otherwise, apply the function to the entire dataset(array).

    Args:
        ds (DatasetOrDataArray): dataset(array) to be processed.
        dim (str): name of the dimension to group by.
        func (typing.Callable[[DatasetOrDataArray], DatasetOrDataArray]): function to be applied to each group.

    Returns:
        DatasetOrDataArray: dataset(array) with the function applied to each group.
    """

    if dim in ds.dims:
        return ds.groupby(dim).map(func)
    else:
        return func(ds)


def mask_to_largest_group_mask(mask: xr.DataArray, episode_dim: str, time_dim: str) -> xr.DataArray:
    """Given a boolean mask, generate a new mask that only includes the largest
    group of contiguous True/1 values for each shot. In the case of a tie, the first group is selected.

    Args:
        mask (xr.DataArray): boolean mask to be processed. Int arrays of 0 and 1 are also accepted.
        episode_dim (str): name of the episode dimension (e.g. "shot").
        time_dim (str): name of the time dimension (e.g. "time").

    Returns:
        xr.DataArray: mask with only the largest group of contiguous True/1 values for each shot.
    """

    def _mask_to_largest_group_mask(mask: xr.DataArray) -> xr.DataArray:
        # Check that the mask is int or bool. If it is bool, convert to int.
        if mask.dtype == "bool":
            mask = mask.astype(int)
        elif mask.dtype == "int":
            assert np.all(np.logical_or(mask == 0, mask == 1))
        else:
            raise ValueError(f"Expected mask to be of type int or bool, but got {mask.dtype}")

        # Remove extraneous dimensions.
        mask = mask.squeeze()

        # If the mask is all False, there are no groups to consider.
        if (mask == 0).all():
            return mask

        # At every point where the mask changes, increment a cumulative sum.
        # This results in a unique number for each contiguous group of Trues and Falses.
        cumulative_number_of_mask_flips = (mask != mask.shift({time_dim: 1})).cumsum()

        # Label all points where the mask is True with -1. Once that is done, what is left
        # are the group numbers for each contiguous group of True values.
        groups = cumulative_number_of_mask_flips.where(mask, other=-1)

        # Compute the sizes of the groups and find the largest group.
        group_sizes = groups.to_pandas().value_counts().drop(-1, errors="ignore")
        largest_group = group_sizes.idxmax()
        return groups == largest_group

    return maybe_groupby_and_map(mask, episode_dim, _mask_to_largest_group_mask)


def shift_time_to_not_nan(
    ds: xr.Dataset,
    episode_dim: str,
    time_coord: str,
    time_dim: str,
    how: str = "any",
    subset: typing.Iterable[typing.Hashable] | None = None,
) -> xr.Dataset:
    """For each episode in a dataset, shift the time dimension so that the first time slice is not NaN. Each episode is end-padded with NaNs. To specify that only a subset of the variables should be considered when determining the first non-NaN time slice, pass a list of variable names to the `subset` argument.

    Args:
        ds (xr.Dataset): dataset to be processed.
        episode_dim (str): name of the episode dimension (e.g. "shot").
        time_coord (str): name of the time variable (e.g. "time").
        time_dim (str): name of the time dimension (e.g. "time_slice").
        how (str, optional): Either "any" or "all". Forwarded to xr.Dataset.dropna . Defaults to "any".
        subset (typing.Optional[typing.Iterable[typing.Hashable]], optional): Forwarded to xr.Dataset.dropna . Defaults to None.

    Returns:
        xr.Dataset: dataset with the time dimension shifted so that the first time slice is not NaN.
    """

    def _shift_time_to_not_nan(group):
        # Drop NaNs across the 'time_slice' dimension.
        cleaned_group = group.dropna(time_dim, how=how, subset=subset)

        # If there are no time slices left, just return all NaNs without shifting time.
        if cleaned_group[time_dim].size == 0:
            return group * np.nan

        # Find the first time slice remaining in the cleaned group.
        # Find its index in the original group and shift the time dimension by that amount.
        first_cleaned_slice = cleaned_group[time_coord].isel({time_dim: 0})
        dim_index = group[time_coord].dims.index(time_dim)
        time_index = np.where(group[time_coord] == first_cleaned_slice)[dim_index][0]
        n_shift = time_index

        # We want to shift the time dimension by n_shift, but .shift() does not shift
        # the coordinates, which we want to do. So we first use reset_coords() to convert
        # the coordinates to normal variables, apply the shift, then set the coordinates back.
        group_coords = list(group.coords)
        group = group.reset_coords()
        shifted_group = group.shift({time_dim: -n_shift})
        shifted_group = shifted_group.set_coords(group_coords)
        return shifted_group

    return maybe_groupby_and_map(ds, episode_dim, _shift_time_to_not_nan)


def trim_time_to_not_nan(
    ds: xr.Dataset,
    episode_dim: str,
    time_coord: str,
    time_dim: str,
    how: str = "any",
    subset: typing.Iterable[typing.Hashable] | None = None,
) -> xr.Dataset:
    """For each episode in a dataset, set the time coordinate to NaN where data vars are contiguously NaN until the end of the episode.

    Args:
        ds (xr.Dataset): dataset to be processed.
        episode_dim (str): name of the episode dimension (e.g. "shot").
        time_coord (str): name of the time variable (e.g. "time").
        time_dim (str): name of the time dimension (e.g. "time_slice").
        how (str, optional): Either "any" or "all". Forwarded to xr.Dataset.dropna . Defaults to "any".
        subset (typing.Optional[typing.Iterable[typing.Hashable]], optional): Forwarded to xr.Dataset.dropna . Defaults to None.

    Returns:
        xr.Dataset: dataset with the time dimension set to NaN where data vars are contiguously NaN until the end of the episode.
    """

    def _trim_time_to_not_nan(group):
        # Drop NaNs across the 'time_slice' dimension.
        cleaned_group = group.dropna(time_dim, how=how, subset=subset)

        # If there are no time slices left, set all time coord values to NaN.
        if cleaned_group[time_dim].size == 0:
            group[time_coord] = np.nan * group[time_coord]
            return group

        # Find the last time slice remaining in the cleaned group.
        last_cleaned_slice = cleaned_group[time_coord].isel({time_dim: -1})

        # Set all time coord values greater than the last cleaned slice to NaN.
        group_coords = list(group.coords)
        reset_group = group.reset_coords()
        new_time = xr.where(reset_group[time_coord] <= last_cleaned_slice, reset_group[time_coord], np.nan, keep_attrs=True)
        new_time = new_time.reset_coords(drop=True)
        reset_group[time_coord] = new_time
        trimmed_group = reset_group.set_coords(group_coords)
        return trimmed_group

    return maybe_groupby_and_map(ds, episode_dim, _trim_time_to_not_nan)


def expand_time_dim(ds, episode_dim, time_coord, time_dim_new) -> tuple[xr.Dataset, str]:
    """Expand the time dimension of a dataset to 2D along the episode dimension, leaving the dataset passed in unchanged.

    Args:
        ds (xr.Dataset): The dataset to be expanded.
        episode_dim (str): The name of the episode dimension (e.g. "shot").
        time_coord (str): The name of the 1D time coordinate (e.g. "time"), on a dimension of the same or of another name.
        time_dim_new (str): The name of the new time dimension (e.g. "time_slice").

    Returns:
        tuple[xr.Dataset, str]: The expanded dataset, and the name of the new time dimension.
    """
    (time_dim,) = ds[time_coord].dims
    if time_dim in ds.indexes:
        # An index of the old time dimension becomes a plain coordinate, the new dimension gets an index below
        ds = ds.reset_index(time_dim)
    time_expanded = ds[time_coord].expand_dims(dim={episode_dim: ds.sizes[episode_dim]})
    ds = ds.assign_coords({time_coord: time_expanded})
    ds = ds.rename_dims({time_dim: time_dim_new})
    time_dim_new_values = np.arange(ds.sizes[time_dim_new])
    ds = ds.assign_coords({time_dim_new: time_dim_new_values})
    return ds, time_dim_new


def force_drop_nans(ds, data_vars, time_var_dim, episode_var_dim, time_coord) -> xr.Dataset:
    """Mask to largest group within episode of contiguous non-NaN values across specified data variables, then drop NaNs.

    Args:
        ds (xr.Dataset): The dataset to be processed.
        data_vars (list of str): The data variables to consider when determining where NaNs are.
        time_var_dim (str): The name of the time dimension (e.g. "time").
        episode_var_dim (str): The name of the episode dimension (e.g. "shot").
        time_coord (str): The name of the time coordinate (e.g. "time").

    Returns:
        xr.Dataset: The processed dataset with only the largest contiguous non-NaN segment for each episode, and with NaN time slices dropped.
    """

    ds["nan_mask"] = xr.zeros_like(ds[data_vars[0]], dtype=bool)
    for var in data_vars:
        ds["nan_mask"] = ds["nan_mask"] | ds[var].isnull().any(dim=[d for d in ds[var].dims if d not in [time_var_dim, episode_var_dim]])
    no_nan_mask = mask_to_largest_group_mask(~ds["nan_mask"], episode_var_dim, time_var_dim)
    ds = ds.drop_vars("nan_mask")

    if no_nan_mask.sum() == 0:
        raise ValueError("All time slices have NaNs in the model_vars, target_vars, or extra_vars. Cannot create dataloader.")

    time_values = ds[time_coord].where(no_nan_mask, drop=True)
    ds = ds.where(no_nan_mask, drop=True)
    ds = ds.assign_coords({time_coord: time_values})

    return ds
