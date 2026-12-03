from dataclasses import dataclass, field

import equinox as eqx

from popsim.ml.envs import ModuleTrainingEnv

# Define models that are considered trainable.
TrainableModel = eqx.Module | ModuleTrainingEnv


@dataclass
class TrainingMetadata:
    """Metadata for a training task."""

    @dataclass
    class TimeDepMetadata:
        state_init_vars: list[str]
        time_coord: str
        time_dim: str
        # Variables without a time dimension that hold the past of each sample, handed to the state initialization as-is
        history_vars: list[str] = field(default_factory=list)

    sample_coord: str
    sample_dim: str
    input_vars: list[str]
    target_vars: list[str]
    convert_xr_to_jnp: bool
    time_dep_metadata: TimeDepMetadata | None = None

    @property
    def is_time_dependent(self) -> bool:
        """Check if the metadata is for a time-dependent training task."""
        return self.time_dep_metadata is not None
