from typing import List

from pydantic import BaseModel

from . import MasterParams


class EngineConfig(BaseModel):
    EngineType: str
    EngineName: str
    ServerAddress: str
    PythonFileName: str
    ProtobufPackages: List[str] = ["Wrappers", "NrpGenericProto"]
    EngineTimestep: float = 0.001  # change here according to res


class DataPackProcessingFunction(BaseModel):
    Name: str
    FileName: str


class SimulationConfig(BaseModel):
    SimulationName: str = "test_bullet"
    SimulationDescription: str = (
        "Launch a py_sim engine to run a Bullet simulation and a python engine to control the simulation"
    )
    SimulationTimeout: float
    EngineConfigs: List[EngineConfig] = [
        EngineConfig(
            EngineType="python_grpc",
            EngineName="bullet_simulator",
            ServerAddress="0.0.0.0:1234",
            PythonFileName="src/neurocontroller/nrp_bullet_engine.py",
        ),
        EngineConfig(
            EngineType="python_grpc",
            EngineName="nest_client",
            ServerAddress="0.0.0.0:1235",
            PythonFileName="src/neurocontroller/nrp_neural_engine.py",
        ),
    ]
    DataPackProcessingFunctions: List[DataPackProcessingFunction] = [
        DataPackProcessingFunction(
            Name="to_bullet",
            FileName="src/neurocontroller/nrp_tf_from_nest_to_bullet.py",
        ),
        DataPackProcessingFunction(
            Name="from_bullet",
            FileName="src/neurocontroller/nrp_tf_from_bullet.py",
        ),
    ]

    @classmethod
    def from_masterparams(cls, mp: MasterParams, **kwargs):
        if mp.PLANT == "mujoco":
            kwargs = {**MUJOCO_PLANT, **kwargs}
        return SimulationConfig(
            SimulationTimeout=mp.simulation.duration_ms / 1000,
            **kwargs,
        )


MUJOCO_PLANT = dict(
    SimulationName="test_mujoco",
    SimulationDescription="Launch a python engine to run a MuJoCo simulation of the elbow with muscles and a "
    "python engine to control the simulation",
    EngineConfigs=[
        EngineConfig(
            EngineType="python_grpc",
            EngineName="mujoco_simulator",
            ServerAddress="0.0.0.0:1234",
            PythonFileName="src/neurocontroller/nrp_mujoco_engine.py",
        ),
        EngineConfig(
            EngineType="python_grpc",
            EngineName="nest_client",
            ServerAddress="0.0.0.0:1235",
            PythonFileName="src/neurocontroller/nrp_neural_engine.py",
        ),
    ],
    DataPackProcessingFunctions=[
        DataPackProcessingFunction(
            Name="to_mujoco",
            FileName="src/neurocontroller/nrp_tf_from_nest_to_mujoco.py",
        ),
        DataPackProcessingFunction(
            Name="from_mujoco",
            FileName="src/neurocontroller/nrp_tf_from_mujoco.py",
        ),
    ],
)
