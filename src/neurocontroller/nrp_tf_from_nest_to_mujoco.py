# This is calculated on NRP-Core side

from nrp_core import *
from nrp_core.data.nrp_protobuf import *


@EngineDataPack(
    keyword="control_cmd", id=DataPackIdentifier("control_cmd", "nest_client")
)
@TransceiverFunction("mujoco_simulator")
def to_mujoco(control_cmd):
    datapack = NrpGenericProtoArrayDoubleDataPack("control_cmd", "mujoco_simulator")
    datapack.data.array.extend(control_cmd.data.array)

    return [datapack]
