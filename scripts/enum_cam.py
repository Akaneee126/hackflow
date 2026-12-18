"""List cameras visible to the Hikrobot MVS SDK (USB3 Vision + GigE)."""
import os
import sys

sdk = os.path.join(os.environ["MVCAM_COMMON_RUNENV"], "Samples", "Python", "MvImport")
sys.path.append(sdk)

from MvCameraControl_class import *  # noqa: E402,F403

devices = MV_CC_DEVICE_INFO_LIST()
ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, devices)
if ret != 0:
    sys.exit(f"EnumDevices failed: 0x{ret:x}")

print(f"found {devices.nDeviceNum} device(s)")
for i in range(devices.nDeviceNum):
    info = cast(devices.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents  # noqa: F405
    if info.nTLayerType == MV_USB_DEVICE:
        u = info.SpecialInfo.stUsb3VInfo
        model = bytes(u.chModelName).split(b"\0")[0].decode(errors="replace")
        serial = bytes(u.chSerialNumber).split(b"\0")[0].decode(errors="replace")
        print(f"[{i}] USB3  model={model} serial={serial}")
    else:
        g = info.SpecialInfo.stGigEInfo
        model = bytes(g.chModelName).split(b"\0")[0].decode(errors="replace")
        print(f"[{i}] GigE  model={model}")
