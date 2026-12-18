"""Hikrobot MVS camera adapter.

The vendor Python binding is used on both Windows and Linux. Set
MVCAM_COMMON_RUNENV on Linux to the MVS installation root when the SDK is not
installed in its default location. This module never uses DirectShow.
"""
from __future__ import annotations
import ctypes, os, sys, threading, time
from collections import deque
from pathlib import Path
import cv2, numpy as np
from .camera import Camera

SDK_ROOT=os.environ.get('MVCAM_COMMON_RUNENV')
sys.path.insert(0,str(Path(__file__).with_name('mvs_sdk')))
if SDK_ROOT and Path(SDK_ROOT,'Samples','Python','MvImport').exists():
    sys.path.insert(0,str(Path(SDK_ROOT,'Samples','Python','MvImport')))
from .mvs_sdk.MvCameraControl_class import *
from .mvs_sdk.PixelType_header import *

class MvsCamera(Camera):
    def __init__(self,index=0):
        self.paused=False
        self._stop=threading.Event(); self._lock=threading.Lock(); self._frame=None
        self._frame_times=deque(maxlen=60)
        self._cleanup = []
        self.closed = False
        self._sequence = 0
        self._ready = threading.Event()
        self._error = None
        try:
            self._call(MvCamera.MV_CC_Initialize, (), MvCamera.MV_CC_Finalize)
            self._open(index)
        except BaseException:
            self.close()
            raise

    def _call(self, fn, args, cleanup=None):
        result = fn(*args)
        if result:
            raise RuntimeError(f"{fn.__name__} failed 0x{result & 0xffffffff:08x}")
        if cleanup:
            self._cleanup.append(cleanup)

    def _open(self, index):
        self.cam=MvCamera(); self.closed=False
        types=MV_GIGE_DEVICE|MV_USB_DEVICE
        devices=MV_CC_DEVICE_INFO_LIST(); ret=MvCamera.MV_CC_EnumDevices(types,devices)
        if ret or devices.nDeviceNum<=index: raise RuntimeError(f'MVS device index {index} unavailable, ret=0x{ret:x}, count={devices.nDeviceNum}')
        info=cast(devices.pDeviceInfo[index],POINTER(MV_CC_DEVICE_INFO)).contents
        self.model=bytes(info.SpecialInfo.stUsb3VInfo.chModelName).split(b'\0')[0].decode(errors='replace') if info.nTLayerType == MV_USB_DEVICE else 'GigE'
        self.usb_bcd=int(info.SpecialInfo.stUsb3VInfo.nbcdUSB) if info.nTLayerType == MV_USB_DEVICE else None
        cam = self.cam
        self._call(cam.MV_CC_CreateHandle, (info,), cam.MV_CC_DestroyHandle)
        self._call(cam.MV_CC_OpenDevice, (MV_ACCESS_Exclusive, 0), cam.MV_CC_CloseDevice)
        self._call(cam.MV_CC_SetEnumValue, ('TriggerMode', MV_TRIGGER_MODE_OFF))
        self._call(cam.MV_CC_StartGrabbing, (), cam.MV_CC_StopGrabbing)
        self._thread = threading.Thread(target=self._capture, name="MVS-capture", daemon=True)
        self._thread.start()
        if not self._ready.wait(5):
            raise RuntimeError("MVS 等待首帧超时")
        self.read()

    def _capture(self):
        try:
            self._loop()
        except Exception as exc:
            self._error = str(exc)
            self._ready.set()

    def _loop(self):
        while not self._stop.is_set():
            if self.paused:
                time.sleep(.05); continue
            out=MV_FRAME_OUT();ctypes.memset(ctypes.byref(out),0,ctypes.sizeof(out)); ret=self.cam.MV_CC_GetImageBuffer(out,100)
            if ret:
                self._stop.wait(.005)
                continue
            try:
                if not out.pBufAddr: continue
                fi=out.stFrameInfo; w,h=int(fi.nWidth),int(fi.nHeight); n=int(fi.nFrameLen or w*h)
                raw=np.ctypeslib.as_array(ctypes.cast(out.pBufAddr, ctypes.POINTER(ctypes.c_ubyte*n)).contents)
                if int(fi.enPixelType) in (PixelType_Gvsp_Mono8,PixelType_Gvsp_HB_Mono8): frame=cv2.cvtColor(raw[:w*h].reshape(h,w),cv2.COLOR_GRAY2BGR)
                elif int(fi.enPixelType) in (PixelType_Gvsp_BayerRG8,PixelType_Gvsp_HB_BayerRG8): frame=cv2.cvtColor(raw[:w*h].reshape(h,w),cv2.COLOR_BAYER_RG2BGR)
                elif int(fi.enPixelType) in (PixelType_Gvsp_BayerGB8,PixelType_Gvsp_HB_BayerGB8): frame=cv2.cvtColor(raw[:w*h].reshape(h,w),cv2.COLOR_BAYER_GB2BGR)
                elif int(fi.enPixelType) in (PixelType_Gvsp_RGB8_Packed,PixelType_Gvsp_HB_RGB8_Packed): frame=cv2.cvtColor(raw[:w*h*3].reshape(h,w,3),cv2.COLOR_RGB2BGR)
                else: continue
                # cvtColor owns this output independently of the SDK buffer.
                with self._lock:
                    self._frame = frame
                    self._sequence += 1
                    self._frame_times.append(time.monotonic())
                    self._ready.set()
            finally:
                self._call(self.cam.MV_CC_FreeImageBuffer, (out,))

    def read(self):
        with self._lock:
            if self.closed or self._stop.is_set() or self._error:
                raise RuntimeError(self._error or "MVS 已关闭")
            if self._frame is None or time.monotonic() - self._frame_times[-1] > 2:
                raise RuntimeError("MVS 已超过 2 秒未收到新帧")
            frame = self._frame
        return frame.copy()

    def close(self):
        if self.closed:
            return
        self._stop.set()
        if hasattr(self, "_thread") and self._thread.is_alive():
            self._thread.join(timeout=2)
            if self._thread.is_alive():
                raise RuntimeError("MVS 采集线程尚未退出，暂缓销毁句柄")
        failures = []
        while self._cleanup:
            fn = self._cleanup.pop()
            try:
                self._call(fn, ())
            except Exception as exc:
                failures.append(str(exc))
        self.closed = True
        self._frame = None
        if failures:
            raise RuntimeError("MVS 释放异常 · " + ", ".join(failures))

    def set_settings(self, exposure_us=None, gain_db=None, fps=None):
        # Manual values are ignored by many GenICam cameras while auto mode is on.
        if exposure_us is not None:
            self.cam.MV_CC_SetEnumValueByString('ExposureAuto', 'Off')
        if gain_db is not None:
            self.cam.MV_CC_SetEnumValueByString('GainAuto', 'Off')
        if fps is not None:
            ret=self.cam.MV_CC_SetBoolValue('AcquisitionFrameRateEnable', True)
            if ret: raise RuntimeError(f'MVS AcquisitionFrameRateEnable failed 0x{ret:x}')
        for key, value in (("ExposureTime", exposure_us), ("Gain", gain_db), ("AcquisitionFrameRate", fps)):
            if value is not None:
                ret=self.cam.MV_CC_SetFloatValue(key, float(value))
                if ret: raise RuntimeError(f'MVS {key} failed 0x{ret:x}')
        return self.get_settings()

    def runtime_fps(self):
        with self._lock:
            t=list(self._frame_times)
        return (len(t)-1)/(t[-1]-t[0]) if len(t)>1 and t[-1]>t[0] else 0.0

    def get_settings(self):
        out={}
        for key in ('ExposureTime','Gain','AcquisitionFrameRate'):
            v=MVCC_FLOATVALUE(); ret=self.cam.MV_CC_GetFloatValue(key,v)
            if not ret: out[key]=float(v.fCurValue)
        return out

    def diagnostics(self):
        with self._lock:
            age = time.monotonic() - self._frame_times[-1]
            seq = self._sequence
        return {'frame_seq': seq, 'age_ms': round(age * 1000), 'model': self.model, 'usb_bcd': self.usb_bcd,
                'usb_version': f'{self.usb_bcd >> 8}.{self.usb_bcd & 255:02x}' if self.usb_bcd is not None else None,
                'runtime_fps': round(self.runtime_fps(), 1) if age < 2 else 0}
