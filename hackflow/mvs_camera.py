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
        MvCamera.MV_CC_Initialize()
        self.cam=MvCamera(); self.closed=False
        types=MV_GIGE_DEVICE|MV_USB_DEVICE
        devices=MV_CC_DEVICE_INFO_LIST(); ret=MvCamera.MV_CC_EnumDevices(types,devices)
        if ret or devices.nDeviceNum<=index: raise RuntimeError(f'MVS device index {index} unavailable, ret=0x{ret:x}, count={devices.nDeviceNum}')
        info=cast(devices.pDeviceInfo[index],POINTER(MV_CC_DEVICE_INFO)).contents
        self.model=bytes(info.SpecialInfo.stUsb3VInfo.chModelName).split(b'\0')[0].decode(errors='replace') if info.nTLayerType == MV_USB_DEVICE else 'GigE'
        self.usb_bcd=int(info.SpecialInfo.stUsb3VInfo.nbcdUSB) if info.nTLayerType == MV_USB_DEVICE else None
        for fn,args in ((self.cam.MV_CC_CreateHandle,(info,)),(self.cam.MV_CC_OpenDevice,(MV_ACCESS_Exclusive,0)),(self.cam.MV_CC_SetEnumValue,('TriggerMode',MV_TRIGGER_MODE_OFF)),(self.cam.MV_CC_StartGrabbing,())):
            ret=fn(*args)
            if ret: self.close(); raise RuntimeError(f'MVS call failed 0x{ret:x}')
        self._thread=threading.Thread(target=self._loop,daemon=True);self._thread.start()
        deadline=time.time()+8
        while self._frame is None and time.time()<deadline: time.sleep(.02)
        if self._frame is None: self.close();raise RuntimeError('MVS opened device but no frame arrived')
    def _loop(self):
        while not self._stop.is_set():
            if self.paused:
                time.sleep(.05); continue
            out=MV_FRAME_OUT();ctypes.memset(ctypes.byref(out),0,ctypes.sizeof(out)); ret=self.cam.MV_CC_GetImageBuffer(out,100)
            if ret or not out.pBufAddr: continue
            try:
                fi=out.stFrameInfo; w,h=int(fi.nWidth),int(fi.nHeight); n=int(fi.nFrameLen or w*h)
                raw=np.ctypeslib.as_array(ctypes.cast(out.pBufAddr, ctypes.POINTER(ctypes.c_ubyte*n)).contents)
                if int(fi.enPixelType) in (PixelType_Gvsp_Mono8,PixelType_Gvsp_HB_Mono8): frame=cv2.cvtColor(raw[:w*h].reshape(h,w),cv2.COLOR_GRAY2BGR)
                elif int(fi.enPixelType) in (PixelType_Gvsp_BayerRG8,PixelType_Gvsp_HB_BayerRG8): frame=cv2.cvtColor(raw[:w*h].reshape(h,w),cv2.COLOR_BAYER_RG2BGR)
                elif int(fi.enPixelType) in (PixelType_Gvsp_BayerGB8,PixelType_Gvsp_HB_BayerGB8): frame=cv2.cvtColor(raw[:w*h].reshape(h,w),cv2.COLOR_BAYER_GB2BGR)
                elif int(fi.enPixelType) in (PixelType_Gvsp_RGB8_Packed,PixelType_Gvsp_HB_RGB8_Packed): frame=cv2.cvtColor(raw[:w*h*3].reshape(h,w,3),cv2.COLOR_RGB2BGR)
                else: continue
                with self._lock:self._frame=frame.copy()
                with self._lock:self._frame_times.append(time.monotonic())
            finally:self.cam.MV_CC_FreeImageBuffer(out)
    def read(self):
        with self._lock:
            if self._frame is None: raise RuntimeError('MVS frame not ready')
            return self._frame.copy()
    def close(self):
        if self.closed:return
        self.closed=True;self._stop.set()
        if hasattr(self,'_thread'):self._thread.join(timeout=2)
        try:self.cam.MV_CC_StopGrabbing();self.cam.MV_CC_CloseDevice();self.cam.MV_CC_DestroyHandle();MvCamera.MV_CC_Finalize()
        except Exception:pass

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
        return {'model': self.model, 'usb_bcd': self.usb_bcd,
                'usb_version': f'{self.usb_bcd >> 8}.{self.usb_bcd & 255:02x}' if self.usb_bcd is not None else None,
                'runtime_fps': round(self.runtime_fps(), 1)}
