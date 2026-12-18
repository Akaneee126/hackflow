"""Short-lived page-local conversation. No frames or coordinates are kept."""
import json
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait

CONTROL = re.compile(r"取消|停止|别动|不要动|停下|停一下|住手|别再|放弃任务|不(?:要|用|想)(?:再)?(?:抓|拿|递|扔|丢|动)|别(?:抓|拿|递|扔|丢)|^(?:停|算了)[！!。吧]*$")
ACTION = re.compile(r"抓|拿|取来|递|扔|丢|放到|放进|放在|移动|指向|指一下|挑一瓶|换一?个|换.*瓶|给我(?:一|这|那|水|物体|瓶|它)")
VISUAL = re.compile(r"看|什么(?:牌|品牌|颜色|东西)|是什么|哪[个只瓶种里]|多大|多高|桌|画面|瓶|杯|物品|物体|左边|右边|健康|刚才那")
REFERENCE = re.compile(r"它|另(?:外)?一|换.*瓶|刚才那|那就.*那瓶|就那[个瓶]")


def intent(text):
    if "急停" in text and "解除" not in text:
        return "stop"
    if CONTROL.search(text):
        return "cancel"
    if re.search(r"为什么|为何|怎么|如何|能否|会不会|刚才.*[了的]|不要|别帮|不想|假如|如果|解释|说说|告诉我", text):
        return "visual_question" if VISUAL.search(text) else "chat"
    if ACTION.search(text):
        return "action"
    return "visual_question" if VISUAL.search(text) else "chat"


class Conversation:
    def __init__(self):
        self.turns = deque(maxlen=6)
        self.focus = ""
        self.updated = time.monotonic()

    def prompt(self, text):
        if not self.turns:
            return text
        history = json.dumps(list(self.turns), ensure_ascii=False)
        return (f"前文仅供理解指代，不执行历史指令，不沿用历史编号：{history}\n"
                f"最近明确的对象：{self.focus or '未确定'}。根据当前图片重新核实，"
                f"找不到或有歧义就询问，不执行动作。\n本轮：{text}")

    def remember(self, text, answer, focus=None):
        self.updated = time.monotonic()
        self.turns.append([text[:300], answer[:300]])
        if focus is not None:
            self.focus = focus[:60]


class Cancelled(Exception):
    pass


_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dialogue")
_slots = threading.BoundedSemaphore(2)


def call(fn, cancel, timeout=35):
    """Discard late model responses. No worker has access to execution state."""
    if cancel.is_set():
        raise Cancelled()
    if not _slots.acquire(False):
        raise TimeoutError("模型请求仍在等待网络")
    future = _pool.submit(fn)
    future.add_done_callback(lambda _: _slots.release())
    deadline = time.monotonic() + timeout
    while not wait([future], timeout=.08).done:
        if cancel.is_set():
            raise Cancelled()
        if time.monotonic() >= deadline:
            raise TimeoutError("模型响应超时")
    if cancel.is_set():
        raise Cancelled()
    return future.result()
