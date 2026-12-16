"""权重与激活共用的 QDQ 格式。"""
from . import q4_0, q8_0

WEIGHT_FORMATS = {"Q4_0": q4_0, "Q8_0": q8_0}
