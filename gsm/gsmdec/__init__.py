"""A compact, dependency-light GSM receiver/decoder.

Public API::

    from gsmdec import demodulate, decode_bursts
    result = demodulate(iq, fs=2e6)
    messages = decode_bursts(result.bursts, sps=result.sps)
"""

from .coding import (  # noqa: F401
    conv_decode,
    conv_encode,
    crc_bits,
    crc_check,
    fire_check,
    soft_quality,
    xcch_decode,
    xcch_encode,
)
from .bursts import Burst, classify_burst  # noqa: F401
from .demod import DemodResult, demodulate, channelize, load_iq  # noqa: F401
from .receiver import (  # noqa: F401
    DecodedMessage,
    ReceiverResult,
    decode_bursts,
    decode_iq,
)
from .sch import SchInfo, decode_sch, encode_sch  # noqa: F401
from .rach import RachInfo, decode_rach, encode_rach  # noqa: F401
from .tch_f import TchFBlock, decode_tch_f_bursts, encode_tch_f_bursts  # noqa: F401
from .lapdm import LapdmFrame, describe_lapdm, parse_lapdm  # noqa: F401

__all__ = [
    "Burst",
    "DecodedMessage",
    "DemodResult",
    "LapdmFrame",
    "RachInfo",
    "ReceiverResult",
    "SchInfo",
    "TchFBlock",
    "channelize",
    "classify_burst",
    "conv_decode",
    "conv_encode",
    "crc_bits",
    "crc_check",
    "decode_bursts",
    "decode_iq",
    "decode_rach",
    "decode_sch",
    "decode_tch_f_bursts",
    "demodulate",
    "describe_lapdm",
    "encode_rach",
    "encode_sch",
    "encode_tch_f_bursts",
    "fire_check",
    "load_iq",
    "parse_lapdm",
    "soft_quality",
    "xcch_decode",
    "xcch_encode",
]

__version__ = "0.1.0"
