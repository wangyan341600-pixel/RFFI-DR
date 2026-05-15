import functools
import pickle
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import ConcatDataset, TensorDataset


WISIG_DATA_PATH = "/home/wangfengsheng/WiSig/ManySig.pkl/ManySig.pkl"
NUM_TRANSMITTERS = 6
DEFAULT_SAMPLES_PER_CELL = 500
DEFAULT_DAY_INDEX = 0
DEFAULT_EQUALIZED = 1
DEFAULT_NORM_MODE = "avg_power"
CR_DOMAINS: Mapping[str, str] = {
    "D1": "1-1",
    "D2": "1-19",
    "D3": "14-7",
    "D4": "18-2",
}


@dataclass(frozen=True)
class SplitData:
    x: np.ndarray
    y: np.ndarray
    receiver: str
    domain: str


@dataclass(frozen=True)
class DomainSplits:
    domain: str
    receiver: str
    train: SplitData
    val: SplitData
    test: SplitData


@functools.lru_cache(maxsize=2)
def load_manysig_pickle(data_path: str = WISIG_DATA_PATH):
    with open(data_path, "rb") as file:
        return pickle.load(file)


def max_power_normalization(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """TFMix per-sample max-power normalization for IQ arrays shaped (N, 2, T)."""
    x = x.astype(np.float32, copy=True)
    max_power = np.max(np.square(x[:, 0, :]) + np.square(x[:, 1, :]), axis=1)
    scale = np.sqrt(np.maximum(max_power, eps)).astype(np.float32)
    return x / scale[:, None, None]


def avg_power_normalization(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """WiSig example-code unit-average-power normalization for (N, 2, T)."""
    x = x.astype(np.float32, copy=True)
    avg_power = np.mean(np.square(x[:, 0, :]) + np.square(x[:, 1, :]), axis=1)
    scale = np.sqrt(np.maximum(avg_power, eps)).astype(np.float32)
    return x / scale[:, None, None]


def normalize_iq(x: np.ndarray, norm_mode: str) -> np.ndarray:
    if norm_mode == "avg_power":
        return avg_power_normalization(x)
    if norm_mode == "max_power":
        return max_power_normalization(x)
    if norm_mode == "none":
        return x.astype(np.float32, copy=True)
    raise ValueError("norm_mode must be one of: avg_power, max_power, none")


def power_normalization(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return max_power_normalization(x, eps=eps)


def _cell_to_iq(cell: np.ndarray) -> np.ndarray:
    if cell.ndim != 3:
        raise ValueError(f"Expected a 3D WiSig cell, got shape {cell.shape}")
    if cell.shape[1:] == (256, 2):
        return np.transpose(cell, (0, 2, 1))
    if cell.shape[1:] == (2, 256):
        return cell
    raise ValueError(f"Expected WiSig samples shaped (N,256,2) or (N,2,256), got {cell.shape}")


def get_receiver_dataset(
    receiver: str,
    *,
    data_path: str = WISIG_DATA_PATH,
    data: Optional[Mapping] = None,
    num_transmitters: int = NUM_TRANSMITTERS,
    samples_per_cell: int = DEFAULT_SAMPLES_PER_CELL,
    day_index: int = DEFAULT_DAY_INDEX,
    equalized: int = DEFAULT_EQUALIZED,
    norm_mode: str = DEFAULT_NORM_MODE,
) -> tuple[np.ndarray, np.ndarray]:
    raw = data if data is not None else load_manysig_pickle(data_path)
    rx_list = list(raw["rx_list"])
    if receiver not in rx_list:
        raise ValueError(f"Receiver {receiver!r} not found in rx_list={rx_list}")
    rx_index = rx_list.index(receiver)
    equalized_list = list(raw.get("equalized_list", [0]))
    if equalized not in equalized_list:
        raise ValueError(f"equalized={equalized} not found in equalized_list={equalized_list}")
    equalized_index = equalized_list.index(equalized)

    x_dataset: List[np.ndarray] = []
    y_dataset: List[int] = []
    for tx in range(num_transmitters):
        tx_data = raw["data"][tx][rx_index][day_index][equalized_index]
        tx_iq = _cell_to_iq(tx_data)
        if tx_iq.shape[0] < samples_per_cell:
            raise ValueError(
                f"Not enough samples for rx={receiver}, tx={tx}: "
                f"{tx_iq.shape[0]} < {samples_per_cell}"
            )
        tx_iq = tx_iq[:samples_per_cell].astype(np.float32, copy=False)
        x_dataset.append(tx_iq)
        y_dataset.extend([tx] * samples_per_cell)

    x = np.vstack(x_dataset)
    y = np.asarray(y_dataset, dtype=np.int64)
    x = normalize_iq(x, norm_mode)
    return x, y


def split_receiver_dataset(
    domain: str,
    receiver: str,
    *,
    seed: int,
    data_path: str = WISIG_DATA_PATH,
    data: Optional[Mapping] = None,
    num_transmitters: int = NUM_TRANSMITTERS,
    samples_per_cell: int = DEFAULT_SAMPLES_PER_CELL,
    day_index: int = DEFAULT_DAY_INDEX,
    equalized: int = DEFAULT_EQUALIZED,
    norm_mode: str = DEFAULT_NORM_MODE,
) -> DomainSplits:
    x, y = get_receiver_dataset(
        receiver,
        data_path=data_path,
        data=data,
        num_transmitters=num_transmitters,
        samples_per_cell=samples_per_cell,
        day_index=day_index,
        equalized=equalized,
        norm_mode=norm_mode,
    )
    x_remaining, x_test, y_remaining, y_test = train_test_split(
        x, y, test_size=0.1, random_state=seed
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_remaining, y_remaining, test_size=0.3, random_state=seed
    )
    return DomainSplits(
        domain=domain,
        receiver=receiver,
        train=SplitData(x_train, y_train.astype(np.int64), receiver, domain),
        val=SplitData(x_val, y_val.astype(np.int64), receiver, domain),
        test=SplitData(x_test, y_test.astype(np.int64), receiver, domain),
    )


def load_cr_splits(
    *,
    data_path: str = WISIG_DATA_PATH,
    seed: int,
    samples_per_cell: int = DEFAULT_SAMPLES_PER_CELL,
    day_index: int = DEFAULT_DAY_INDEX,
    equalized: int = DEFAULT_EQUALIZED,
    norm_mode: str = DEFAULT_NORM_MODE,
    domains: Mapping[str, str] = CR_DOMAINS,
) -> Dict[str, DomainSplits]:
    raw = load_manysig_pickle(data_path)
    return {
        domain: split_receiver_dataset(
            domain,
            receiver,
            seed=seed,
            data_path=data_path,
            data=raw,
            samples_per_cell=samples_per_cell,
            day_index=day_index,
            equalized=equalized,
            norm_mode=norm_mode,
        )
        for domain, receiver in domains.items()
    }


def to_tensor_dataset(split: SplitData) -> TensorDataset:
    x = torch.from_numpy(split.x).float()
    y = torch.from_numpy(split.y).long()
    return TensorDataset(x, y)


def concat_splits(splits: Iterable[SplitData]) -> ConcatDataset:
    return ConcatDataset([to_tensor_dataset(split) for split in splits])


def source_domains_for(target_domain: str, domains: Sequence[str] = tuple(CR_DOMAINS.keys())) -> List[str]:
    if target_domain not in domains:
        raise ValueError(f"Unknown target_domain={target_domain!r}; expected one of {list(domains)}")
    return [domain for domain in domains if domain != target_domain]
