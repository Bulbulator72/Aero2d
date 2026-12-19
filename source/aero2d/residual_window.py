"""Статистика локальной невязки по принятым состояниям стационарного RANS."""
from __future__ import annotations

from collections import deque

import numpy as np


WINDOW_SIZE = 8


class ResidualWindow:
    """Короткое окно одной схемы. Хранит только скаляр на ячейку и наблюдение.

    Нормировка одинакова на всём этапе. Сумма взвешенных модулей невязок
    по уравнениям в ячейке делится на опорную норму однородного потока.
    При сравнении разных итераций нет деления на текущую глобальную норму:
    её изменение не может создать ложное локальное колебание.
    """

    def __init__(self, weights, r_fs, orders):
        self.weights = np.asarray(weights, float)
        self.r_fs = float(r_fs)
        self.floor = 10. ** (1. - orders)
        self.order = 0
        self.samples = deque(maxlen=WINDOW_SIZE)

    def reset(self, order):
        self.order = order
        self.samples.clear()

    def append(self, residual_density):
        """Принимает уже вычисленные R/V после проверки нового поля решателем."""
        if not (0. < self.r_fs < np.inf):
            return
        local = np.einsum("ij,j->i", np.abs(residual_density), self.weights) / self.r_fs
        if not np.isfinite(local).all() or np.max(local) > np.finfo(np.float32).max:
            self.samples.clear()
            return
        self.samples.append(local.astype(np.float32))

    @property
    def full(self):
        return len(self.samples) == WINDOW_SIZE

    def summary(self):
        """Компактная сводка. В файл расчётов не записываются все восемь карт."""
        count = len(self.samples)
        stats = dict(res_cell_count=count, res_cell_order=self.order, res_cell_threshold=self.floor)
        if not count:
            return stats
        samples = np.stack(self.samples, axis=1)
        sorted_values = np.sort(samples, axis=1)
        middle = count // 2
        median = .5 * sorted_values[:, middle] + .5 * sorted_values[:, (count-1)//2]
        amplitude = np.zeros_like(median)
        flags = np.zeros(len(median), dtype=bool)
        if count >= 4:
            # Отбрасываем оба экстремума. Одна аномальная итерация не даёт размаха.
            spread = sorted_values[:, -2] - sorted_values[:, 1]
            np.divide(spread, median, out=amplitude, where=median > 0)
        if self.full:
            # Выбираем верхний дециль, дополнительно требуем высокий абсолютный
            # уровень на большинстве итераций, даже на почти сошедшейся сетке.
            threshold = max(self.floor, float(np.quantile(median, .90)))
            stats["res_cell_threshold"] = threshold
            candidates = np.flatnonzero((median >= threshold) & (amplitude >= .2)
                                        & ((samples >= self.floor).sum(axis=1) >= 6))
            if len(candidates):
                flags[candidates] = self._recurrent(samples[candidates], median[candidates])
        stats.update(res_cell_median=median, res_cell_osc=amplitude, res_cell_mask=flags)
        return stats

    @staticmethod
    def _recurrent(samples, median):
        """Повторные развороты в обеих половинах окна при малом общем дрейфе."""
        half = WINDOW_SIZE // 2
        drift = np.abs(np.median(samples[:, :half], axis=1) - np.median(samples[:, half:], axis=1))
        changes = np.diff(samples, axis=1)
        significant = np.abs(changes) >= .1 * median[:, None]
        # При подсчёте разворотов пропускаем плато и малые изменения.
        previous = np.zeros(len(median), dtype=np.int8)
        reversals = np.zeros(len(median), dtype=np.int8)
        for change, active in zip(changes.T, significant.T):
            direction = np.sign(change).astype(np.int8)
            reversals += active & (direction * previous < 0)
            previous[active] = direction[active]
        return ((drift <= .3 * median) & (reversals >= 3)
                & significant[:, :half-1].any(axis=1) & significant[:, half:].any(axis=1))
