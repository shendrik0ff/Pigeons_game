#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Клеточный автомат «Голуби и Кошка» — MP4-версия

Правила:
  * Чёрное поле 300×150 клеток.
  * Еда занимает 3×3 клеток (9 ед.), появляется в случайном месте.
  * Голуби (белые) движутся к еде и едят по 1 ед. за шаг.
  * Кошка (красная) движется к ближайшему голубю.
  * Если кошка ловит голубя — он погибает, кошка останавливается
    на несколько шагов, затем продолжает охоту.
  * Голуби убегают от кошки.
  * Если голубь не ел HUNGER_LIMIT шагов — погибает от голода.
  * Когда еда заканчивается, появляется новый кусок в случайном месте.

Результат — анимация в файле pigeons.mp4:
  фон  — чёрный,
  голуби — белые,
  еда — синяя (3×3 клеток),
  кошка — красная (5×5 клеток).

Зависимости: pip install opencv-python-headless numpy
"""

import random

import cv2
import numpy as np

# ----------------------------- параметры ----------------------------- #
GRID_W = 300         # ширина поля, клеток
GRID_H = 150          # высота поля, клеток
CELL   = 3            # размер клетки в пикселях (итого 900×450)

N_PIGEONS      = 500   # стартовое число голубей
MAX_PIGEONS    = 1000   # максимум голубей одновременно
INITIAL_FOOD   = 9   # количество еды в куске (3×3 = 9)
FOOD_SIZE      = 3    # еда занимает 3×3 клеток
EAT_RATE       = 1    # сколько еды голубь снимает за шаг
HUNGER_LIMIT   = 1000  # сколько шагов без еды голубь переживёт
P_REPRODUCTION = 0.1  # вероятность рождения нового голубя на шаге

# Кошка
CAT_SIZE        = 2   # кошка 2×2 клеток
CAT_PAUSE_STEPS = 5   # сколько шагов кошка стоит после поимки

SEED = 42

TOTAL_FRAMES = 9000   # кадров
FPS = 30             # кадров в секунду

# Рендер в низком разрешении (1 px = 1 клетка), потом upscale ×CELL
RENDER_W = GRID_W   
RENDER_H = GRID_H   

rng = random.Random(SEED)

# ------------------------------- мир ---------------------------------- #
class World:
    def __init__(self):
        self.grid_w = GRID_W
        self.grid_h = GRID_H
        self.pigeons = []
        self.foods   = []
        self.cat     = None
        self._seed()

    def _seed(self):
        for _ in range(N_PIGEONS):
            self.pigeons.append([
                rng.randrange(self.grid_w),
                rng.randrange(self.grid_h),
                0,
            ])
        self._spawn_food()
        self.cat = [
            rng.randrange(self.grid_w),
            rng.randrange(self.grid_h),
            0,
        ]

    def _spawn_food(self):
        half = FOOD_SIZE // 2
        x = rng.randrange(half + 1, self.grid_w - half)
        y = rng.randrange(half + 1, self.grid_h - half)
        self.foods.append([x, y, INITIAL_FOOD])

    def food_at(self, x, y):
        """Возвращает кусок еды, покрывающий клетку (x, y), или None."""
        half = FOOD_SIZE // 2
        for f in self.foods:
            if abs(f[0] - x) <= half and abs(f[1] - y) <= half:
                return f
        return None

    def cat_distance(self, x, y):
        return abs(self.cat[0] - x) + abs(self.cat[1] - y)

    # --------------------------- один шаг --------------------------- #
    def step(self):
        cat_x, cat_y, pause = self.cat

        # --- 1. Кошка ---
        if pause > 0:
            self.cat[2] = pause - 1
        else:
            if self.pigeons:
                nearest = min(self.pigeons, key=lambda p: self.cat_distance(p[0], p[1]))
                dx, dy = self._step_towards(cat_x, cat_y, nearest[0], nearest[1])
                self.cat[0] = (cat_x + 2 * dx) % self.grid_w
                self.cat[1] = (cat_y + 2 * dy) % self.grid_h
                self._check_catch()

        # --- 2. Голуби: движутся к еде, убегают от кошки ---
        new_cat_x, new_cat_y = self.cat[0], self.cat[1]
        for p in self.pigeons:
            d_to_cat = abs(p[0] - new_cat_x) + abs(p[1] - new_cat_y)
            if d_to_cat <= 50:
                dx, dy = self._step_away(p[0], p[1], new_cat_x, new_cat_y)
            else:
                nearest = self._nearest_food(p[0], p[1])
                if nearest is None:
                    dx, dy = self._random_dir()
                else:
                    dx, dy = self._step_towards(p[0], p[1], nearest[0], nearest[1])
            nx = (p[0] + dx) % self.grid_w
            ny = (p[1] + dy) % self.grid_h
            p[0], p[1] = nx, ny

        # --- 3. Голуби едят по EAT_RATE единиц за шаг ---
        for p in self.pigeons:
            f = self.food_at(p[0], p[1])
            if f is not None:
                take = min(EAT_RATE, f[2])
                f[2] -= take
                p[2] = 0
            else:
                p[2] += 1

        # --- 4. Гибель от голода ---
        self.pigeons = [p for p in self.pigeons if p[2] < HUNGER_LIMIT]

        # --- 5. Убираем съеденные куски ---
        self.foods = [f for f in self.foods if f[2] > 0]

        # --- 6. Если еды нет — новый кусок ---
        if not self.foods:
            self._spawn_food()

        # --- 7. Баланс: если голубей много — докидываем еду ---
        if len(self.pigeons) >= 10 * len(self.foods):
            self._spawn_food()

        # --- 8. Рождение голубей ---
        if len(self.pigeons) < MAX_PIGEONS:
            if rng.random() < P_REPRODUCTION:
                self._spawn_pigeon()

        # --- 9. Если все погибли — рефреш ---
        if not self.pigeons:
            for _ in range(N_PIGEONS // 2):
                self._spawn_pigeon()

    def _check_catch(self):
        half = CAT_SIZE // 2
        before = len(self.pigeons)
        self.pigeons = [
            p for p in self.pigeons
            if abs(p[0] - self.cat[0]) > half or abs(p[1] - self.cat[1]) > half
        ]
        if len(self.pigeons) < before:
            self.cat[2] = CAT_PAUSE_STEPS

    def _nearest_food(self, x, y):
        if not self.foods:
            return None
        best = None
        best_d = None
        for f in self.foods:
            d = abs(f[0] - x) + abs(f[1] - y)
            if best_d is None or d < best_d:
                best, best_d = f, d
        return best

    def _step_towards(self, x, y, tx, ty):
        dx, dy = 0, 0
        if tx > x:
            dx = 1
        elif tx < x:
            dx = -1
        if ty > y:
            dy = 1
        elif ty < y:
            dy = -1
        if dx and dy:
            if rng.random() < 0.5:
                dx = 0
            else:
                dy = 0
        return dx, dy

    def _step_away(self, x, y, tx, ty):
        dx, dy = 0, 0
        if tx > x:
            dx = -1
        elif tx < x:
            dx = 1
        if ty > y:
            dy = -1
        elif ty < y:
            dy = 1
        if dx and dy:
            if rng.random() < 0.5:
                dx = 0
            else:
                dy = 0
        return dx, dy

    def _random_dir(self):
        return rng.choice([(1, 0), (-1, 0), (0, 1), (0, -1)])

    def _spawn_pigeon(self):
        self.pigeons.append([
            rng.randrange(self.grid_w),
            rng.randrange(self.grid_h),
            0,
        ])

# ---------------------------- рендеринг ------------------------------- #
# OpenCV работает с BGR
BG     = (0, 0, 0)          # BGR чёрный
PIGEON = (255, 255, 255)    # BGR белый
FOOD   = (255, 0, 0)     # BGR синий (R=0, G=120, B=255)
CAT    = (0, 0, 255)     # BGR красный (R=255, G=30, B=30)


def render(world: World) -> np.ndarray:
    """Возвращает BGR-изображение 1000×500 (1 px = 1 клетка)."""
    img = np.zeros((RENDER_H, RENDER_W, 3), dtype=np.uint8)

    half_f = FOOD_SIZE // 2
    half_c = CAT_SIZE // 2

    # еда: 5×5, яркость по остатку
    for f in world.foods:
        cx, cy, amount = f
        k = amount / INITIAL_FOOD
        col = tuple(int(c * k) for c in FOOD)
        img[cy - half_f : cy + half_f + 1,
            cx - half_f : cx + half_f + 1] = col

    # кошка: 5×5 красная
    catx, caty, _ = world.cat
    img[caty - half_c : caty + half_c + 1,
        catx - half_c : catx + half_c + 1] = CAT

    # голуби: 1×1 белая
    for p in world.pigeons:
        x, y, _ = p
        img[y, x] = PIGEON

    return img


# ------------------------------ main ---------------------------------- #
def main():
    world = World()

    out = "pigeons_cat.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    final_w = GRID_W * CELL   # 2000
    final_h = GRID_H * CELL   # 1000
    writer = cv2.VideoWriter(out, fourcc, FPS, (final_w, final_h))

    for i in range(TOTAL_FRAMES):
        frame = render(world)
        # upscale ×CELL (NEAREST)
        frame = cv2.resize(frame, (final_w, final_h), interpolation=cv2.INTER_NEAREST)
        writer.write(frame)
        world.step()

        if (i + 1) % 30 == 0:
            print(f"  кадр {i+1}/{TOTAL_FRAMES}")

    writer.release()
    print(f"Сохранено: {out}  ({TOTAL_FRAMES} кадров, {FPS} fps, {GRID_W}x{GRID_H} клеток)")


if __name__ == "__main__":
    main()
