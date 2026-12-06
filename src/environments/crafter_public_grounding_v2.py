"""仅使用 RGB64 和公开美术资产的受限 Crafter table grounding。

没有原生环境参数，不导入 Crafter Env，不读 semantic、坐标、配方或 setup。
范围限定为 Crafter 1.8.3 的默认 9×7 局部渲染、7×7 像素瓦片及正常清醒
光照。匹配模型只覆盖 daylight∈[0.5,1] 的无随机噪声着色；其他情况未决。
"""
from __future__ import annotations

import hashlib
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance


TILE_PIXELS = 7
PLAYER_CELL = (4, 3)
NEIGHBOR_OFFSETS = tuple((dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dx, dy) != (0, 0))
# 公开材质图像名称，不读取规则/配方或材料状态表。
MATERIAL_ASSETS = (
    "table", "grass", "path", "sand", "water", "lava", "tree", "stone",
    "coal", "iron", "diamond", "furnace", "leaves",
)
MIN_DAYLIGHT = 0.5
MAX_RMSE = 0.7
MAX_ABSOLUTE_ERROR = 1
MAX_DAYLIGHT_SPREAD = 0.012
DAYLIGHT_FIT_PADDING = 0.003


def _default_assets() -> Path:
    # 只解析包位置；不 import crafter，也不实例化任何环境。
    spec = find_spec("crafter")
    if spec is None or spec.origin is None:
        raise RuntimeError("需要可定位的 Crafter 公开 PNG 资产，或显式 template_dir")
    return Path(spec.origin).parent / "assets"


def _rgb_texture(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode == "RGBA" and np.any(np.asarray(image)[..., 3] != 255):
            raise ValueError(f"材质模板不能含透明对象遮挡: {path.name}")
        return np.asarray(image.convert("RGB").resize((TILE_PIXELS, TILE_PIXELS), resample=Image.Resampling.NEAREST)).copy()


def _night_endpoint(texture: np.ndarray) -> np.ndarray:
    # 与原生 LocalView 的 daylight>=0.5 分支逐像素相同的公开着色变换。
    desaturated = np.asarray(ImageEnhance.Color(Image.fromarray(texture)).enhance(0.4))
    return 0.5 * desaturated.astype(np.float64) + np.array([0.0, 8.0, 32.0])


class CrafterPublicGrounder:
    """保守三态识别器；可信度只来自当前 RGB 的完整瓦片匹配。

    ``assume_legal_player_cell=True`` 是显式适用范围：正常合法站位的玩家
    中心材质不能是不可站立的 table。默认 False 时，八邻格无 table 仍因
    玩家遮挡中心格而返回 unknown；不能用 oracle 状态补足该假设。
    """

    def __init__(self, template_dir: str | Path | None = None, *,
                 assume_legal_player_cell: bool = False) -> None:
        if type(assume_legal_player_cell) is not bool:
            raise TypeError("assume_legal_player_cell 必须是 bool")
        directory = _default_assets() if template_dir is None else Path(template_dir)
        self.assume_legal_player_cell = assume_legal_player_cell
        self._textures: dict[str, np.ndarray] = {}
        self._endpoints: dict[str, np.ndarray] = {}
        self._asset_hashes: dict[str, str] = {}
        for name in MATERIAL_ASSETS:
            path = directory / f"{name}.png"
            texture = _rgb_texture(path)
            self._textures[name] = texture
            self._endpoints[name] = _night_endpoint(texture)
            self._asset_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()

    def _cell(self, pixels: np.ndarray, dx: int, dy: int) -> dict[str, Any]:
        observed = pixels.astype(np.float64)
        fits = []
        for name, texture in self._textures.items():
            endpoint = self._endpoints[name]
            slope = texture.astype(np.float64) - endpoint
            norm = float(np.sum(slope * slope))
            if not norm:
                continue
            # 原生画面转 uint8 向下取整；+0.5 消除量化方向偏差。
            raw_daylight = float(np.sum(slope * (observed + 0.5 - endpoint)) / norm)
            uncorrected_daylight = float(np.sum(slope * (observed - endpoint)) / norm)
            daylight = float(np.clip(raw_daylight, MIN_DAYLIGHT, 1.0))
            prediction = np.clip(endpoint + daylight * slope, 0, 255).astype(np.uint8)
            residual = prediction.astype(np.float64) - observed
            rmse = float(np.sqrt(np.mean(residual * residual)))
            maximum = int(np.max(np.abs(residual)))
            # 精确明亮端点没有向下取整损失，统一 +0.5 可能越过 1。
            # 用两个量化估计形成区间；仍须通过完整瓦片残差和范围检查。
            if (max(raw_daylight, uncorrected_daylight) >= MIN_DAYLIGHT - DAYLIGHT_FIT_PADDING
                    and min(raw_daylight, uncorrected_daylight) <= 1.0 + DAYLIGHT_FIT_PADDING
                    and rmse <= MAX_RMSE and maximum <= MAX_ABSOLUTE_ERROR):
                fits.append((rmse, maximum, name, daylight))
        fits.sort()
        if len(fits) != 1:
            return {"dx": dx, "dy": dy, "table": "unknown", "material": None,
                    "daylight_estimate": None, "rmse": None, "max_abs_error": None,
                    "reason": "unexplained_or_ambiguous_full_tile"}
        rmse, maximum, name, daylight = fits[0]
        return {"dx": dx, "dy": dy, "table": name == "table", "material": name,
                "daylight_estimate": daylight, "rmse": rmse, "max_abs_error": maximum,
                "reason": "complete_public_material_match"}

    def observe(self, rgb: Any) -> dict[str, Any]:
        """不确定输入返回 unknown；不把缺失、遮挡或图像边缘当无 table。"""
        scope = {
            "interface": "crafter_rgb64_table_grounding_v2",
            "native_version": "1.8.3", "local_grid": [9, 7],
            "tile_pixels": TILE_PIXELS, "player_cell": list(PLAYER_CELL),
            "neighbor_offsets": [list(offset) for offset in NEIGHBOR_OFFSETS],
            "center_assumption": "legal_player_cannot_stand_on_table" if self.assume_legal_player_cell else "center_occluded_unknown",
            "daylight_model_range": [MIN_DAYLIGHT, 1.0], "sleeping_model_supported": False,
        }
        result = {"table_nearby": "unknown", "cells": [], "scope": scope,
                  "daylight_estimate": None, "daylight_spread": None,
                  "reason": "invalid_rgb_geometry_or_dtype",
                  "provenance": {"source": "public_png_templates_only", "asset_sha256": dict(self._asset_hashes),
                                 "max_rmse": MAX_RMSE, "max_abs_error": MAX_ABSOLUTE_ERROR,
                                 "max_daylight_spread": MAX_DAYLIGHT_SPREAD}}
        if not isinstance(rgb, np.ndarray) or rgb.shape != (64, 64, 3) or rgb.dtype != np.uint8:
            return result
        for dx, dy in NEIGHBOR_OFFSETS:
            x, y = PLAYER_CELL[0] + dx, PLAYER_CELL[1] + dy
            tile = rgb[y * TILE_PIXELS:(y + 1) * TILE_PIXELS, x * TILE_PIXELS:(x + 1) * TILE_PIXELS]
            result["cells"].append(self._cell(tile, dx, dy))
        fitted = [cell["daylight_estimate"] for cell in result["cells"] if cell["daylight_estimate"] is not None]
        if fitted:
            result["daylight_estimate"] = float(np.median(fitted))
            result["daylight_spread"] = float(max(fitted) - min(fitted))
        if fitted and result["daylight_spread"] > MAX_DAYLIGHT_SPREAD:
            result["reason"] = "inconsistent_neighbor_lighting"
        elif any(cell["table"] is True for cell in result["cells"]):
            result["table_nearby"] = True
            result["reason"] = "visible_complete_table_neighbor"
        elif not self.assume_legal_player_cell:
            result["reason"] = "player_center_occluded_without_legal_standing_scope"
        elif all(cell["table"] is False for cell in result["cells"]):
            result["table_nearby"] = False
            result["reason"] = "all_eight_neighbors_complete_non_table_under_legal_standing_scope"
        else:
            result["reason"] = "occluded_edge_noisy_or_unexplained_neighbor"
        return result


def ground_nearby_table(rgb: Any, *, template_dir: str | Path | None = None,
                        assume_legal_player_cell: bool = False) -> bool | str:
    """一次性便捷接口；连续使用应复用 CrafterPublicGrounder 以免重复加载。"""
    return CrafterPublicGrounder(template_dir, assume_legal_player_cell=assume_legal_player_cell).observe(rgb)["table_nearby"]
