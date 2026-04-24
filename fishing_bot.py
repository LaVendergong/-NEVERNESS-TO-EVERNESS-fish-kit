import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import keyboard
import mss
import numpy as np
import pydirectinput


@dataclass
class Config:
    capture_region: dict
    fish_hsv_low: Tuple[int, int, int]
    fish_hsv_high: Tuple[int, int, int]
    line_hsv_low: Tuple[int, int, int]
    line_hsv_high: Tuple[int, int, int]
    bar_hsv_low: Tuple[int, int, int]
    bar_hsv_high: Tuple[int, int, int]
    left_key: str
    right_key: str
    dead_zone_px: int
    edge_margin_px: int
    min_blob_area: int
    min_col_pixels: int
    max_x_jump: int
    max_lost_frames: int
    mask_open_kernel: int
    mask_close_kernel: int
    enable_clahe: bool
    target_fps: int
    log_every_n_frames: int
    test_image_path: str
    debug_window_scale: float
    fullscreen_debug: bool
    debug_show_full_monitor: bool
    dry_run_default: bool
    show_mask_windows: bool


def save_config(path: Path, config: Config) -> None:
    raw = {
        "capture_region": config.capture_region,
        "fish_hsv_low": list(config.fish_hsv_low),
        "fish_hsv_high": list(config.fish_hsv_high),
        "line_hsv_low": list(config.line_hsv_low),
        "line_hsv_high": list(config.line_hsv_high),
        "bar_hsv_low": list(config.bar_hsv_low),
        "bar_hsv_high": list(config.bar_hsv_high),
        "left_key": config.left_key,
        "right_key": config.right_key,
        "dead_zone_px": config.dead_zone_px,
        "edge_margin_px": config.edge_margin_px,
        "min_blob_area": config.min_blob_area,
        "min_col_pixels": config.min_col_pixels,
        "max_x_jump": config.max_x_jump,
        "max_lost_frames": config.max_lost_frames,
        "mask_open_kernel": config.mask_open_kernel,
        "mask_close_kernel": config.mask_close_kernel,
        "enable_clahe": config.enable_clahe,
        "target_fps": config.target_fps,
        "log_every_n_frames": config.log_every_n_frames,
        "test_image_path": config.test_image_path,
        "debug_window_scale": config.debug_window_scale,
        "fullscreen_debug": config.fullscreen_debug,
        "debug_show_full_monitor": config.debug_show_full_monitor,
        "dry_run_default": config.dry_run_default,
        "show_mask_windows": config.show_mask_windows,
    }
    path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")


def load_config(path: Path) -> Config:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return Config(
        capture_region=raw["capture_region"],
        fish_hsv_low=tuple(raw["fish_hsv_low"]),
        fish_hsv_high=tuple(raw["fish_hsv_high"]),
        line_hsv_low=tuple(raw["line_hsv_low"]),
        line_hsv_high=tuple(raw["line_hsv_high"]),
        bar_hsv_low=tuple(raw["bar_hsv_low"]),
        bar_hsv_high=tuple(raw["bar_hsv_high"]),
        left_key=raw.get("left_key", "a"),
        right_key=raw.get("right_key", "d"),
        dead_zone_px=int(raw.get("dead_zone_px", 6)),
        edge_margin_px=int(raw.get("edge_margin_px", 8)),
        min_blob_area=int(raw.get("min_blob_area", 35)),
        min_col_pixels=int(raw.get("min_col_pixels", 2)),
        max_x_jump=int(raw.get("max_x_jump", 35)),
        max_lost_frames=int(raw.get("max_lost_frames", 6)),
        mask_open_kernel=int(raw.get("mask_open_kernel", 3)),
        mask_close_kernel=int(raw.get("mask_close_kernel", 5)),
        enable_clahe=bool(raw.get("enable_clahe", True)),
        target_fps=int(raw.get("target_fps", 30)),
        log_every_n_frames=int(raw.get("log_every_n_frames", 1)),
        test_image_path=str(raw.get("test_image_path", "")),
        debug_window_scale=float(raw.get("debug_window_scale", 1.0)),
        fullscreen_debug=bool(raw.get("fullscreen_debug", True)),
        debug_show_full_monitor=bool(raw.get("debug_show_full_monitor", True)),
        dry_run_default=bool(raw.get("dry_run_default", False)),
        show_mask_windows=bool(raw.get("show_mask_windows", False)),
    )


def resolve_config_path() -> Path:
    # 打包后统一使用 exe 同目录配置；源码运行使用脚本同目录配置。
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().with_name("fishing_config.json")
    return Path(__file__).resolve().with_name("fishing_config.json")


def enhance_hsv(hsv: np.ndarray, enable_clahe: bool) -> np.ndarray:
    if not enable_clahe:
        return hsv
    h, s, v = cv2.split(hsv)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    v = clahe.apply(v)
    return cv2.merge((h, s, v))


def make_mask(
    hsv: np.ndarray,
    low: Tuple[int, int, int],
    high: Tuple[int, int, int],
    open_kernel_size: int,
    close_kernel_size: int,
) -> np.ndarray:
    mask = cv2.inRange(hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8))
    open_kernel_size = max(1, open_kernel_size | 1)
    close_kernel_size = max(1, close_kernel_size | 1)
    open_kernel = np.ones((open_kernel_size, open_kernel_size), np.uint8)
    close_kernel = np.ones((close_kernel_size, close_kernel_size), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    return mask


def make_relaxed_range(
    low: Tuple[int, int, int],
    high: Tuple[int, int, int],
    h_pad: int = 10,
    sv_pad_low: int = 25,
    sv_pad_high: int = 10,
) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    low_h = max(0, int(low[0]) - h_pad)
    low_s = max(0, int(low[1]) - sv_pad_low)
    low_v = max(0, int(low[2]) - sv_pad_low)
    high_h = min(179, int(high[0]) + h_pad)
    high_s = min(255, int(high[1]) + sv_pad_high)
    high_v = min(255, int(high[2]) + sv_pad_high)
    return (low_h, low_s, low_v), (high_h, high_s, high_v)


def largest_blob_center_x(mask: np.ndarray, min_area: int) -> Optional[int]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_area = 0.0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area <= best_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        best = x + w // 2
        best_area = area
    return best


def tracked_blob_center_x(
    mask: np.ndarray,
    min_area: int,
    prev_x: Optional[int],
    max_x_jump: int,
) -> Optional[int]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        cx = x + w // 2
        candidates.append((cx, area))
    if not candidates:
        return None
    if prev_x is None:
        return int(max(candidates, key=lambda item: item[1])[0])
    near = [item for item in candidates if abs(item[0] - prev_x) <= max_x_jump]
    if near:
        return int(max(near, key=lambda item: item[1])[0])
    return int(max(candidates, key=lambda item: item[1])[0])


def dominant_span(mask: np.ndarray, min_area: int) -> Optional[Tuple[int, int]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_area = 0.0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area <= best_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        best = (x, x + w)
        best_area = area
    return best


def center_x_by_projection(mask: np.ndarray, min_col_pixels: int = 2) -> Optional[int]:
    col_counts = np.count_nonzero(mask, axis=0)
    active = np.where(col_counts >= min_col_pixels)[0]
    if active.size == 0:
        return None
    return int(active.mean())


def longest_span_from_counts(counts: np.ndarray, min_col_pixels: int, min_width: int = 2) -> Optional[Tuple[int, int]]:
    active = np.where(counts >= min_col_pixels)[0]
    if active.size == 0:
        return None
    best = None
    start = int(active[0])
    prev = int(active[0])
    for idx in active[1:]:
        idx = int(idx)
        if idx == prev + 1:
            prev = idx
            continue
        if prev - start + 1 >= min_width:
            if best is None or (prev - start) > (best[1] - best[0]):
                best = (start, prev)
        start = idx
        prev = idx
    if prev - start + 1 >= min_width:
        if best is None or (prev - start) > (best[1] - best[0]):
            best = (start, prev)
    return best


def peak_x_from_counts(
    counts: np.ndarray, min_col_pixels: int, prev_x: Optional[int], max_x_jump: int
) -> Optional[int]:
    candidates = np.where(counts >= min_col_pixels)[0]
    if candidates.size == 0:
        return None
    if prev_x is None:
        return int(candidates[np.argmax(counts[candidates])])
    nearby = [int(x) for x in candidates if abs(int(x) - prev_x) <= max_x_jump]
    if nearby:
        return int(max(nearby, key=lambda x: int(counts[x])))
    return int(candidates[np.argmax(counts[candidates])])


def span_by_projection(mask: np.ndarray, min_col_pixels: int = 2) -> Optional[Tuple[int, int]]:
    col_counts = np.count_nonzero(mask, axis=0)
    active = np.where(col_counts >= min_col_pixels)[0]
    if active.size == 0:
        return None
    return int(active[0]), int(active[-1])


def motion_center_x(prev_gray: Optional[np.ndarray], gray: np.ndarray, min_col_pixels: int) -> Optional[int]:
    if prev_gray is None:
        return None
    diff = cv2.absdiff(gray, prev_gray)
    _, motion = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
    motion = cv2.medianBlur(motion, 3)
    return center_x_by_projection(motion, min_col_pixels=max(2, min_col_pixels))


def release_keys(left_key: str, right_key: str) -> None:
    pydirectinput.keyUp(left_key)
    pydirectinput.keyUp(right_key)


def tap(key: str, duration: float) -> None:
    pydirectinput.keyDown(key)
    time.sleep(duration)
    pydirectinput.keyUp(key)


def select_capture_region(sct: mss.MSS, fallback_region: dict) -> Optional[dict]:
    monitor = sct.monitors[1]
    shot = sct.grab(monitor)
    frame = np.array(shot)
    bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    preview = bgr.copy()

    fr = fallback_region
    l = int(fr["left"] - monitor["left"])
    t = int(fr["top"] - monitor["top"])
    w = int(fr["width"])
    h = int(fr["height"])
    cv2.rectangle(preview, (l, t), (l + w, t + h), (0, 255, 255), 2)
    cv2.putText(
        preview,
        "Select ROI and press ENTER / SPACE, or C to cancel",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )
    roi = cv2.selectROI("Select Fishing Region", preview, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow("Select Fishing Region")
    x, y, rw, rh = [int(v) for v in roi]
    if rw <= 0 or rh <= 0:
        return None
    return {
        "left": monitor["left"] + x,
        "top": monitor["top"] + y,
        "width": rw,
        "height": rh,
    }


def run_bot(config: Config, config_path: Path) -> None:
    pydirectinput.PAUSE = 0.0
    pydirectinput.FAILSAFE = False

    running = False
    dry_run = config.dry_run_default
    frame_interval = 1.0 / max(1, config.target_fps)
    pulse_min = 0.01
    pulse_max = 0.05
    _ = config_path  # 纯日志模式下不再使用弹窗选区

    print("F8: 开始自动控制")
    print("F9: 暂停自动控制")
    print("F6: 切换测试模式(只识别不按键)")
    print("ESC: 退出脚本")
    print(f"当前按键: left={config.left_key}, right={config.right_key}")
    print(f"启动模式: {'TEST(不按键)' if dry_run else 'LIVE(会按键)'}")
    print(f"capture_region: {config.capture_region}")
    print("实时状态: mode run fish_x line_x bar_span error action hit% lost")
    if config.test_image_path:
        print(f"静态图测试: {config.test_image_path}")

    with mss.MSS() as sct:
        static_bgr = None
        if config.test_image_path:
            img_path = Path(config.test_image_path)
            if img_path.exists():
                static_bgr = cv2.imread(str(img_path))
                if static_bgr is None:
                    print("警告: test_image_path 读取失败，改为屏幕抓取模式")
            else:
                print("警告: test_image_path 不存在，改为屏幕抓取模式")
        frame_id = 0
        last_line_len = 0
        prev_fish_x: Optional[int] = None
        prev_line_x: Optional[int] = None
        prev_bar_span: Optional[Tuple[int, int]] = None
        prev_gray: Optional[np.ndarray] = None
        fish_lost = 0
        line_lost = 0
        bar_lost = 0
        while True:
            loop_start = time.perf_counter()

            if keyboard.is_pressed("f8"):
                running = True
                time.sleep(0.2)
            if keyboard.is_pressed("f9"):
                running = False
                release_keys(config.left_key, config.right_key)
                time.sleep(0.2)
            if keyboard.is_pressed("f6"):
                dry_run = not dry_run
                release_keys(config.left_key, config.right_key)
                print(f"\n模式切换: {'TEST(不按键)' if dry_run else 'LIVE(会按键)'}")
                time.sleep(0.2)
            if keyboard.is_pressed("esc"):
                break

            if static_bgr is not None:
                bgr = static_bgr.copy()
            else:
                shot = sct.grab(config.capture_region)
                frame = np.array(shot)
                bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            hsv = enhance_hsv(hsv, config.enable_clahe)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

            fish_mask = make_mask(
                hsv, config.fish_hsv_low, config.fish_hsv_high, config.mask_open_kernel, config.mask_close_kernel
            )
            line_mask = make_mask(
                hsv, config.line_hsv_low, config.line_hsv_high, config.mask_open_kernel, config.mask_close_kernel
            )
            bar_mask = make_mask(
                hsv, config.bar_hsv_low, config.bar_hsv_high, config.mask_open_kernel, config.mask_close_kernel
            )
            total_px = fish_mask.size
            fish_ratio = float(np.count_nonzero(fish_mask)) / total_px
            line_ratio = float(np.count_nonzero(line_mask)) / total_px
            bar_ratio = float(np.count_nonzero(bar_mask)) / total_px

            fish_col_counts = np.count_nonzero(fish_mask, axis=0)
            line_col_counts = np.count_nonzero(line_mask, axis=0)
            bar_col_counts = np.count_nonzero(bar_mask, axis=0)

            fish_x = None
            line_x = None
            bar_span = None
            fish_source = "none"

            # 优先按列信号识别（对横向条形UI更稳定）。
            fish_seg = longest_span_from_counts(fish_col_counts, config.min_col_pixels, min_width=3)
            if fish_seg is not None:
                fish_x = (fish_seg[0] + fish_seg[1]) // 2
                fish_source = "colspan"

            line_x = peak_x_from_counts(line_col_counts, config.min_col_pixels, prev_line_x, config.max_x_jump)
            bar_span = longest_span_from_counts(bar_col_counts, config.min_col_pixels, min_width=max(8, bgr.shape[1] // 6))

            # 条形边界有重叠时，改用联合掩膜估算边界。
            if bar_span is None:
                merged_for_bar = cv2.bitwise_or(bar_mask, fish_mask)
                merged_for_bar = cv2.bitwise_or(merged_for_bar, line_mask)
                merged_counts = np.count_nonzero(merged_for_bar, axis=0)
                bar_span = longest_span_from_counts(
                    merged_counts, config.min_col_pixels, min_width=max(8, bgr.shape[1] // 6)
                )

            # 轮廓法对细线和断裂目标容易丢失，失败时用投影兜底。
            if fish_x is None:
                fish_source = "proj"
                fish_x = center_x_by_projection(fish_mask, min_col_pixels=config.min_col_pixels)
            if line_x is None:
                line_x = center_x_by_projection(line_mask, min_col_pixels=config.min_col_pixels)
            if bar_span is None:
                bar_span = span_by_projection(bar_mask, min_col_pixels=config.min_col_pixels)

            # fish 常见问题: 色相稍偏就会全部丢失，做一次宽松阈值二次检测。
            if fish_x is None:
                relaxed_low, relaxed_high = make_relaxed_range(config.fish_hsv_low, config.fish_hsv_high)
                fish_mask_relaxed = make_mask(
                    hsv, relaxed_low, relaxed_high, config.mask_open_kernel, config.mask_close_kernel
                )
                fish_x = tracked_blob_center_x(fish_mask_relaxed, config.min_blob_area, prev_fish_x, config.max_x_jump)
                if fish_x is None:
                    fish_x = center_x_by_projection(fish_mask_relaxed, min_col_pixels=config.min_col_pixels)
                if fish_x is not None:
                    fish_source = "relaxed"

            # 如果 bar 受 line/fish 重合影响，使用联合掩膜求跨度兜底。
            if bar_span is None or (bar_span[1] - bar_span[0]) < max(20, bgr.shape[1] // 5):
                merged_mask = cv2.bitwise_or(bar_mask, fish_mask)
                merged_mask = cv2.bitwise_or(merged_mask, line_mask)
                merged_span = span_by_projection(merged_mask, min_col_pixels=config.min_col_pixels)
                if merged_span is not None:
                    bar_span = merged_span

            # 最后兜底: motion 估计 fish，大幅减少 fish_x=NONE。
            if fish_x is None:
                motion_x = motion_center_x(prev_gray, gray, config.min_col_pixels)
                if motion_x is not None:
                    fish_x = motion_x
                    fish_source = "motion"

            if fish_x is None:
                fish_lost += 1
                if prev_fish_x is not None and fish_lost <= config.max_lost_frames:
                    fish_x = prev_fish_x
                    fish_source = "history"
            else:
                fish_lost = 0
                prev_fish_x = fish_x

            if line_x is None:
                line_lost += 1
                if prev_line_x is not None and line_lost <= config.max_lost_frames:
                    line_x = prev_line_x
            else:
                line_lost = 0
                prev_line_x = line_x

            if bar_span is None:
                bar_lost += 1
                if prev_bar_span is not None and bar_lost <= config.max_lost_frames:
                    bar_span = prev_bar_span
            else:
                bar_lost = 0
                prev_bar_span = bar_span

            action = "HOLD"
            error = None
            key_echo = "-"
            if running and fish_x is not None and line_x is not None:
                left_bound = 0
                right_bound = bgr.shape[1] - 1
                if bar_span is not None:
                    left_bound = bar_span[0] + config.edge_margin_px
                    right_bound = bar_span[1] - config.edge_margin_px

                error = fish_x - line_x
                release_keys(config.left_key, config.right_key)

                if line_x <= left_bound:
                    action = "RIGHT_EDGE_RECOVER"
                    if not dry_run:
                        key_echo = config.right_key.upper()
                        tap(config.right_key, pulse_min)
                elif line_x >= right_bound:
                    action = "LEFT_EDGE_RECOVER"
                    if not dry_run:
                        key_echo = config.left_key.upper()
                        tap(config.left_key, pulse_min)
                elif error > config.dead_zone_px:
                    action = "MOVE_RIGHT"
                    if not dry_run:
                        strength = min(1.0, abs(error) / 40.0)
                        key_echo = config.right_key.upper()
                        tap(config.right_key, pulse_min + (pulse_max - pulse_min) * strength)
                elif error < -config.dead_zone_px:
                    action = "MOVE_LEFT"
                    if not dry_run:
                        strength = min(1.0, abs(error) / 40.0)
                        key_echo = config.left_key.upper()
                        tap(config.left_key, pulse_min + (pulse_max - pulse_min) * strength)
                else:
                    action = "DEAD_ZONE_HOLD"
            else:
                release_keys(config.left_key, config.right_key)
                if not running:
                    action = "PAUSED"
                elif fish_x is None and line_x is None:
                    action = "NO_FISH_NO_LINE"
                elif fish_x is None:
                    action = "NO_FISH"
                elif line_x is None:
                    action = "NO_LINE"

            frame_id += 1
            mode_label = "TEST" if dry_run else "LIVE"
            if frame_id % max(1, config.log_every_n_frames) == 0:
                bar_text = "None" if bar_span is None else f"{bar_span[0]}-{bar_span[1]}"
                err_text = "None" if error is None else f"{error:+d}"
                line = (
                    f"F{frame_id:06d} {mode_label[0]}{int(running)} "
                    f"fx:{str(fish_x):>4} lx:{str(line_x):>4} b:{bar_text:<9} "
                    f"e:{err_text:>5} a:{action:<14} "
                    f"k:{key_echo:<2} "
                    f"h:{fish_ratio * 100:4.1f}/{line_ratio * 100:4.1f}/{bar_ratio * 100:4.1f} "
                    f"l:{fish_lost}/{line_lost}/{bar_lost}"
                )
                # 先覆盖旧内容，再写新内容，避免残留字符。
                padded = line.ljust(max(last_line_len, len(line)))
                print(f"\r{padded}", end="", flush=True)
                last_line_len = len(line)

            prev_gray = gray

            elapsed = time.perf_counter() - loop_start
            to_sleep = frame_interval - elapsed
            if to_sleep > 0:
                time.sleep(to_sleep)

    release_keys(config.left_key, config.right_key)
    print()


def main() -> None:
    config_path = resolve_config_path()
    if not config_path.exists():
        raise FileNotFoundError(f"找不到配置文件: {config_path}")
    print(f"读取配置: {config_path}")
    config = load_config(config_path)
    run_bot(config, config_path)


if __name__ == "__main__":
    main()
