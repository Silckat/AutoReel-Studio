import math
import os
import random
import subprocess
import cv2
import imageio_ffmpeg
import numpy as np


def _detect_best_encoder(ffmpeg_exe: str) -> tuple[str, list[str]]:
  """Определяет аппаратный кодек видеокарты или быстрый CPU libx264."""
  try:
    res = subprocess.run(
        [ffmpeg_exe, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        timeout=5,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    encoders = res.stdout
    if "h264_nvenc" in encoders:
      for preset_flags in (
          ["-preset", "p4", "-cq", "16"],
          ["-preset", "fast", "-cq", "18"],
      ):
        test = subprocess.run(
            [
                ffmpeg_exe,
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=640x640:d=0.1",
                "-c:v",
                "h264_nvenc",
                *preset_flags,
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=5,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if test.returncode == 0:
          return "h264_nvenc", preset_flags

    if "h264_amf" in encoders:
      test = subprocess.run(
          [
              ffmpeg_exe,
              "-f",
              "lavfi",
              "-i",
              "color=c=black:s=640x640:d=0.1",
              "-c:v",
              "h264_amf",
              "-f",
              "null",
              "-",
          ],
          capture_output=True,
          timeout=5,
          creationflags=subprocess.CREATE_NO_WINDOW,
      )
      if test.returncode == 0:
        return "h264_amf", ["-quality", "quality", "-qp_i", "16", "-qp_p", "16"]
  except Exception:
    pass

  return "libx264", ["-preset", "veryfast", "-crf", "16", "-profile:v", "high"]


def _build_vignette_mask(width: int, height: int) -> np.ndarray:
  """Создаёт предрасчитанную маску мягкой киношной виньетки (float32)."""
  y = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
  x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
  dist_sq = x * x + y * y
  vig = np.clip(1.0 - dist_sq * 0.22, 0.68, 1.0)
  return vig[:, :, None]


def _smooth_sine_ease(x: float) -> float:
  """Сверхплавная S-кривая без резких рывков в начале и конце движения."""
  t = min(1.0, max(0.0, x))
  return 0.5 - 0.5 * math.cos(math.pi * t)


def _apply_motion_blur(
    frame: np.ndarray, direction: int, strength: float
) -> np.ndarray:
  """Накладывает мягкое направленное размытие движения при выезде кадра."""
  if strength <= 0.08:
    return frame
  k = int(3 + strength * 18)
  if k % 2 == 0:
    k += 1
  if k < 3:
    return frame
  kernel = np.zeros((k, k), dtype=np.float32)
  mid = k // 2
  if direction in (0, 1):
    kernel[mid, :] = 1.0 / k
  else:
    kernel[:, mid] = 1.0 / k
  return cv2.filter2D(frame, -1, kernel)


def _compose_slide_transition(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    progress: float,
    direction: int,
) -> np.ndarray:
  """Медленно переезжает с размытой мягкой границей стыка (эффект панорамирования камеры)."""
  h, w = frame_a.shape[:2]
  p = _smooth_sine_ease(progress)
  out = np.empty_like(frame_a)
  feather = 140

  if direction == 0:
    shift = int(w * p)
    if shift <= 0:
      return frame_a
    if shift >= w:
      return frame_b
    seam = w - shift
    out[:, :seam] = frame_a[:, shift:]
    out[:, seam:] = frame_b[:, :shift]
    x0 = max(0, seam - feather // 2)
    x1 = min(w, seam + feather // 2)
    if x1 > x0:
      out[:, x0:x1] = cv2.GaussianBlur(out[:, x0:x1], (0, 0), 18.0)
  elif direction == 1:
    shift = int(w * p)
    if shift <= 0:
      return frame_a
    if shift >= w:
      return frame_b
    seam = shift
    out[:, seam:] = frame_a[:, : w - shift]
    out[:, :seam] = frame_b[:, w - shift :]
    x0 = max(0, seam - feather // 2)
    x1 = min(w, seam + feather // 2)
    if x1 > x0:
      out[:, x0:x1] = cv2.GaussianBlur(out[:, x0:x1], (0, 0), 18.0)
  elif direction == 2:
    shift = int(h * p)
    if shift <= 0:
      return frame_a
    if shift >= h:
      return frame_b
    seam = h - shift
    out[:seam, :] = frame_a[shift:, :]
    out[seam:, :] = frame_b[:shift, :]
    y0 = max(0, seam - feather // 2)
    y1 = min(h, seam + feather // 2)
    if y1 > y0:
      out[y0:y1, :] = cv2.GaussianBlur(out[y0:y1, :], (0, 0), 18.0)
  else:
    shift = int(h * p)
    if shift <= 0:
      return frame_a
    if shift >= h:
      return frame_b
    seam = shift
    out[seam:, :] = frame_a[: h - shift, :]
    out[:seam, :] = frame_b[h - shift :, :]
    y0 = max(0, seam - feather // 2)
    y1 = min(h, seam + feather // 2)
    if y1 > y0:
      out[y0:y1, :] = cv2.GaussianBlur(out[y0:y1, :], (0, 0), 18.0)

  blur_amt = math.sin(p * math.pi)
  return _apply_motion_blur(out, direction, blur_amt)

def _apply_cinema_look(
    frame: np.ndarray,
    grade_mode: int,
    flash_amt: float,
    vig_mask: np.ndarray,
    buf_f32: np.ndarray,
) -> np.ndarray:
  """Применяет киношную цветокоррекцию без выделения новой памяти на каждом кадре."""
  np.copyto(buf_f32, frame)

  if grade_mode == 1:
    buf_f32[:, :, 0] *= 1.12
    buf_f32[:, :, 2] *= 0.94
  elif grade_mode == 2:
    buf_f32[:, :, 0] *= 0.90
    buf_f32[:, :, 2] *= 1.10
  elif grade_mode == 3:
    buf_f32[:, :, 0] *= 1.10
    buf_f32[:, :, 1] *= 0.95
    buf_f32[:, :, 2] *= 1.08

  buf_f32 -= 128.0
  buf_f32 *= 1.10
  buf_f32 += 128.0 + (flash_amt * 38.0)
  buf_f32 *= vig_mask
  np.clip(buf_f32, 0.0, 255.0, out=buf_f32)
  return buf_f32.astype(np.uint8)


def render_seamless_timeline(
    timeline_items: list[dict],
    total_duration: float,
    audio_wav_path: str,
    output_mp4_path: str,
    width: int = 1920,
    height: int = 1080,
    fps: int = 60,
    cancel_event=None,
    progress_callback=None,
) -> str:
  """Рендерит 60 FPS поток на OpenCV/NumPy с прямым пайпом в FFmpeg (без сплит-скрина)."""
  if not timeline_items:
    raise ValueError("Список сцен пуст!")

  ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
  encoder, enc_flags = _detect_best_encoder(ffmpeg_exe)
  vig_mask = _build_vignette_mask(width, height)
  work_buf = np.empty((height, width, 3), dtype=np.float32)

  ff_cmd = [
      ffmpeg_exe,
      "-y",
      "-f",
      "rawvideo",
      "-vcodec",
      "rawvideo",
      "-pix_fmt",
      "bgr24",
      "-s",
      f"{width}x{height}",
      "-r",
      str(fps),
      "-i",
      "-",
      "-i",
      audio_wav_path,
      "-vf",
      "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
      "-c:v",
      encoder,
      *enc_flags,
      "-r",
      str(fps),
      "-colorspace",
      "bt709",
      "-color_primaries",
      "bt709",
      "-color_trc",
      "bt709",
      "-c:a",
      "aac",
      "-b:a",
      "320k",
      "-movflags",
      "+faststart",
      "-shortest",
      output_mp4_path,
  ]

  ff_proc = subprocess.Popen(
      ff_cmd,
      stdin=subprocess.PIPE,
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
      creationflags=subprocess.CREATE_NO_WINDOW,
  )

  total_frames = max(1, int(round(total_duration * fps)))
  num_clips = len(timeline_items)

  cap_cur = cv2.VideoCapture(timeline_items[0]["path"])
  cap_nxt = cv2.VideoCapture(timeline_items[min(1, num_clips - 1)]["path"])
  cur_idx = 0
  nxt_idx = min(1, num_clips - 1)

  last_valid_cur = np.zeros((height, width, 3), dtype=np.uint8)
  last_valid_nxt = np.zeros((height, width, 3), dtype=np.uint8)

  rng = random.Random(42)
  clip_styles = []
  for i in range(num_clips):
    flip_180 = rng.random() > 0.88
    slide_dir = i % 4
    grade_mode = i % 4
    clip_styles.append((flip_180, slide_dir, grade_mode))

  try:
    for frame_idx in range(total_frames):
      if cancel_event and cancel_event.is_set():
        raise InterruptedError("Рендер отменён пользователем.")

      t_sec = frame_idx / float(fps)

      while cur_idx < num_clips - 1 and t_sec >= timeline_items[cur_idx]["t_end"]:
        cur_idx += 1
        cap_cur.release()
        cap_cur = cap_nxt
        last_valid_cur = last_valid_nxt.copy()

        nxt_idx = min(cur_idx + 1, num_clips - 1)
        cap_nxt = cv2.VideoCapture(timeline_items[nxt_idx]["path"])

      cur_item = timeline_items[cur_idx]
      local_t = max(0.0, t_sec - cur_item["t_start"])
      dur = max(0.2, cur_item["duration"])
      remain = max(0.0, cur_item["t_end"] - t_sec)

      ret_a, frame_a = cap_cur.read()
      if ret_a and frame_a is not None:
        last_valid_cur = frame_a
      else:
        frame_a = last_valid_cur

      flip_180, slide_dir, grade_mode = clip_styles[cur_idx]
      # Более медленный, маслянисто-плавный выезд следующего кадра (до 0.85 сек)
      trans_len = min(1.15, dur * 0.65)
      is_trans = (cur_idx < num_clips - 1) and (remain <= trans_len)

      if is_trans:
        ret_b, frame_b = cap_nxt.read()
        if ret_b and frame_b is not None:
          last_valid_nxt = frame_b
        else:
          frame_b = last_valid_nxt
        prog = 1.0 - (remain / trans_len)
        composed = _compose_slide_transition(frame_a, frame_b, prog, slide_dir)
      else:
        composed = frame_a
        if flip_180:
          composed = cv2.rotate(composed, cv2.ROTATE_180)

      flash_amt = math.exp(-local_t * 11.0)
      final_frame = _apply_cinema_look(
          composed, grade_mode, flash_amt, vig_mask, work_buf
      )

      if ff_proc.stdin is not None:
        ff_proc.stdin.write(final_frame.tobytes())

      if progress_callback and (
          frame_idx % 20 == 0 or frame_idx == total_frames - 1
      ):
        pct = 45 + int((frame_idx / float(total_frames)) * 54)
        progress_callback(
            f"Бесшовный монтаж 60 FPS: кадр {frame_idx + 1}/{total_frames} [{encoder}]",
            percent=pct,
        )
  finally:
    cap_cur.release()
    cap_nxt.release()
    if ff_proc.stdin is not None:
      try:
        ff_proc.stdin.close()
      except Exception:
        pass
    if cancel_event and cancel_event.is_set():
      ff_proc.kill()
    else:
      ff_proc.wait()

  if not os.path.isfile(output_mp4_path) or os.path.getsize(output_mp4_path) < 1024:
    raise RuntimeError("Ошибка сборки финального видеофайла в FFmpeg.")

  return output_mp4_path
