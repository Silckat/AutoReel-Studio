from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import random
import subprocess
import cv2
import imageio_ffmpeg
import numpy as np


def _scan_single_video(v_path: str, min_clip_len: float) -> list[dict]:
  """Анализирует видео на OpenCV: находит динамичные сцены, их яркость и центр движения."""
  scenes: list[dict] = []
  cap = cv2.VideoCapture(v_path)
  if not cap.isOpened():
    return scenes

  fps = cap.get(cv2.CAP_PROP_FPS) or 23.976
  total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  duration = total_frames / fps

  start_sec = 95.0 if duration > 360 else 1.5
  end_sec = duration - 90.0 if duration > 360 else duration - 0.5
  if end_sec <= start_sec + min_clip_len:
    start_sec = 0.0
    end_sec = duration

  start_frame = int(start_sec * fps)
  end_frame = int(end_sec * fps)
  cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

  step = 10
  prev_gray = None
  scene_start_frame = start_frame
  motion_scores: list[float] = []
  luma_scores: list[float] = []
  focus_x_list: list[float] = []

  curr_frame = start_frame
  while curr_frame < end_frame:
    ret, frame = cap.read()
    if not ret:
      break

    tiny = frame[::8, ::8]
    gray = cv2.cvtColor(tiny, cv2.COLOR_BGR2GRAY)
    luma_scores.append(float(np.mean(gray)))

    if prev_gray is not None:
      diff_map = cv2.absdiff(gray, prev_gray)
      diff = float(np.mean(diff_map))

      col_energy = np.mean(diff_map, axis=0)
      total_col = float(np.sum(col_energy))
      if total_col > 1.0:
        cols = np.linspace(0.0, 1.0, len(col_energy), dtype=np.float32)
        cx = float(np.sum(col_energy * cols) / total_col)
        focus_x_list.append(cx)

      if diff > 32.0:
        scene_dur = (curr_frame - scene_start_frame) / fps
        if scene_dur >= min_clip_len and motion_scores:
          scenes.append({
              "path": v_path,
              "start": round(scene_start_frame / fps, 3),
              "end": round((curr_frame - step) / fps, 3),
              "duration": round(scene_dur, 3),
              "motion": float(np.mean(motion_scores)),
              "luma": float(np.mean(luma_scores)) if luma_scores else 128.0,
              "focus_x": float(np.mean(focus_x_list)) if focus_x_list else 0.5,
          })
        scene_start_frame = curr_frame
        motion_scores = []
        luma_scores = []
        focus_x_list = []
      else:
        motion_scores.append(diff)

    prev_gray = gray
    for _ in range(step - 1):
      cap.grab()
    curr_frame += step

  cap.release()
  return scenes


def analyze_video_sources(
    video_paths: list[str],
    min_clip_len: float = 2.4,
    progress_callback=None,
) -> list[dict]:
  """Сканирует пул исходников и отбирает самые динамичные фрагменты."""
  valid_paths = [p for p in video_paths if os.path.isfile(p)]
  if not valid_paths:
    raise ValueError("Не найдено ни одного видеофайла для анализа!")

  all_scenes: list[dict] = []
  total_videos = len(valid_paths)
  workers = min(4, total_videos)

  if progress_callback:
    progress_callback(
        f"Анализ динамики {total_videos} видео на {workers} потоках...",
        percent=15,
    )

  with ThreadPoolExecutor(max_workers=workers) as pool:
    futures = {
        pool.submit(_scan_single_video, p, min_clip_len): p for p in valid_paths
    }
    done_count = 0
    for future in as_completed(futures):
      done_count += 1
      all_scenes.extend(future.result())
      if progress_callback:
        pct = 15 + int((done_count / max(1, total_videos)) * 12)
        progress_callback(
            f"Проанализировано видео: {done_count}/{total_videos}", percent=pct
        )

  if not all_scenes:
    raise RuntimeError(
        "Не удалось выделить подходящие сцены. Загрузи более динамичные видео."
    )

  all_scenes.sort(key=lambda x: x["motion"], reverse=True)
  cutoff = max(12, int(len(all_scenes) * 0.70))
  dynamic_pool = all_scenes[:cutoff]
  random.shuffle(dynamic_pool)
  return dynamic_pool


def prepare_shuffled_clips(
    scene_pool: list[dict],
    beat_cuts: list[float],
    temp_dir: str,
    width: int = 1920,
    height: int = 1080,
    overlap_sec: float = 1.25,
    cancel_event=None,
    progress_callback=None,
) -> list[dict]:
  """Честно перемешивает сцены из всех видео без зацикливания на одних и тех же кадрах."""
  ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
  os.makedirs(temp_dir, exist_ok=True)

  intervals = list(zip(beat_cuts, beat_cuts[1:]))
  total_clips = len(intervals)
  timeline_items: list[dict] = []

  deck = list(scene_pool)
  random.shuffle(deck)
  used_spots: list[tuple[str, float]] = []
  last_path = ""

  for idx, (t_start, t_end) in enumerate(intervals):
    if cancel_event and cancel_event.is_set():
      raise InterruptedError("Рендер отменён пользователем.")

    base_dur = round(t_end - t_start, 3)
    if base_dur <= 0.15:
      continue

    needed_dur = round(base_dur + overlap_sec, 3)

    if progress_callback:
      pct = 27 + int((idx / max(1, total_clips)) * 18)
      progress_callback(
          f"Подготовка 60 FPS фрагментов {idx + 1}/{total_clips}...", percent=pct
      )

    if not deck:
      deck = list(scene_pool)
      random.shuffle(deck)

    chosen = None
    for i, s in enumerate(deck):
      if s["duration"] >= needed_dur and s["path"] != last_path:
        chosen = deck.pop(i)
        break

    if chosen is None:
      for i, s in enumerate(deck):
        if s["duration"] >= needed_dur:
          chosen = deck.pop(i)
          break

    if chosen is None:
      chosen = random.choice(scene_pool)

    last_path = chosen["path"]
    max_offset = max(0.0, chosen["duration"] - needed_dur)

    # Подбираем случайный таймкод внутри сцены, который ещё не использовался
    offset = round(chosen["start"] + random.uniform(0.0, max_offset), 3)
    for _ in range(12):
      cand_off = round(chosen["start"] + random.uniform(0.0, max_offset), 3)
      if all(
          not (p == chosen["path"] and abs(o - cand_off) < 3.5)
          for p, o in used_spots[-25:]
      ):
        offset = cand_off
        break

    used_spots.append((chosen["path"], offset))

    clip_filename = f"clip_{idx:05d}.mp4"
    clip_path = os.path.join(temp_dir, clip_filename)

    vf_chain = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},"
        "framerate=fps=60:interp_start=0:interp_end=255:scene=100"
    )

    cmd = [
        ffmpeg_exe,
        "-y",
        "-ss",
        str(offset),
        "-t",
        str(needed_dur + 0.15),
        "-i",
        chosen["path"],
        "-an",
        "-sn",
        "-vf",
        vf_chain,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "17",
        clip_path,
    ]
    subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )

    if os.path.exists(clip_path) and os.path.getsize(clip_path) > 1024:
      timeline_items.append({
          "path": clip_path,
          "t_start": round(t_start, 3),
          "t_end": round(t_end, 3),
          "duration": base_dur,
      })

  if not timeline_items:
    raise RuntimeError("Не удалось нарезать ни одного видеофрагмента.")

  return timeline_items
