import os
import subprocess
import imageio_ffmpeg
import numpy as np
import soundfile as sf


def get_audio_duration(file_path: str) -> float:
  """Мгновенно читает длительность аудиофайла из заголовка."""
  try:
    info = sf.info(file_path)
    return float(info.duration)
  except Exception:
    return 0.0


def _load_and_normalize_audio(
    file_path: str, target_sr: int = 44100
) -> np.ndarray:
  """Загружает аудиофайл в стерео float32 44.1 кГц."""
  data, sr = sf.read(file_path, dtype="float32", always_2d=True)
  channels = data.shape[-1]
  if channels == 1:
    data = np.repeat(data, 2, axis=1)
  elif channels > 2:
    data = data[:, :2]

  if sr != target_sr:
    new_len = int(len(data) * target_sr / sr)
    x_old = np.linspace(0, 1, len(data))
    x_new = np.linspace(0, 1, new_len)
    resampled = np.zeros((new_len, 2), dtype="float32")
    for ch in range(2):
      resampled[:, ch] = np.interp(x_new, x_old, data[:, ch])
    data = resampled

  peak = float(np.max(np.abs(data)))
  if peak > 0:
    data = data * (0.92 / peak)
  return data


def _detect_beat_timestamps(
    stereo_audio: np.ndarray,
    target_sr: int,
    total_duration: float,
    min_cut_sec: float = 1.4,
    max_cut_sec: float = 2.6,
) -> list[float]:
  """Точно находит удары бочки и саб-баса (25–110 Гц) по адаптивному порогу."""
  mono = np.mean(stereo_audio, axis=1)
  hop = 256
  win_size = 2048
  num_frames = max(1, (len(mono) - win_size) // hop)

  freqs = np.fft.rfftfreq(win_size, d=1.0 / target_sr)
  bass_mask = (freqs >= 25.0) & (freqs <= 110.0)
  window = np.hanning(win_size).astype(np.float32)

  strides = (mono.strides[-1] * hop, mono.strides[-1])
  frames = np.lib.stride_tricks.as_strided(
      mono, shape=(num_frames, win_size), strides=strides
  )
  spectrum = np.abs(np.fft.rfft(frames * window, axis=1))
  energy = np.sum(spectrum[:, bass_mask] ** 2, axis=1)

  # Вычисляем резкий скачок энергии баса (Spectral Flux)
  first_val = float(next(iter(energy), 0.0))
  flux = np.maximum(0.0, np.diff(energy, prepend=first_val))

  # Скользящий локальный порог (окно ~1.2 секунды), чтобы ловить каждый удар баса
  fps_frames = target_sr / float(hop)
  local_win = max(5, int(fps_frames * 1.2))
  kernel = np.ones(local_win, dtype=np.float32) / local_win
  local_mean = np.convolve(flux, kernel, mode="same")

  min_dist = max(1, int(min_cut_sec * fps_frames))
  beat_cuts = [0.0]
  last_peak_idx = -min_dist

  for i in range(2, len(flux) - 2):
    val = float(flux.item(i))
    thresh = float(local_mean.item(i)) * 1.65
    if (
        val > thresh
        and val > 0.01
        and val >= float(flux.item(i - 1))
        and val >= float(flux.item(i + 1))
    ):
      if i - last_peak_idx >= min_dist:
        # Компенсируем половину окна БПФ для точного попадания в атаку удара
        t = round(max(0.0, (float(i) * hop) / float(target_sr)), 3)
        while t - beat_cuts[-1] > max_cut_sec:
          step = round((min_cut_sec + max_cut_sec) * 0.5, 3)
          beat_cuts.append(round(beat_cuts[-1] + step, 3))
        if (
            t - beat_cuts[-1] >= min_cut_sec
            and (total_duration - t) >= min_cut_sec * 0.65
        ):
          beat_cuts.append(t)
          last_peak_idx = i

  while total_duration - beat_cuts[-1] > max_cut_sec:
    step = round((min_cut_sec + max_cut_sec) * 0.5, 3)
    beat_cuts.append(round(beat_cuts[-1] + step, 3))

  if beat_cuts[-1] < total_duration:
    beat_cuts.append(round(total_duration, 3))

  return beat_cuts


def build_master_audio(
    music_paths: list[str],
    voiceover_path: str | None,
    output_wav_path: str,
    min_cut_sec: float = 1.4,
    max_cut_sec: float = 2.6,
    crossfade_sec: float = 1.5,
    progress_callback=None,
) -> tuple[float, list[float]]:
  """Собирает итоговый звук и находит таймкоды ударов баса."""
  target_sr = 44100
  fade_samples = int(crossfade_sec * target_sr)
  has_voice = isinstance(voiceover_path, str) and os.path.isfile(voiceover_path)

  if not music_paths and not has_voice:
    raise ValueError("Не загружена ни музыка, ни озвучка!")

  combined_music = None
  valid_music = [p for p in music_paths if os.path.isfile(p)]

  for idx, path in enumerate(valid_music):
    if progress_callback:
      pct = 4 + int((idx / max(1, len(valid_music))) * 5)
      progress_callback(
          f"Склейка трека {idx + 1}/{len(valid_music)}: {os.path.basename(path)}",
          percent=pct,
      )
    data = _load_and_normalize_audio(path, target_sr)
    if combined_music is None:
      combined_music = data
    else:
      overlap = min(fade_samples, len(combined_music) // 3, len(data) // 3)
      if overlap > 0:
        fade_out = np.linspace(1.0, 0.0, overlap, dtype="float32")[:, None]
        fade_in = np.linspace(0.0, 1.0, overlap, dtype="float32")[:, None]
        combined_music[-overlap:] = (
            combined_music[-overlap:] * fade_out + data[:overlap] * fade_in
        )
        combined_music = np.vstack((combined_music, data[overlap:]))
      else:
        combined_music = np.vstack((combined_music, data))

  if has_voice:
    assert isinstance(voiceover_path, str)
    if progress_callback:
      progress_callback(
          "Обнаружена озвучка: подгонка длины и приглушение музыки...",
          percent=10,
      )
    voice_data = _load_and_normalize_audio(voiceover_path, target_sr)
    target_samples = len(voice_data)
    total_duration = target_samples / float(target_sr)

    if combined_music is not None and len(combined_music) > 0:
      if len(combined_music) < target_samples:
        repeats = (target_samples // len(combined_music)) + 1
        combined_music = np.tile(combined_music, (repeats, 1))
      music_trimmed = combined_music[:target_samples]

      out_dir = os.path.dirname(os.path.abspath(output_wav_path))
      tmp_music = os.path.join(out_dir, "_tmp_music_bed.wav")
      tmp_voice = os.path.join(out_dir, "_tmp_voice_lead.wav")
      sf.write(tmp_music, music_trimmed, target_sr, subtype="PCM_16")
      sf.write(tmp_voice, voice_data, target_sr, subtype="PCM_16")

      ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
      filter_audio = (
          "[0:a]volume=0.26[bg];"
          "[1:a]asplit=2[vo_sc][vo_mix];"
          "[bg][vo_sc]sidechaincompress=threshold=0.02:ratio=6:attack=40:release=350[ducked];"
          "[ducked][vo_mix]amix=inputs=2:duration=first:dropout_transition=0,"
          "loudnorm=I=-14:TP=-1.0:LRA=11[aout]"
      )
      cmd = [
          ffmpeg_exe,
          "-y",
          "-i",
          tmp_music,
          "-i",
          tmp_voice,
          "-filter_complex",
          filter_audio,
          "-map",
          "[aout]",
          "-ar",
          str(target_sr),
          "-ac",
          "2",
          output_wav_path,
      ]
      subprocess.run(
          cmd,
          stdout=subprocess.DEVNULL,
          stderr=subprocess.DEVNULL,
          creationflags=subprocess.CREATE_NO_WINDOW,
      )
      for tmp_f in (tmp_music, tmp_voice):
        try:
          if os.path.exists(tmp_f):
            os.remove(tmp_f)
        except OSError:
          pass
      analysis_audio = music_trimmed
    else:
      sf.write(output_wav_path, voice_data, target_sr, subtype="PCM_16")
      analysis_audio = voice_data
  else:
    if combined_music is None or len(combined_music) == 0:
      raise RuntimeError("Не удалось прочитать музыкальные файлы.")
    total_duration = len(combined_music) / float(target_sr)
    sf.write(output_wav_path, combined_music, target_sr, subtype="PCM_16")
    analysis_audio = combined_music

  if progress_callback:
    progress_callback(
        "Точный поиск ударов баса для агрессивной нарезки...", percent=13
    )

  beat_cuts = _detect_beat_timestamps(
      analysis_audio,
      target_sr,
      total_duration,
      min_cut_sec=min_cut_sec,
      max_cut_sec=max_cut_sec,
  )
  return total_duration, beat_cuts
