import ctypes
from ctypes import wintypes
import os
import shutil
import sys
import threading
from tkinter import filedialog, messagebox
import traceback
import uuid
import customtkinter as ctk

from audio_mixer import build_master_audio, get_audio_duration
from frame_engine import render_seamless_timeline
from video_slicer import analyze_video_sources, prepare_shuffled_clips

sys.excepthook = lambda t, v, tb: open("error.txt", "w", encoding="utf-8").write(
    "".join(traceback.format_exception(t, v, tb))
)

AUDIO_EXTS = (".mp3", ".wav", ".flac", ".ogg", ".m4a")
VIDEO_EXTS = (".mp4", ".mkv", ".avi", ".mov", ".webm")


def ensure_single_instance() -> bool:
  """Защищает от двойного открытия окна программы на одном ПК."""
  kernel32 = ctypes.windll.kernel32
  kernel32.CreateMutexW.argtypes = [
      wintypes.LPVOID,
      wintypes.BOOL,
      wintypes.LPCWSTR,
  ]
  kernel32.CreateMutexW.restype = wintypes.HANDLE
  mutex = kernel32.CreateMutexW(
      None, False, "AutoReel_Studio_SingleInstance_Mutex"
  )
  last_err = kernel32.GetLastError()
  if last_err == 183:
    return False
  ensure_single_instance._mutex = mutex
  return True


def enable_native_windows_dnd(widget, callback):
  """Включает нативный Drag & Drop Windows через shell32.dll (64-bit safe)."""
  hwnd = widget.winfo_id()
  shell32 = ctypes.windll.shell32
  user32 = ctypes.windll.user32

  shell32.DragAcceptFiles.argtypes = [wintypes.HWND, wintypes.BOOL]
  shell32.DragQueryFileW.argtypes = [
      wintypes.HANDLE,
      wintypes.UINT,
      wintypes.LPWSTR,
      wintypes.UINT,
  ]
  shell32.DragQueryFileW.restype = wintypes.UINT
  shell32.DragFinish.argtypes = [wintypes.HANDLE]

  GWL_WNDPROC = -4
  WM_DROPFILES = 0x0233
  LRESULT = ctypes.c_ssize_t
  WNDPROCTYPE = ctypes.WINFUNCTYPE(
      LRESULT,
      wintypes.HWND,
      wintypes.UINT,
      wintypes.WPARAM,
      wintypes.LPARAM,
  )

  user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
  user32.GetWindowLongPtrW.restype = ctypes.c_void_p

  user32.SetWindowLongPtrW.argtypes = [
      wintypes.HWND,
      ctypes.c_int,
      WNDPROCTYPE,
  ]
  user32.SetWindowLongPtrW.restype = ctypes.c_void_p

  user32.CallWindowProcW.argtypes = [
      ctypes.c_void_p,
      wintypes.HWND,
      wintypes.UINT,
      wintypes.WPARAM,
      wintypes.LPARAM,
  ]
  user32.CallWindowProcW.restype = LRESULT

  old_proc = user32.GetWindowLongPtrW(hwnd, GWL_WNDPROC)

  def wnd_proc(h, msg, wparam, lparam):
    if msg == WM_DROPFILES:
      hdrop = wintypes.HANDLE(wparam)
      count = shell32.DragQueryFileW(hdrop, 0xFFFFFFFF, None, 0)
      paths = []
      for i in range(count):
        length = shell32.DragQueryFileW(hdrop, i, None, 0) + 1
        buf = ctypes.create_unicode_buffer(length)
        shell32.DragQueryFileW(hdrop, i, buf, length)
        paths.append(buf.value)
      shell32.DragFinish(hdrop)
      widget.after(0, lambda p=paths: callback(p))
      return 0
    return user32.CallWindowProcW(old_proc, h, msg, wparam, lparam)

  proc_ref = WNDPROCTYPE(wnd_proc)
  widget._dnd_proc_ref = proc_ref
  user32.SetWindowLongPtrW(hwnd, GWL_WNDPROC, proc_ref)
  shell32.DragAcceptFiles(hwnd, True)


def format_time(seconds: float) -> str:
  mins = int(seconds // 60)
  secs = int(seconds % 60)
  return f"{mins:02d}:{secs:02d}"
class AutoReelStudioApp:

  def __init__(self, root: ctk.CTk):
    self.root = root
    self.root.title("AutoReel Studio — Бесшовный 60 FPS Авто-Монтажёр")
    self.root.geometry("920x580")
    self.root.resizable(False, False)
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")

    self.music_files: list[str] = []
    self.total_music_sec: float = 0.0
    self.voice_file: str | None = None
    self.voice_sec: float = 0.0
    self.video_files: list[str] = []
    self.cancel_event = threading.Event()
    self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    header = ctk.CTkFrame(root, fg_color="transparent", height=32)
    header.pack(fill="x", padx=16, pady=(8, 2))
    header.pack_propagate(False)
    ctk.CTkLabel(
        header,
        text="⚡ AUTOREEL STUDIO",
        font=ctk.CTkFont(size=20, weight="bold"),
    ).pack(side="left")
    ctk.CTkLabel(
        header,
        text="Бесшовный Flow-монтаж 60 FPS • Анти-АП 3–5 сек • Авто-баланс озвучки",
        text_color="#9ca3af",
        font=ctk.CTkFont(size=12),
    ).pack(side="right")

    grid_box = ctk.CTkFrame(root, fg_color="transparent")
    grid_box.pack(fill="both", expand=True, padx=16, pady=4)
    grid_box.grid_columnconfigure(0, weight=1)
    grid_box.grid_columnconfigure(1, weight=1)
    grid_box.grid_rowconfigure(0, weight=3)
    grid_box.grid_rowconfigure(1, weight=2)

    music_card = ctk.CTkFrame(grid_box, corner_radius=10)
    music_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6), pady=(0, 6))

    m_top = ctk.CTkFrame(music_card, fg_color="transparent", height=24)
    m_top.pack(fill="x", padx=10, pady=(6, 2))
    m_top.pack_propagate(False)
    self.music_hdr = ctk.CTkLabel(
        m_top,
        text="🎵 Музыка (плейлист): 0 | 00:00",
        font=ctk.CTkFont(size=13, weight="bold"),
    )
    self.music_hdr.pack(side="left")
    ctk.CTkButton(
        m_top,
        text="Очистить",
        width=64,
        height=22,
        fg_color="#374151",
        hover_color="#4b5563",
        command=self.clear_music,
    ).pack(side="right")

    self.music_box = ctk.CTkTextbox(
        music_card, height=95, font=ctk.CTkFont(family="Consolas", size=11)
    )
    self.music_box.pack(fill="both", expand=True, padx=10, pady=(0, 4))
    self.music_box.insert(
        "1.0",
        "Перетащи сюда музыку (MP3 / WAV / FLAC)\n"
        "• Можно закинуть сразу несколько треков\n"
        "• Без озвучки длина ролика берётся по плейлисту\n",
    )
    self.music_box.configure(state="disabled")

    ctk.CTkButton(
        music_card,
        text="+ Выбрать музыку",
        height=26,
        fg_color="#1f2937",
        command=self.browse_music,
    ).pack(fill="x", padx=10, pady=(0, 6))

    voice_card = ctk.CTkFrame(grid_box, corner_radius=10)
    voice_card.grid(row=1, column=0, sticky="nsew", padx=(0, 6), pady=(2, 0))

    v_top = ctk.CTkFrame(voice_card, fg_color="transparent", height=24)
    v_top.pack(fill="x", padx=10, pady=(6, 2))
    v_top.pack_propagate(False)
    self.voice_hdr = ctk.CTkLabel(
        v_top,
        text="🎙️ Озвучка (1 файл): не загружена",
        font=ctk.CTkFont(size=13, weight="bold"),
    )
    self.voice_hdr.pack(side="left")
    ctk.CTkButton(
        v_top,
        text="Убрать",
        width=64,
        height=22,
        fg_color="#374151",
        hover_color="#4b5563",
        command=self.clear_voice,
    ).pack(side="right")

    self.voice_box = ctk.CTkTextbox(
        voice_card, height=65, font=ctk.CTkFont(family="Consolas", size=11)
    )
    self.voice_box.pack(fill="both", expand=True, padx=10, pady=(0, 4))
    self.voice_box.insert(
        "1.0",
        "Перетащи сюда 1 файл озвучки (необязательно)\n"
        "• Если загружен: длина = озвучке, музыка приглушается.\n",
    )
    self.voice_box.configure(state="disabled")

    ctk.CTkButton(
        voice_card,
        text="+ Выбрать файл озвучки",
        height=26,
        fg_color="#1f2937",
        command=self.browse_voice,
    ).pack(fill="x", padx=10, pady=(0, 6))

    video_card = ctk.CTkFrame(grid_box, corner_radius=10)
    video_card.grid(row=0, column=1, rowspan=2, sticky="nsew", padx=(6, 0))

    vid_top = ctk.CTkFrame(video_card, fg_color="transparent", height=24)
    vid_top.pack(fill="x", padx=10, pady=(6, 2))
    vid_top.pack_propagate(False)
    self.video_hdr = ctk.CTkLabel(
        vid_top,
        text="🎬 Исходники видео: 0 файлов",
        font=ctk.CTkFont(size=13, weight="bold"),
    )
    self.video_hdr.pack(side="left")
    ctk.CTkButton(
        vid_top,
        text="Очистить",
        width=64,
        height=22,
        fg_color="#374151",
        hover_color="#4b5563",
        command=self.clear_video,
    ).pack(side="right")

    self.video_box = ctk.CTkTextbox(
        video_card, font=ctk.CTkFont(family="Consolas", size=11)
    )
    self.video_box.pack(fill="both", expand=True, padx=10, pady=(0, 4))
    self.video_box.insert(
        "1.0",
        "Перетащи сюда любые видеофайлы или папки\n"
        "(MP4 / MKV / AVI / MOV / WEBM)\n\n"
        "• Автоматический отбор самых динамичных сцен\n"
        "• Агрессивная нарезка в такт басу (1.4–2.6 сек)\n"
        "• Бесшовные слайд-переходы,\n"
        "  переворот 180°, Motion Blur и киношная гамма\n",
    )
    self.video_box.configure(state="disabled")

    ctk.CTkButton(
        video_card,
        text="+ Выбрать видео вручную",
        height=26,
        fg_color="#1f2937",
        command=self.browse_video,
    ).pack(fill="x", padx=10, pady=(0, 6))

    self.root.update_idletasks()
    enable_native_windows_dnd(music_card, self.on_drop_music)
    enable_native_windows_dnd(voice_card, self.on_drop_voice)
    enable_native_windows_dnd(video_card, self.on_drop_video)
    bottom_bar = ctk.CTkFrame(root, corner_radius=10)
    bottom_bar.pack(fill="x", padx=16, pady=(4, 12))

    settings_row = ctk.CTkFrame(bottom_bar, fg_color="transparent")
    settings_row.pack(fill="x", padx=12, pady=(8, 4))

    ctk.CTkLabel(settings_row, text="Формат экрана:").pack(
        side="left", padx=(0, 8)
    )
    self.res_var = ctk.StringVar(value="1080x1920 (Shorts / TikTok / Reels)")
    ctk.CTkOptionMenu(
        settings_row,
        variable=self.res_var,
        values=[
            "1080x1920 (Shorts / TikTok / Reels)",
            "1920x1080 (YouTube Горизонтальный)",
        ],
        width=260,
    ).pack(side="left")

    self.mode_badge = ctk.CTkLabel(
        settings_row,
        text="Режим: Только музыка (00:00) • 60 FPS",
        text_color="#60a5fa",
        font=ctk.CTkFont(size=12, weight="bold"),
    )
    self.mode_badge.pack(side="right", padx=(0, 4))

    self.render_btn = ctk.CTkButton(
        bottom_bar,
        text="Смонтировать",
        height=40,
        font=ctk.CTkFont(size=15, weight="bold"),
        fg_color="#16a34a",
        hover_color="#15803d",
        command=self.start_render_thread,
    )
    self.render_btn.pack(fill="x", padx=12, pady=(4, 6))

    self.progress_bar = ctk.CTkProgressBar(bottom_bar, height=10)
    self.progress_bar.pack(fill="x", padx=12, pady=(0, 4))
    self.progress_bar.set(0.0)

    self.status_lbl = ctk.CTkLabel(
        bottom_bar,
        text="0% — Ожидание файлов...",
        text_color="#a1a1aa",
        font=ctk.CTkFont(size=12),
    )
    self.status_lbl.pack(pady=(0, 6))

  def _expand_paths(self, raw_paths: list[str]) -> list[str]:
    collected: list[str] = []
    for item in raw_paths:
      if os.path.isdir(item):
        for root_dir, _, files in os.walk(item):
          for f in files:
            collected.append(os.path.join(root_dir, f))
      elif os.path.isfile(item):
        collected.append(item)
    return collected

  def on_drop_music(self, paths: list[str]):
    self._add_music(self._expand_paths(paths))

  def on_drop_voice(self, paths: list[str]):
    expanded = self._expand_paths(paths)
    for p in expanded:
      if p.lower().endswith(AUDIO_EXTS):
        dur = get_audio_duration(p)
        if dur > 0:
          self.voice_file = p
          self.voice_sec = dur
          self._refresh_ui()
          break

  def on_drop_video(self, paths: list[str]):
    self._add_video(self._expand_paths(paths))

  def browse_music(self):
    paths = filedialog.askopenfilenames(
        title="Выбери музыку для плейлиста",
        filetypes=[("Audio", "*.mp3 *.wav *.flac *.ogg *.m4a")],
    )
    self._add_music(list(paths))

  def browse_voice(self):
    path = filedialog.askopenfilename(
        title="Выбери 1 файл озвучки",
        filetypes=[("Audio", "*.mp3 *.wav *.flac *.ogg *.m4a")],
    )
    if path:
      self.on_drop_voice([path])

  def browse_video(self):
    paths = filedialog.askopenfilenames(
        title="Выбери видеоисходники",
        filetypes=[("Video", "*.mp4 *.mkv *.avi *.mov *.webm")],
    )
    self._add_video(list(paths))

  def _add_music(self, paths: list[str]):
    added = False
    for p in paths:
      if p.lower().endswith(AUDIO_EXTS) and p not in self.music_files:
        dur = get_audio_duration(p)
        if dur > 0:
          self.music_files.append(p)
          self.total_music_sec += dur
          added = True
    if added:
      self._refresh_ui()

  def _add_video(self, paths: list[str]):
    added = False
    for p in paths:
      if p.lower().endswith(VIDEO_EXTS) and p not in self.video_files:
        self.video_files.append(p)
        added = True
    if added:
      self._refresh_ui()

  def clear_music(self):
    self.music_files.clear()
    self.total_music_sec = 0.0
    self._refresh_ui()

  def clear_voice(self):
    self.voice_file = None
    self.voice_sec = 0.0
    self._refresh_ui()

  def clear_video(self):
    self.video_files.clear()
    self._refresh_ui()

  def _refresh_ui(self):
    m_cnt = len(self.music_files)
    self.music_hdr.configure(
        text=f"🎵 Музыка (плейлист): {m_cnt} | {format_time(self.total_music_sec)}"
    )
    self.music_box.configure(state="normal")
    self.music_box.delete("1.0", "end")
    if not self.music_files:
      self.music_box.insert("1.0", "Перетащи сюда музыку (MP3 / WAV / FLAC)\n")
    else:
      for idx, p in enumerate(self.music_files, 1):
        self.music_box.insert("end", f"{idx}. {os.path.basename(p)}\n")
    self.music_box.configure(state="disabled")

    self.voice_box.configure(state="normal")
    self.voice_box.delete("1.0", "end")
    if self.voice_file:
      self.voice_hdr.configure(
          text=f"🎙️ Озвучка: {format_time(self.voice_sec)} (АКТИВНА)"
      )
      self.voice_box.insert(
          "1.0",
          f"Файл: {os.path.basename(self.voice_file)}\n"
          f"Длительность ролика: {format_time(self.voice_sec)}\n"
          "Статус: Музыка будет приглушена под голос.",
      )
      self.mode_badge.configure(
          text=f"Режим: Озвучка + фон ({format_time(self.voice_sec)}) • 60 FPS",
          text_color="#4ade80",
      )
    else:
      self.voice_hdr.configure(text="🎙️ Озвучка (1 файл): не загружена")
      self.voice_box.insert(
          "1.0", "Перетащи сюда 1 файл озвучки (необязательно)\n"
      )
      self.mode_badge.configure(
          text=f"Режим: Только музыка ({format_time(self.total_music_sec)}) • 60 FPS",
          text_color="#60a5fa",
      )
    self.voice_box.configure(state="disabled")

    v_cnt = len(self.video_files)
    self.video_hdr.configure(text=f"🎬 Исходники видео: {v_cnt} файлов")
    self.video_box.configure(state="normal")
    self.video_box.delete("1.0", "end")
    if not self.video_files:
      self.video_box.insert("1.0", "Перетащи сюда видеоисходники\n")
    else:
      for idx, p in enumerate(self.video_files, 1):
        self.video_box.insert("end", f"{idx}. {os.path.basename(p)}\n")
    self.video_box.configure(state="disabled")

  def update_status(
      self, text: str, percent: int | None = None, color: str = "#facc15"
  ):
    def _apply():
      if percent is not None:
        self.progress_bar.set(max(0.0, min(1.0, percent / 100.0)))
        self.status_lbl.configure(
            text=f"{percent}% — {text}", text_color=color
        )
      else:
        self.status_lbl.configure(text=text, text_color=color)

    self.root.after(0, _apply)

  def start_render_thread(self):
    if (not self.music_files and not self.voice_file) or not self.video_files:
      messagebox.showwarning(
          "Не хватает файлов",
          "Загрузи видеоисходники и хотя бы музыку или файл озвучки!",
          parent=self.root,
      )
      return

    save_path = filedialog.asksaveasfilename(
        title="Куда сохранить готовый ролик?",
        defaultextension=".mp4",
        initialfile="AutoReel_Mix.mp4",
        filetypes=[("MP4 Video", "*.mp4")],
        parent=self.root,
    )
    if not save_path:
      return

    self.cancel_event.clear()
    self.render_btn.configure(state="disabled")
    self.progress_bar.set(0.0)

    if "1920x1080" in self.res_var.get():
      width, height = 1920, 1080
    else:
      width, height = 1080, 1920

    threading.Thread(
        target=self._pipeline_worker,
        args=(save_path, width, height),
        daemon=True,
    ).start()

  def _pipeline_worker(self, save_path: str, width: int, height: int):
    out_dir = os.path.dirname(os.path.abspath(save_path))
    temp_dir = os.path.join(out_dir, f"_autoreel_tmp_{uuid.uuid4().hex[:8]}")
    os.makedirs(temp_dir, exist_ok=True)
    master_wav = os.path.join(temp_dir, "master_audio.wav")
    
    try:
      self.update_status("Подготовка аудиодорожки и точный поиск битов...", percent=3)
      total_dur, beat_cuts = build_master_audio(
          music_paths=self.music_files,
          voiceover_path=self.voice_file,
          output_wav_path=master_wav,
          min_cut_sec=1.4,
          max_cut_sec=2.6,
          progress_callback=self.update_status,
      )

      scene_pool = analyze_video_sources(
          video_paths=self.video_files,
          min_clip_len=2.4,
          progress_callback=self.update_status,
      )

      timeline_items = prepare_shuffled_clips(
          scene_pool=scene_pool,
          beat_cuts=beat_cuts,
          temp_dir=temp_dir,
          width=width,
          height=height,
          overlap_sec=1.25,
          cancel_event=self.cancel_event,
          progress_callback=self.update_status,
      )
      
      render_seamless_timeline(
          timeline_items=timeline_items,
          total_duration=total_dur,
          audio_wav_path=master_wav,
          output_mp4_path=save_path,
          width=width,
          height=height,
          fps=60,
          cancel_event=self.cancel_event,
          progress_callback=self.update_status,
      )

      self.root.after(0, self._on_render_success)
    except Exception as e:
      if not self.cancel_event.is_set():
        self.update_status(f"Ошибка: {e}", color="#ef4444")
        self.root.after(0, lambda: self.render_btn.configure(state="normal"))
    finally:
      shutil.rmtree(temp_dir, ignore_errors=True)

  def _on_render_success(self):
    self.render_btn.configure(state="normal")
    self.update_status(
        "Готово! Ролик смонтирован в 60 FPS.", percent=100, color="#4ade80"
    )

  def on_closing(self):
    self.cancel_event.set()
    self.root.destroy()
    os._exit(0)


if __name__ == "__main__":
  if not ensure_single_instance():
    raise SystemExit(0)
  app_root = ctk.CTk()
  AutoReelStudioApp(app_root)
  app_root.mainloop()
